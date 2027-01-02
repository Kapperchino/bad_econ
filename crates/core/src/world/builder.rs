use super::{
    Despawn, Hosting, Plot, Store, TableShape,
    lifecycle::LifecycleStage,
    store::{Source, Supply, World},
};
use crate::{
    fault::{Fault, FaultId, FaultKinds},
    model::Entity,
    parameters::Parameters,
    pipeline::IntoPipeline,
    policy::PolicyPlan,
    schedule::{Cadence, ConflictRule, Schedule},
    stream::Record,
    system::{ConfigId, Moment, System},
    table::{
        ColumnId, ColumnSchema, Extension, Extents, KeyCount, LatticeShape, Opening, Table,
        TableName, TableSchema,
    },
};
use anyhow::{Result, anyhow};
use bad_econ_compute::kernel::prelude::LaunchArg;
use bad_econ_compute::{
    Device,
    system::{Constant, Resource},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

pub trait Module {
    fn build(world: &mut WorldBuilder);
}

#[derive(Default)]
pub struct WorldBuilder {
    tables: BTreeMap<&'static str, TableSchema>,
    extensions: Vec<PendingExtension>,
    rows: BTreeMap<&'static str, usize>,
    extents: Extents,
    faults: Vec<FaultId>,
    supplies: BTreeMap<ConfigId, Supply>,
    owners: BTreeMap<&'static str, &'static str>,
    schedule: Schedule,
    lifecycle: Vec<LifecycleStage>,
    lattices: BTreeMap<&'static str, LatticeShape>,
    openings: Vec<TableOpening>,
}

struct TableOpening {
    table: &'static str,
    fill: Box<dyn FnOnce(&mut World)>,
}

struct PendingExtension {
    table: &'static str,
    columns: Vec<ColumnSchema>,
}

impl WorldBuilder {
    pub fn module<M: Module>(&mut self) -> &mut Self {
        M::build(self);
        self
    }

    pub fn table<T: Table>(&mut self) -> &mut Self {
        self.tables.insert(T::NAME, T::schema());
        self
    }

    pub fn extend<E: Extension>(&mut self) -> &mut Self {
        self.extensions.push(PendingExtension {
            table: <E::Table as TableName>::NAME,
            columns: E::columns(),
        });
        self
    }

    pub fn schedule(&mut self) -> &mut Schedule {
        &mut self.schedule
    }

    pub fn despawn<T: TableName>(&mut self, leaving: impl IntoPipeline<Despawn<T>>) -> &mut Self {
        self.lifecycle
            .push(LifecycleStage::removal(leaving.into_pipeline()));
        self
    }

    pub fn spawn<T: TableName, R: Record, S: System>(
        &mut self,
        arriving: impl IntoPipeline<R>,
        system: S,
    ) -> &mut Self {
        self.lifecycle.push(LifecycleStage::founding::<T, R, S>(
            arriving.into_pipeline(),
            system,
        ));
        self
    }

    pub fn rows<T: Table>(&mut self, rows: usize) -> &mut Self {
        self.rows.insert(T::NAME, rows);
        self
    }

    pub fn stored_in<T: Table>(&mut self, store: &'static str) -> &mut Self {
        self.owners.insert(T::NAME, store);
        self
    }

    pub fn create<E: Entity>(
        &mut self,
        count: usize,
        create: impl Fn(usize) -> E + 'static,
    ) -> &mut Self {
        self.populate::<E>(count, move |rows, index| create(index).store(rows, index))
    }

    pub fn grid<E: Entity>(
        &mut self,
        shape: LatticeShape,
        create: impl Fn(usize) -> E + 'static,
    ) -> &mut Self {
        self.lattice::<E>(shape, move |rows, index| create(index).store(rows, index))
    }

    pub fn populate<T: Table>(
        &mut self,
        rows: usize,
        fill: impl Fn(&mut T::Mirror, usize) + 'static,
    ) -> &mut Self {
        self.openings.push(TableOpening {
            table: T::NAME,
            fill: Box::new(move |world| world.fill::<T>(fill)),
        });
        self.table::<T>().rows::<T>(rows)
    }

    pub fn lattice<T: Table>(
        &mut self,
        shape: LatticeShape,
        fill: impl Fn(&mut T::Mirror, usize) + 'static,
    ) -> &mut Self {
        self.lattices.insert(T::NAME, shape);
        self.populate::<T>(shape.rows(), fill)
    }

    pub fn parameters<P: Parameters>(&mut self, parameters: P) -> &mut Self {
        self.supplies
            .insert(ConfigId::of::<P>(), Source::fixed(parameters));
        self
    }

    pub fn step<S: System>(&mut self, system: S) -> &mut Self {
        self.step_every(Cadence::Daily, system)
    }

    #[doc(hidden)]
    pub fn derived_step<S: System>(&mut self, system: S, columns: Vec<ColumnId>) {
        let name = system.spec().name;
        self.schedule
            .resolve_conflicts(ConflictRule::Registration)
            .stage(name, system)
            .derived(columns);
    }

    #[doc(hidden)]
    pub fn ranked_batch<S: System>(&mut self, cadence: Cadence, system: S) {
        let name = system.spec().name;
        let batch = crate::schedule::tiled(system, |world: &World| {
            let width = world.device.workgroup();
            bad_econ_compute::system::Tiling::whole(width as usize, width)
        });
        self.schedule
            .resolve_conflicts(ConflictRule::Registration)
            .stage(name, batch)
            .every(cadence);
    }

    pub fn step_every<S: System>(&mut self, cadence: Cadence, system: S) -> &mut Self {
        let name = system.spec().name;
        self.schedule
            .resolve_conflicts(ConflictRule::Registration)
            .stage(name, system)
            .every(cadence);
        self
    }

    pub fn extent(&mut self, name: &'static str, count: u32) -> &mut Self {
        self.extents = self.extents.with(name, count);
        self
    }

    pub fn fault<F: Fault>(&mut self) -> &mut Self {
        self.faults.push(FaultId::of::<F>());
        self
    }

    pub fn config<C: Constant>(
        &mut self,
        argument: impl Fn() -> C::RuntimeArg + Send + Sync + 'static,
    ) -> &mut Self
    where
        C::RuntimeArg: 'static,
    {
        self.source::<C>(argument)
    }

    pub fn resource<C: Resource>(
        &mut self,
        argument: impl Fn() -> C::RuntimeArg + Send + Sync + 'static,
    ) -> &mut Self
    where
        C::RuntimeArg: 'static,
    {
        self.source::<C>(argument)
    }

    fn source<C: LaunchArg>(
        &mut self,
        argument: impl Fn() -> C::RuntimeArg + Send + Sync + 'static,
    ) -> &mut Self
    where
        C::RuntimeArg: 'static,
    {
        self.supplies
            .insert(ConfigId::of::<C>(), Source::dynamic::<C>(argument));
        self
    }

    fn schemas(&mut self) -> Result<BTreeMap<&'static str, TableSchema>> {
        let extended = self.extensions.drain(..).try_fold(
            std::mem::take(&mut self.tables),
            |mut tables, extension| -> Result<_> {
                tables
                    .get_mut(extension.table)
                    .ok_or_else(|| anyhow!("no module declares the table {}", extension.table))?
                    .columns
                    .extend(extension.columns);
                Ok(tables)
            },
        )?;
        extended.values().try_for_each(|schema| {
            let mut seen = BTreeSet::<ColumnId>::new();
            schema
                .columns
                .iter()
                .find(|column| !seen.insert(column.id))
                .map_or(Ok(()), |column| {
                    Err(anyhow!(
                        "{}::{} is declared twice",
                        column.id.table,
                        column.id.name
                    ))
                })
        })?;
        Ok(extended)
    }

    fn stores(&self, device: &Device, schemas: BTreeMap<&'static str, TableSchema>) -> Vec<Store> {
        let plots = schemas.into_iter().fold(
            BTreeMap::<&'static str, Vec<Plot>>::new(),
            |mut plots, (name, schema)| {
                let owner = self.owners.get(name).copied().unwrap_or(name);
                let rows = self.rows.get(name).copied().unwrap_or(0);
                let shape = TableShape::over(schema, &self.extents);
                plots.entry(owner).or_default().push(Plot {
                    lattice: self.lattices.get(name).copied(),
                    ..Plot::new(shape, rows)
                });
                plots
            },
        );
        plots
            .into_iter()
            .map(|(owner, plots)| Store::laid(device, owner, plots))
            .collect()
    }

    pub fn build(mut self, device: Device, seed: u64) -> Result<World> {
        let schemas = self.schemas()?;
        let policies = PolicyPlan::of(schemas.values());
        let opened = policies.resets.iter().map(|reset| reset.column);
        let opened = opened
            .chain(self.openings.iter().flat_map(|opening| {
                let columns = schemas[opening.table].columns.iter();
                columns.map(|column| column.id)
            }))
            .collect::<BTreeSet<_>>();
        let unopened = schemas
            .values()
            .flat_map(|schema| &schema.columns)
            .filter(|column| column.opening != Opening::Supplied && !opened.contains(&column.id))
            .map(|column| column.id)
            .collect::<BTreeSet<_>>();
        let raised = self
            .schedule
            .faults()
            .into_iter()
            .chain(self.lifecycle.iter().flat_map(LifecycleStage::faults));
        let fault_kinds = FaultKinds::new(self.faults.iter().copied().chain(raised));
        let mut world = World::hosted(Hosting {
            faults: fault_kinds.control(&device),
            extents: self.extents.clone(),
            fault_kinds,
            moment: Moment {
                seed,
                ..Moment::default()
            },
            device,
        });
        self.stores(&world.device, schemas)
            .into_iter()
            .for_each(|store| world.keep(store));
        world.unopened = Arc::new(unopened);
        world.supplies = Arc::new(self.supplies);
        world.lifecycle = self.lifecycle;
        world.schedule = Some(self.schedule.compile(&world)?);
        self.openings
            .into_iter()
            .for_each(|opening| (opening.fill)(&mut world));
        Ok(world)
    }

    pub fn open(self, seed: u64) -> Result<World> {
        let mut world = self.build(Device::shared()?, seed)?;
        world.open()?;
        Ok(world)
    }

    pub fn count(&self, key: KeyCount) -> u32 {
        self.extents.count(key)
    }
}
