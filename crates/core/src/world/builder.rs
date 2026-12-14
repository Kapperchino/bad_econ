use super::{
    DayReport, Despawn,
    lifecycle::LifecycleStage,
    store::{ConfigArgument, TableStore, World},
};
use crate::{
    fault::{Fault, FaultId, FaultKinds},
    pipeline::Pipeline,
    policy::PolicyPlan,
    schedule::Schedule,
    stream::Record,
    system::{ConfigId, Moment, System},
    table::{
        ColumnId, ColumnSchema, Extension, Extents, KeyCount, Opening, Table, TableName,
        TableSchema,
    },
};
use anyhow::{Result, anyhow};
use bad_econ_compute::{
    Device,
    system::{Constant, Resource},
};
use cubecl::prelude::LaunchArg;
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
    configs: BTreeMap<ConfigId, ConfigArgument>,
    schedule: Schedule,
    lifecycle: Vec<LifecycleStage>,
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

    pub fn despawn<T: TableName>(&mut self, pipeline: Pipeline<Despawn<T>>) -> &mut Self {
        self.lifecycle.push(LifecycleStage::removal(pipeline));
        self
    }

    pub fn spawn<T: TableName, R: Record, S: System>(
        &mut self,
        pipeline: Pipeline<R>,
        system: S,
    ) -> &mut Self {
        self.lifecycle
            .push(LifecycleStage::founding::<T, R, S>(pipeline, system));
        self
    }

    pub fn rows<T: Table>(&mut self, rows: usize) -> &mut Self {
        self.rows.insert(T::NAME, rows);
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
        self.configs.insert(
            ConfigId::of::<C>(),
            Box::new(move || ConfigId::argument::<C>(argument())),
        );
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

    pub fn build(mut self, device: Device, seed: u64) -> Result<World> {
        let schemas = self.schemas()?;
        let policies = PolicyPlan::of(schemas.values());
        let opened = schemas
            .values()
            .flat_map(|schema| &schema.columns)
            .filter(|column| column.opening == Opening::Supplied)
            .map(|column| column.id)
            .chain(policies.resets.iter().map(|reset| reset.column))
            .collect::<BTreeSet<_>>();
        let extents = self.extents;
        let tables = schemas
            .into_iter()
            .map(|(name, schema)| {
                let rows = self.rows.get(name).copied().unwrap_or(0);
                (
                    name,
                    TableStore::new(&device, Arc::new(schema), &extents, rows),
                )
            })
            .collect();
        let policies_changed = policies.resets.iter().map(|reset| reset.column).collect();
        let fault_kinds = FaultKinds::new(self.faults);
        let faults = device.tensor(&vec![0; fault_kinds.words()]);
        let mut world = World {
            device,
            moment: Moment {
                seed,
                ..Moment::default()
            },
            extents,
            tables,
            policies: Arc::new(policies),
            fault_kinds,
            faults,
            configs: self.configs,
            report: DayReport::default(),
            opened: Arc::new(opened),
            adopted: Vec::new(),
            plans: Default::default(),
            schedule: None,
            lifecycle: self.lifecycle,
            audited: BTreeMap::new(),
            changed: policies_changed,
            retired: BTreeMap::new(),
            identities: BTreeMap::new(),
            audited_identities: BTreeMap::new(),
        };
        let schedule = self.schedule.compile(&world)?;
        world.changed.extend(&schedule.written);
        let committed = world
            .lifecycle
            .iter()
            .flat_map(|stage| &stage.written)
            .copied()
            .collect::<Vec<_>>();
        world.changed.extend(committed);
        world.schedule = Some(schedule);
        Ok(world)
    }

    pub fn count(&self, key: KeyCount) -> u32 {
        self.extents.count(key)
    }
}
