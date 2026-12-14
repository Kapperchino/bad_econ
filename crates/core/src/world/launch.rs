use super::{World, store::Wrote};
use crate::{
    fault::{Faults, FaultsLaunch},
    index::IndexStore,
    stream::{Counts, StreamStore, Words},
    system::{
        ClockInput, ClockInputLaunch, ConfigId, Extent, Form, LaneMode, Lanes, StreamBindings,
        System, SystemInstance,
    },
    table::{ColumnId, TableInput, TableInputLaunch, TableLayout},
};
use bad_econ_compute::{
    capabilities::{PlaneWidth, SIMDGROUP_WIDTH},
    system::{AsBufferArg, Binder, BoundArgument, ITEMS, Stage, Tiling},
};
use std::{
    any::TypeId,
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, RwLock},
};

struct LaunchPlan {
    tables: Vec<(&'static str, TableLayout)>,
    written: BTreeSet<ColumnId>,
    form: Form,
}

#[derive(Clone, Default)]
pub struct LaunchPlans {
    known: Arc<RwLock<BTreeMap<Vec<TypeId>, Arc<LaunchPlan>>>>,
}

impl LaunchPlans {
    fn of(
        &self,
        instances: &[SystemInstance],
        plan: impl FnOnce() -> LaunchPlan,
    ) -> Arc<LaunchPlan> {
        let kinds = instances
            .iter()
            .map(|instance| instance.kind)
            .collect::<Vec<_>>();
        let known = self
            .known
            .read()
            .expect("launch plans")
            .get(&kinds)
            .cloned();
        known.unwrap_or_else(|| {
            self.known
                .write()
                .expect("launch plans")
                .entry(kinds)
                .or_insert_with(|| Arc::new(plan()))
                .clone()
        })
    }
}

#[derive(Clone)]
pub struct StreamSet {
    pub counts: Counts,
    pub stores: Vec<StreamStore>,
    pub records: Vec<&'static str>,
}

impl StreamSet {
    pub fn none(world: &World) -> Self {
        Self {
            counts: Counts {
                words: world.faults.clone(),
            },
            stores: Vec::new(),
            records: Vec::new(),
        }
    }

    fn store(&self, label: &str) -> &StreamStore {
        self.stores
            .iter()
            .find(|store| store.label.as_ref() == label)
            .unwrap_or_else(|| panic!("no stream is labelled {label}"))
    }
}

impl World {
    pub fn lane_mode(&self, lanes: Lanes) -> LaneMode {
        match (lanes, self.device.capabilities.plane_width()) {
            (Lanes::Plane, PlaneWidth::Fixed(SIMDGROUP_WIDTH)) => LaneMode::Plane,
            _ => LaneMode::Shared,
        }
    }

    pub fn instance<S: System>(&self, system: S) -> SystemInstance {
        self.instance_over(system, StreamBindings::default())
    }

    pub fn instance_over<S: System>(&self, system: S, streams: StreamBindings) -> SystemInstance {
        let lanes = system.spec().lanes;
        SystemInstance::new(system, &self.extents, self.lane_mode(lanes), streams)
    }

    fn table_arguments(&self, name: &'static str, layout: &TableLayout) -> [BoundArgument; 2] {
        let table = self.table(name);
        [
            table.words_argument(),
            BoundArgument::new::<TableInput>(
                name,
                TableInputLaunch {
                    storage: table.storage,
                    base: table.base as u32,
                    stride: table.stride as u32,
                    rows: table.rows as u32,
                    layout: layout.clone(),
                },
            ),
        ]
    }

    fn plan(&self, instances: &[SystemInstance]) -> LaunchPlan {
        let columns = instances
            .iter()
            .flat_map(|instance| instance.spec.reads.iter().chain(&instance.spec.writes))
            .map(|touch| touch.column)
            .collect::<BTreeSet<_>>();
        let tables = instances
            .iter()
            .filter_map(|instance| match instance.spec.extent {
                Extent::Rows { table, .. } => Some(table),
                Extent::Records { .. } | Extent::Dispatched => None,
            })
            .chain(columns.iter().map(|column| column.table))
            .chain(
                instances
                    .iter()
                    .flat_map(|instance| instance.spec.tables.iter().copied()),
            )
            .collect::<BTreeSet<_>>();
        LaunchPlan {
            tables: tables
                .into_iter()
                .map(|name| {
                    let layout = self
                        .table(name)
                        .layout
                        .retain(|column| columns.contains(&column));
                    (name, layout)
                })
                .collect(),
            written: instances
                .iter()
                .flat_map(|instance| &instance.spec.writes)
                .map(|touch| touch.column)
                .collect(),
            form: match instances
                .iter()
                .any(|instance| instance.spec.form == Form::Raw)
            {
                true => Form::Raw,
                false => Form::Threads,
            },
        }
    }

    fn tiling(&self, instance: &SystemInstance, streams: &StreamSet) -> Tiling {
        let workgroup = self.device.workgroup();
        let width = match instance.spec.lanes {
            Lanes::Plane => SIMDGROUP_WIDTH,
            Lanes::Fixed(width) => width,
            Lanes::Single | Lanes::Workgroup => workgroup,
        };
        let spread = |items: usize| match instance.spec.lanes {
            Lanes::Single => items,
            _ => items.max(1) * width as usize,
        };
        match instance.spec.extent {
            Extent::Rows { table, .. } => Tiling::whole(
                ITEMS,
                spread(self.table(table).rows * instance.keys as usize),
                width,
            ),
            Extent::Records { .. } => {
                let store = streams.store(instance.streams.input());
                let tiling = Tiling::whole(ITEMS, spread(store.capacity), width);
                match instance.spec.lanes {
                    Lanes::Single => {
                        tiling.indirect(&streams.counts.words, Counts::dispatch_word(store.slot))
                    }
                    _ => tiling,
                }
            }
            Extent::Dispatched => panic!("{} needs a tiling at its launch", instance.spec.name),
        }
    }

    pub fn launch(&self, instances: &[SystemInstance]) {
        self.launch_over(instances, &StreamSet::none(self));
    }

    fn stream_arguments(
        &self,
        instances: &[SystemInstance],
        streams: &StreamSet,
    ) -> Vec<BoundArgument> {
        instances
            .iter()
            .flat_map(|instance| {
                let input = instance
                    .streams
                    .input
                    .iter()
                    .map(|binding| streams.store(&binding.label).read_argument());
                let emitted = instance
                    .streams
                    .emitted
                    .iter()
                    .map(|binding| streams.store(&binding.label).emit_argument());
                input.chain(emitted)
            })
            .chain([BoundArgument::new::<Words>(
                "counts",
                streams.counts.words.buffer_arg(),
            )])
            .collect()
    }

    fn index_arguments(&self, instances: &[SystemInstance]) -> Vec<BoundArgument> {
        instances
            .iter()
            .flat_map(|instance| &instance.spec.indexes)
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|id| {
                self.indexes
                    .borrow_mut()
                    .entry(id)
                    .or_insert_with(|| {
                        IndexStore::build(&self.device, self.table(id.column.table), id, self)
                    })
                    .argument(id)
            })
            .collect()
    }

    pub fn supplies(&self, config: ConfigId) -> bool {
        self.configs.contains_key(&config)
    }

    pub(crate) fn own_configs(&self, instances: &[SystemInstance]) -> Vec<BoundArgument> {
        instances
            .iter()
            .flat_map(|instance| &instance.spec.configs)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .filter_map(|config| self.configs.get(config))
            .map(|argument| argument())
            .collect()
    }

    pub fn launch_over(&self, instances: &[SystemInstance], streams: &StreamSet) {
        self.launch_bound(instances, streams, self.own_configs(instances));
    }

    pub fn launch_bound(
        &self,
        instances: &[SystemInstance],
        streams: &StreamSet,
        configs: Vec<BoundArgument>,
    ) {
        if let Some(first) = instances.first() {
            let tiling = self.tiling(first, streams);
            self.launch_tiled(instances, streams, configs, tiling);
        }
    }

    pub fn launch_tiled(
        &self,
        instances: &[SystemInstance],
        streams: &StreamSet,
        configs: Vec<BoundArgument>,
        tiling: Tiling,
    ) {
        self.launch_with(instances, streams, tiling, |_| configs);
    }

    pub fn launch_with(
        &self,
        instances: &[SystemInstance],
        streams: &StreamSet,
        tiling: Tiling,
        bind: impl FnOnce(&Binder<'_>) -> Vec<BoundArgument>,
    ) {
        let plan = self.plans.of(instances, || self.plan(instances));
        let arguments = [
            BoundArgument::new::<Faults>(
                "",
                FaultsLaunch::bound(self.faults.buffer_arg(), self.fault_kinds.clone()),
            ),
            BoundArgument::new::<ClockInput>("", ClockInputLaunch::at(self.moment, &self.extents)),
        ]
        .into_iter()
        .chain(
            plan.tables
                .iter()
                .flat_map(|(name, layout)| self.table_arguments(name, layout)),
        )
        .chain(self.index_arguments(instances))
        .chain(self.stream_arguments(instances, streams));
        let stage = arguments.fold(
            Stage::new(instances.iter().map(|instance| instance.handle.clone())),
            Stage::bind,
        );
        self.tracked(instances, || match plan.form {
            Form::Raw => stage.launch_whole(&self.device, tiling, bind),
            Form::Rows | Form::Threads => stage.launch_threads(&self.device, tiling, bind),
        });
        self.wrote(|column| Wrote::among(&plan.written, column));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Ticks,
        fault::Fault,
        policy::{Conserved, Daily, Quantity, Reset},
        system,
        system::{Clock, Group},
        table,
        table::{At, Key, KeyCount, Link, Ref},
        world::WorldBuilder,
    };
    use anyhow::Result;
    use bad_econ_compute::{storage::words::ticks, testing::device};
    use cubecl::prelude::*;

    const RING: &str = "ring";

    pub struct Cash;
    pub struct Stock;

    impl Quantity for Cash {
        const NAME: &'static str = "cash";
    }

    impl Quantity for Stock {
        const NAME: &'static str = "stock";
    }

    pub struct Good;
    pub struct RingSlot;

    impl Key for Good {
        const COUNT: KeyCount = KeyCount::Fixed(3);
    }

    impl Key for RingSlot {
        const COUNT: KeyCount = KeyCount::Named(RING);
    }

    pub struct TransitUnderflow;

    impl Fault for TransitUnderflow {}

    #[table(spare_percent = 10)]
    pub struct Household {
        #[policy(Conserved<Cash>)]
        cash: Ticks,
        #[policy(Conserved<Stock>)]
        inventory: Indexed<Good, Ticks>,
        #[underflow(TransitUnderflow)]
        transit: Indexed<Good, Ticks>,
        delivery: Indexed<(Good, RingSlot), Ticks>,
        #[policy(Reset<Daily>)]
        hours: u32,
        employer: Option<Ref<Firm>>,
    }

    #[table]
    pub struct Firm {
        wage: u32,
        score: u32,
    }

    #[system(over = Household, per = Good)]
    #[access(writes(delivery, inventory, transit), faults(TransitUnderflow))]
    fn land_deliveries(mut row: HouseholdRow, good: At<Good>, clock: Clock) {
        let arrived = row.take_delivery(good, clock.slot::<RingSlot>());
        row.add_inventory(good, arrived);
        row.sub_transit(good, arrived);
    }

    #[system(over = Household)]
    #[access(reads(employer, hours, Firm::wage), writes(cash))]
    fn pay_wages(mut row: HouseholdRow, firms: Firms) {
        let employer = row.employer();
        if employer.is_some() {
            let wage = firms.at(employer.target()).wage();
            let hours = row.hours();
            row.add_cash(ticks(wage * hours, 0));
        }
    }

    #[system(over = Household)]
    #[access(writes(hours))]
    fn rest(mut row: HouseholdRow) {
        row.set_hours(0);
    }

    #[system(over = Household, lanes = Plane)]
    #[access(reads(Firm::score), writes(employer))]
    fn choose_employer(mut row: HouseholdRow, firms: Firms, group: Group) {
        let own = row.id().row();
        let candidate = (own + group.lane()) % firms.count();
        let score = firms.at(Ref::<Firm>::new(candidate)).score();
        let best = group.max_by(score, candidate);
        if group.leader() {
            row.set_employer(Link::<Firm>::some(Ref::<Firm>::new(best.id)));
        }
    }

    fn world(households: usize, firms: usize) -> Result<World> {
        let mut builder = WorldBuilder::default();
        builder
            .extent(RING, 4)
            .table::<Household>()
            .table::<Firm>()
            .rows::<Household>(households)
            .rows::<Firm>(firms)
            .fault::<TransitUnderflow>();
        builder.build(device(64)?, 42)
    }

    #[test]
    fn deliveries_land_per_good_and_transit_underflow_faults_on_gpu() -> Result<()> {
        let mut world = world(500, 1)?;
        world.moment.day = 6;
        let mut opening = world.empty::<Household, HouseholdMirror>();
        (0..500).for_each(|row| {
            (0..3).for_each(|good| {
                let arriving = (row * 3 + good) as u64 + (1 << 33);
                opening.set_delivery(row, good, 2, arriving);
                opening.set_delivery(row, good, 1, 7);
                opening.set_transit(row, good, arriving + 7);
            })
        });
        world.upload::<Household>(&opening.cells);
        world.launch(&[world.instance(land_deliveries)]);
        world.check()?;
        let landed = world.download::<Household, HouseholdMirror>()?;
        (0..500).for_each(|row| {
            (0..3).for_each(|good| {
                assert_eq!(
                    landed.inventory(row, good),
                    (row * 3 + good) as u64 + (1 << 33)
                );
                assert_eq!(landed.transit(row, good), 7);
                assert_eq!(landed.delivery(row, good, 2), 0);
                assert_eq!(landed.delivery(row, good, 1), 7);
            })
        });
        opening.set_transit(499, 2, 0);
        world.upload::<Household>(&opening.cells);
        world.launch(&[world.instance(land_deliveries)]);
        let error = world.check().unwrap_err().to_string();
        assert_eq!(error, "day 6 raised TransitUnderflow");
        Ok(())
    }

    #[test]
    fn links_pick_the_best_firm_and_fused_systems_keep_their_order_on_gpu() -> Result<()> {
        let (households, firms) = (300, 70);
        let mut world = world(households, firms)?;
        let score = |firm: usize| (firm * 37 % 23) as u32;
        let mut opening = world.empty::<Household, HouseholdMirror>();
        (0..households).for_each(|row| opening.set_hours(row, row as u32 % 9));
        world.upload::<Household>(&opening.cells);
        let mut market = world.empty::<Firm, FirmMirror>();
        (0..firms).for_each(|firm| {
            market.set_wage(firm, 10 + firm as u32);
            market.set_score(firm, score(firm));
        });
        world.upload::<Firm>(&market.cells);
        world.launch(&[world.instance(choose_employer)]);
        world.launch(&[world.instance(pay_wages), world.instance(rest)]);
        world.check()?;
        let paid = world.download::<Household, HouseholdMirror>()?;
        (0..households).for_each(|row| {
            let employer = (0..32)
                .map(|lane| (row + lane) % firms)
                .max_by_key(|&firm| (score(firm), std::cmp::Reverse(firm)))
                .unwrap_or_default();
            assert_eq!(paid.employer(row), Some(employer as u32));
            assert_eq!(paid.cash(row), (10 + employer as u64) * (row as u64 % 9));
            assert_eq!(paid.hours(row), 0);
        });
        Ok(())
    }
}
