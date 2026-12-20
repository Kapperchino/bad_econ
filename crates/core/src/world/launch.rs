use super::{World, past::Past};
use crate::{
    fault::{Faults, FaultsLaunch},
    filter::ActiveSet,
    gift::OpenGift,
    index::IndexStore,
    schedule::{StageLaunch, StageTiling},
    stream::{Counts, StreamStore, Words},
    system::{
        ClockInput, ClockInputLaunch, ConfigId, Echoing, Extent, FilterTouch, LaneMode, Lanes,
        StreamBindings, System, SystemInstance, SystemSpec,
    },
    table::{ColumnId, TableLayout},
};
use bad_econ_compute::{
    Device,
    capabilities::SIMDGROUP_WIDTH,
    gpu::device::MAX_WORKGROUP_SIZE,
    memo::Memo,
    system::{AccessScope, AsBufferArg, BoundArgument, Cast, Gift, ProgramHost, Stage, Tiling},
};
use std::{any::TypeId, collections::BTreeSet, sync::Arc};

pub(super) struct LaunchPlan {
    tables: Vec<(&'static str, TableLayout)>,
    past: Vec<Past>,
    written: BTreeSet<ColumnId>,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct PlanKey {
    kinds: Vec<TypeId>,
    adopted: Vec<u64>,
}

pub(super) type LaunchPlans = Memo<PlanKey, LaunchPlan>;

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

fn echoing(casts: &[Cast], table: &str) -> Echoing {
    let silent = casts
        .iter()
        .filter(|cast| cast.spec.past.iter().any(|column| column.table == table))
        .any(|cast| cast.spec.echoing() == Echoing::Silent);
    match silent {
        true => Echoing::Silent,
        false => Echoing::EveryRow,
    }
}

fn gifts(casts: &[Cast]) -> impl Iterator<Item = Gift> {
    casts
        .iter()
        .flat_map(|cast| cast.spec.gifts.iter().copied())
}

struct Crew {
    lanes: Lanes,
    width: u32,
}

impl Crew {
    fn over(&self, items: usize) -> Tiling {
        let threads = match self.lanes {
            Lanes::Single => items,
            _ => items.max(1) * self.width as usize,
        };
        Tiling::whole(threads, self.width)
    }
}

impl World {
    pub fn lane_mode(&self, lanes: Lanes) -> LaneMode {
        lanes.mode(&self.device)
    }

    pub fn instance<S: System>(&self, system: S) -> SystemInstance {
        self.instance_over(system, StreamBindings::default())
    }

    pub fn instance_over<S: System>(&self, system: S, streams: StreamBindings) -> SystemInstance {
        let lanes = SystemSpec::shared(&system).lanes;
        SystemInstance::new(system, &self.extents, self.lane_mode(lanes), streams)
    }

    pub(super) fn written(&self, casts: &[Cast]) -> BTreeSet<ColumnId> {
        casts
            .iter()
            .flat_map(|cast| match cast.spec.scope {
                AccessScope::Everything => self.stored_with(&cast.spec.tables),
                AccessScope::Listed | AccessScope::Reads => BTreeSet::new(),
            })
            .chain(
                casts
                    .iter()
                    .flat_map(|cast| &cast.spec.writes)
                    .map(|touch| touch.column),
            )
            .collect()
    }

    fn plan(&self, casts: &[Cast]) -> LaunchPlan {
        let columns = casts
            .iter()
            .flat_map(|cast| cast.spec.reads.iter().chain(&cast.spec.writes))
            .map(|touch| touch.column)
            .chain(
                casts
                    .iter()
                    .flat_map(|cast| &cast.spec.opened)
                    .flat_map(|table| self.table(table).layout.spans())
                    .map(|span| span.column),
            )
            .collect::<BTreeSet<_>>();
        let tables = casts
            .iter()
            .filter_map(|cast| match cast.spec.extent {
                Extent::Rows { table, .. } => Some(table),
                Extent::Records { .. } | Extent::Listed { .. } | Extent::Dispatched => None,
            })
            .chain(columns.iter().map(|column| column.table))
            .chain(
                casts
                    .iter()
                    .flat_map(|cast| cast.spec.tables.iter().copied()),
            )
            .collect::<BTreeSet<_>>();
        let contested = casts
            .iter()
            .flat_map(|cast| cast.spec.past.iter().copied())
            .collect::<BTreeSet<_>>();
        let layouts = |tables: BTreeSet<&'static str>, columns: &BTreeSet<ColumnId>| {
            tables
                .into_iter()
                .map(|name| {
                    let layout = self
                        .table(name)
                        .layout
                        .retain(|column| columns.contains(&column));
                    (name, layout)
                })
                .collect()
        };
        LaunchPlan {
            tables: layouts(tables, &columns),
            past: layouts(
                contested.iter().map(|column| column.table).collect(),
                &contested,
            )
            .into_iter()
            .map(|(table, columns)| Past {
                table,
                columns,
                echoing: echoing(casts, table),
            })
            .collect(),
            written: self.written(casts),
        }
    }

    fn crew(&self, instance: &SystemInstance) -> Crew {
        let mode = self.lane_mode(instance.spec.lanes);
        let lanes = instance.spec.lanes.under(mode);
        let alone = match instance.spec.extent {
            Extent::Rows { table, .. } => self.table(table).rows * instance.keys as usize == 1,
            Extent::Records { .. } | Extent::Listed { .. } | Extent::Dispatched => false,
        };
        Crew {
            lanes,
            width: match lanes {
                Lanes::Plane => SIMDGROUP_WIDTH,
                Lanes::Fixed(width) => width,
                Lanes::Workgroup if alone => MAX_WORKGROUP_SIZE,
                Lanes::Single | Lanes::Workgroup | Lanes::Search => self.device.workgroup(),
            },
        }
    }

    fn tiling(&self, instance: &SystemInstance, streams: &StreamSet) -> Tiling {
        let crew = self.crew(instance);
        match instance.spec.extent {
            Extent::Rows { table, .. } => match &instance.spec.filter {
                Some(filter) => {
                    let active = self.active(filter);
                    let store = active.store();
                    Tiling::whole(store.capacity, crew.width)
                        .indirect(&active.counts().words, Counts::dispatch_word(store.slot))
                }
                None => crew.over(self.table(table).rows * instance.keys as usize),
            },
            Extent::Records { .. } => {
                let store = streams.store(instance.streams.input());
                let tiling = crew.over(store.capacity);
                match crew.lanes {
                    Lanes::Single => {
                        tiling.indirect(&streams.counts.words, Counts::dispatch_word(store.slot))
                    }
                    _ => tiling,
                }
            }
            Extent::Listed { .. } | Extent::Dispatched => {
                panic!("{} needs a tiling at its launch", instance.spec.name)
            }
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
        let counts = (!streams.stores.is_empty())
            .then(|| BoundArgument::new::<Words>("counts", streams.counts.words.buffer_arg()));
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
                let looked = instance
                    .streams
                    .looked
                    .iter()
                    .map(|binding| streams.store(&binding.label).read_argument());
                input
                    .chain(emitted)
                    .chain(looked)
                    .map(|argument| argument.argument)
            })
            .chain(counts)
            .collect()
    }

    fn index_arguments(&self, casts: &[Cast]) -> Vec<BoundArgument> {
        casts
            .iter()
            .flat_map(|cast| &cast.spec.indexes)
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|id| {
                self.table(id.column.table)
                    .derived
                    .index(id, IndexStore::domain(id, self), || {
                        IndexStore::build(&self.device, self.table(id.column.table), id, self)
                    })
                    .argument(id)
            })
            .collect()
    }

    fn survey_arguments(&self, casts: &[Cast]) -> Vec<BoundArgument> {
        casts
            .iter()
            .flat_map(|cast| cast.spec.surveys.iter().copied())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|survey| self.survey(survey).argument(survey))
            .collect()
    }

    fn active(&self, filter: &FilterTouch) -> Arc<ActiveSet> {
        self.table(filter.table)
            .derived
            .active(filter.name, || ActiveSet::build(filter, self))
    }

    fn active_arguments(&self, casts: &[Cast]) -> Vec<BoundArgument> {
        casts
            .iter()
            .filter_map(|cast| cast.spec.filter.as_ref())
            .map(|filter| self.active(filter).argument(filter))
            .collect()
    }

    pub fn supplies(&self, config: ConfigId) -> bool {
        self.configs.contains_key(&config)
    }

    pub(crate) fn own_configs(&self, instances: &[SystemInstance]) -> Vec<BoundArgument> {
        instances
            .iter()
            .flat_map(|instance| instance.spec.sources())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .filter_map(|config| self.configs.get(&config))
            .map(|argument| argument())
            .collect()
    }

    pub fn launch_over(&self, instances: &[SystemInstance], streams: &StreamSet) {
        self.launch_bound(instances, streams, self.own_configs(instances));
    }

    pub fn launch_stage(&self, launch: StageLaunch<'_>) {
        let StageLaunch {
            systems,
            configs,
            tiling,
            totals,
        } = launch;
        let streams = StreamSet::none(self);
        totals.passing(self, systems, |passed| {
            let configs = configs.into_iter().chain(passed).collect();
            let listed = systems.first().and_then(|first| match first.spec.extent {
                Extent::Listed { list } => {
                    Some(self.crew(first).over(totals.listed(list).capacity))
                }
                Extent::Rows { .. } | Extent::Records { .. } | Extent::Dispatched => None,
            });
            match (tiling, listed) {
                (StageTiling::Stated(tiling), _) | (StageTiling::Extent, Some(tiling)) => {
                    self.launch_with(systems, &streams, tiling, configs);
                }
                (StageTiling::Extent, None) => self.launch_bound(systems, &streams, configs),
            }
        });
    }

    pub fn launch_bound(
        &self,
        instances: &[SystemInstance],
        streams: &StreamSet,
        configs: Vec<BoundArgument>,
    ) {
        if let Some(first) = instances.first() {
            let tiling = self.tiling(first, streams);
            self.launch_with(instances, streams, tiling, configs);
            let casts = instances
                .iter()
                .map(SystemInstance::cast)
                .collect::<Vec<_>>();
            self.admitted(&casts)
                .past
                .iter()
                .filter(|past| past.echoing == Echoing::EveryRow)
                .for_each(|past| past.close(self.table(past.table)));
        }
    }

    fn admitted(&self, casts: &[Cast]) -> Arc<LaunchPlan> {
        let key = PlanKey {
            kinds: casts.iter().map(|cast| cast.kind).collect(),
            adopted: self
                .adopted
                .iter()
                .map(|name| self.table(name).layout.digest())
                .collect(),
        };
        self.plans.get(key, || self.plan(casts))
    }

    pub(crate) fn shares_tables(&self, other: &Self, cast: &Cast) -> bool {
        self.admitted(std::slice::from_ref(cast))
            .tables
            .iter()
            .all(|(name, _)| self.table(name).coincides(other.table(name)))
    }

    fn standing_arguments(&self, casts: &[Cast], plan: &LaunchPlan) -> Vec<BoundArgument> {
        [
            BoundArgument::new::<Faults>(
                "",
                FaultsLaunch::bound(self.faults.buffer_arg(), self.fault_kinds.clone()),
            ),
            BoundArgument::new::<ClockInput>("", ClockInputLaunch::at(self.moment, &self.extents)),
        ]
        .into_iter()
        .chain(plan.tables.iter().flat_map(|(name, layout)| {
            let table = self.table(name);
            [table.words_argument(), table.argument(layout.clone())]
        }))
        .chain(
            plan.past
                .iter()
                .flat_map(|past| past.open(&self.device, self.table(past.table))),
        )
        .chain(self.index_arguments(casts))
        .chain(self.survey_arguments(casts))
        .chain(self.active_arguments(casts))
        .collect()
    }

    pub fn launch_with(
        &self,
        instances: &[SystemInstance],
        streams: &StreamSet,
        tiling: Tiling,
        configs: Vec<BoundArgument>,
    ) {
        let casts = instances
            .iter()
            .map(SystemInstance::cast)
            .collect::<Vec<_>>();
        let lanes = instances
            .first()
            .map_or(Lanes::Single, |instance| instance.spec.lanes);
        let tiling = tiling.fitted(&self.device, lanes);
        let plan = self.admitted(&casts);
        let gifts = OpenGift::all(self, gifts(&casts));
        let arguments = self
            .standing_arguments(&casts, &plan)
            .into_iter()
            .chain(gifts.iter().map(OpenGift::argument))
            .chain(self.stream_arguments(instances, streams))
            .chain(configs);
        let stage = Stage::holding(
            instances.iter().map(|instance| instance.handle.clone()),
            arguments,
        );
        self.tracked(&casts, || stage.launch(&self.device, tiling));
        gifts.into_iter().for_each(|gift| gift.settle(self));
        self.wrote(&plan.written);
    }
}

impl ProgramHost for World {
    fn device(&self) -> &Device {
        &self.device
    }

    fn host(&self, casts: &[Cast], launch: impl FnOnce(Vec<BoundArgument>)) {
        let plan = self.admitted(casts);
        let gifts = OpenGift::all(self, gifts(casts));
        let standing = self
            .standing_arguments(casts, &plan)
            .into_iter()
            .chain(gifts.iter().map(OpenGift::argument))
            .collect();
        self.tracked(casts, || launch(standing));
        gifts.into_iter().for_each(|gift| gift.settle(self));
        self.wrote(&plan.written);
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
        system::{Clock, Config, Group},
        table,
        table::{At, Key, KeyCount, Link, Ref, Unique},
        world::WorldBuilder,
    };
    use anyhow::Result;
    use bad_econ_compute::{
        gpu::profiling::Metering,
        storage::words::ticks,
        system::{Chain, FrameArg, Instance, Members},
        testing::device,
    };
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

    #[derive(CubeType, CubeLaunch, FrameArg)]
    pub struct Raise {
        rate: u32,
        bonus: u32,
    }

    #[system(threads)]
    #[access(writes(Firm::wage))]
    fn raise_wages(firms: Firms, raise: Config<Raise>, members: Members) {
        if members.item < firms.count() {
            let mut row = firms.claim(Unique::<Firm>::held_by(&members));
            let wage = row.wage();
            row.set_wage(wage * raise.value.rate + raise.value.bonus);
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
    fn instances_that_write_the_world_keep_their_order_on_gpu() -> Result<()> {
        let firms = 70;
        let mut world = world(1, firms)?;
        let mut opening = world.empty::<Firm, FirmMirror>();
        (0..firms).for_each(|firm| opening.set_wage(firm, firm as u32));
        world.upload::<Firm>(&opening.cells);
        world.device.meter.start(Metering::Launches);
        Chain::on(&world).items(raise_wages).launch(
            [(2, 1), (3, 5), (7, 11)]
                .map(|(rate, bonus)| Instance::of::<Raise>(firms, RaiseLaunch { rate, bonus })),
        );
        let launches = world.device.meter.costs();
        assert_eq!(launches.values().map(|cost| cost.launches).sum::<u64>(), 3);
        world.check()?;
        let raised = world.download::<Firm, FirmMirror>()?;
        (0..firms).for_each(|firm| {
            assert_eq!(raised.wage(firm), ((firm as u32 * 2 + 1) * 3 + 5) * 7 + 11);
        });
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
