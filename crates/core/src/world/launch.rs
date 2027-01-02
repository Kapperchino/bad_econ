mod derived;
mod rows;
use super::incremental::{Action, Subject, Work, record};
use super::{Recorder, World, audit::ClaimMarks, past::Past, store::Supply};
use crate::{
    fault::{DoubleClaim, FaultId, Faults, FaultsLaunch},
    filter::{ActiveSet, FilterPlan, Observers},
    gift::OpenGift,
    schedule::{StageLaunch, StageTiling},
    stream::{Counts, Layout, StreamStore, Words},
    system::{
        ClockInput, ClockInputLaunch, ConfigId, Echoing, Extent, FilterTouch, LaneMode, Lanes,
        StreamBinding, StreamBindings, System, SystemInstance, SystemSpec, Touch,
    },
    table::{ColumnId, Marking, PartSchema, TableLayout},
};
use bad_econ_compute::{
    Device,
    capabilities::SIMDGROUP_WIDTH,
    gpu::device::MAX_WORKGROUP_SIZE,
    memo::Memo,
    system::{
        AccessScope, AsBufferArg, BoundArgument, Cast, Gift, IndexId, ProgramHost, SpecKey, Stage,
        StandIn, Standings, Tiling, Tracing, Writers,
    },
};
use derived::{Derivation, Refresh};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    sync::{Arc, Mutex, OnceLock},
};

struct PlannedTable {
    name: &'static str,
    layout: TableLayout,
    marks: TableLayout,
    shared: TableLayout,
    marking: Marking,
    parts: Arc<[PartSchema]>,
}

pub(super) struct LaunchPlan {
    rows: OnceLock<Option<rows::Rows>>,
    sources: Vec<Arc<bad_econ_compute::system::RuleSource>>,
    derivation: Option<Derivation>,
    tables: Vec<PlannedTable>,
    indexes: Vec<IndexId>,
    past: Vec<Past>,
    written: Arc<BTreeSet<ColumnId>>,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct PlanKey {
    kinds: Vec<SpecKey>,
    tables: u64,
}

pub enum Offer {
    Given(StandIn),
    Unknown,
    Elsewhere,
}

struct Standing {
    supply: Supply,
    stand_in: StandIn,
}

#[derive(Default)]
pub(super) struct LaunchPlans {
    streams: Mutex<Vec<crate::Buffer>>,
    plans: Memo<PlanKey, LaunchPlan>,
    loads: Memo<PlanKey, Vec<Range<usize>>>,
    written: Memo<BTreeSet<ColumnId>, BTreeSet<ColumnId>>,
    standings: Mutex<BTreeMap<ConfigId, Standing>>,
    pub(super) claims: ClaimMarks,
}

impl LaunchPlans {
    fn standing(&self, config: ConfigId, supply: &Supply) -> StandIn {
        let mut standings = self.standings.lock().expect("standings");
        let held = standings
            .get(&config)
            .filter(|standing| Arc::ptr_eq(&standing.supply, supply))
            .map(|standing| standing.stand_in.clone());
        held.unwrap_or_else(|| {
            let stand_in = supply.argument().stand_in();
            standings.insert(
                config,
                Standing {
                    supply: supply.clone(),
                    stand_in: stand_in.clone(),
                },
            );
            stand_in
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
            Lanes::Tile(tile) => items * tile.width() as usize,
            _ => items.max(1) * self.width as usize,
        };
        Tiling::whole(threads, self.width).sharing(items)
    }
}

impl World {
    pub(crate) fn with_stream_buffers<T>(
        &self,
        sizes: &[usize],
        run: impl FnOnce(&[crate::Buffer]) -> T,
    ) -> T {
        let pool = &self.plans.streams;
        let mut spare = std::mem::take(&mut *pool.lock().expect("stream buffers"));
        let buffers = sizes
            .iter()
            .map(|&words| {
                let best = spare
                    .iter()
                    .enumerate()
                    .map(|(slot, buffer)| (slot, bad_econ_compute::system::word_count(buffer)))
                    .filter(|(_, capacity)| (words..=words.saturating_mul(2)).contains(capacity))
                    .min_by_key(|(_, capacity)| *capacity);
                match best {
                    Some((slot, _)) => spare.swap_remove(slot),
                    None => self.device.empty(words),
                }
            })
            .collect::<Vec<_>>();
        drop(spare);
        let result = run(&buffers);
        *pool.lock().expect("stream buffers") = buffers;
        result
    }

    pub fn lane_mode(&self, lanes: Lanes) -> LaneMode {
        lanes.mode(&self.device)
    }

    pub(crate) fn query_mode(
        &self,
        spec: &SystemSpec,
        work: &[bad_econ_compute::system::QueryWork],
    ) -> LaneMode {
        bad_econ_compute::system::QueryWork::mode(spec, work, &self.device, |name| {
            self.table(name).rows
        })
    }

    pub fn instance<S: System>(&self, system: S) -> SystemInstance {
        self.instance_over(system, StreamBindings::default())
    }

    pub fn instance_over<S: System>(&self, system: S, streams: StreamBindings) -> SystemInstance {
        self.instance_offered(system, streams, &|_| Offer::Elsewhere)
    }

    pub fn instance_offered<S: System>(
        &self,
        system: S,
        streams: StreamBindings,
        offered: &dyn Fn(ConfigId) -> Offer,
    ) -> SystemInstance {
        let standings = self.standings(&system, offered);
        let spec = SystemSpec::under(&system, &standings);
        let mode = self.query_mode(&spec, S::QUERY_WORK);
        SystemInstance::new(system, standings, &self.extents, mode, streams)
    }

    pub fn standings<S: System>(
        &self,
        system: &S,
        offered: &dyn Fn(ConfigId) -> Offer,
    ) -> Standings {
        let standing = |&config: &ConfigId| {
            let stand_in = match offered(config) {
                Offer::Given(stand_in) => Some(stand_in),
                Offer::Unknown => None,
                Offer::Elsewhere => {
                    let supply = self.supplies.get(&config);
                    supply.map(|supply| self.plans.standing(config, supply))
                }
            };
            stand_in.map(|stand_in| (config, stand_in))
        };
        match &SystemSpec::shared(system).tracing {
            Tracing::Awaiting(configs) => {
                Standings::given(configs.iter().filter_map(standing).collect())
            }
            Tracing::Listed | Tracing::Traced { .. } | Tracing::Untraced => Standings::Withheld,
        }
    }

    fn lent(&self, spec: &SystemSpec) -> SystemSpec {
        let lends = |table: &'static str| {
            !spec.spare.tables.contains(&table) || self.tables.contains_key(table)
        };
        let held = |tables: &[&'static str]| {
            let tables = tables.iter().copied();
            tables.filter(|&table| lends(table)).collect()
        };
        let touched = |touches: &[Touch]| {
            let touches = touches.iter().copied();
            touches.filter(|touch| lends(touch.column.table)).collect()
        };
        let indexes = spec.indexes.iter().copied();
        SystemSpec {
            reads: touched(&spec.reads),
            writes: touched(&spec.writes),
            indexes: indexes.filter(|index| lends(index.column.table)).collect(),
            tables: held(&spec.tables),
            opened: held(&spec.opened),
            loose: held(&spec.loose),
            ..spec.clone()
        }
    }

    pub(super) fn lent_all(&self, casts: &[Cast]) -> Vec<SystemSpec> {
        casts.iter().map(|cast| self.lent(&cast.spec)).collect()
    }

    pub(super) fn written(&self, specs: &[SystemSpec]) -> BTreeSet<ColumnId> {
        specs
            .iter()
            .flat_map(|spec| match spec.scope {
                AccessScope::Everything => self.stored_with(&spec.loose),
                AccessScope::Listed | AccessScope::Reads => BTreeSet::new(),
            })
            .chain(
                specs
                    .iter()
                    .flat_map(|spec| &spec.writes)
                    .flat_map(|touch| self.settled_with(touch.column)),
            )
            .collect()
    }

    fn live_columns(&self, specs: &[SystemSpec]) -> BTreeSet<ColumnId> {
        let mut columns = BTreeSet::new();
        for spec in specs {
            columns.extend(
                spec.reads
                    .iter()
                    .chain(&spec.writes)
                    .map(|touch| touch.column),
            );
            match &spec.tracing {
                Tracing::Traced { addresses, .. } if spec.scope == AccessScope::Listed => {
                    columns.extend(
                        addresses
                            .iter()
                            .filter(|column| self.tables.contains_key(column.table)),
                    );
                }
                _ => columns.extend(
                    spec.opened
                        .iter()
                        .flat_map(|table| self.tables.columns(table)),
                ),
            }
        }
        columns
    }

    fn plan(&self, casts: &[Cast]) -> LaunchPlan {
        let specs = self.lent_all(casts);
        let columns = self.live_columns(&specs);
        let tables = specs
            .iter()
            .filter_map(|spec| match spec.extent {
                Extent::Rows { table, .. } => Some(table),
                Extent::Records { .. } | Extent::Listed { .. } | Extent::Dispatched => None,
            })
            .chain(columns.iter().map(|column| column.table))
            .chain(columns.iter().flat_map(|&column| self.named_homes(column)))
            .chain(specs.iter().flat_map(|spec| spec.tables.iter().copied()))
            .collect::<BTreeSet<_>>();
        let indexes = specs
            .iter()
            .flat_map(|spec| spec.indexes.iter().copied())
            .collect::<BTreeSet<_>>();
        let contested = specs
            .iter()
            .flat_map(|spec| spec.past.iter().copied())
            .collect::<BTreeSet<_>>();
        let kept = contested
            .iter()
            .flat_map(|&column| self.named_homes(column))
            .collect::<BTreeSet<_>>();
        let layout = |name: &str, columns: &BTreeSet<ColumnId>| {
            let table = self.table(name);
            table.layout.retain(|column| columns.contains(&column))
        };
        let written = self.written(&specs);
        let claimed = specs
            .iter()
            .flat_map(SystemSpec::claimed_writes)
            .collect::<BTreeSet<_>>();
        let loose = specs
            .iter()
            .flat_map(|spec| spec.scope.loose(spec.loose.clone()))
            .collect::<BTreeSet<_>>();
        let marking = |name: &str| match specs.as_slice() {
            [spec] if spec.aligned_rows.contains(&name) => Marking::Aligned,
            [spec] if spec.whole_rows.contains(&name) => Marking::WholeRow,
            [spec] if spec.deferred_rows.contains(&name) => Marking::OnWrite,
            _ => Marking::Cells,
        };
        LaunchPlan {
            rows: OnceLock::new(),
            sources: casts
                .iter()
                .filter_map(|cast| cast.spec.tracing.source().cloned())
                .collect(),
            derivation: Derivation::of(self, &specs),
            tables: tables
                .iter()
                .map(|&name| {
                    let layout = layout(name, &columns);
                    let shared = layout.retain(|column| {
                        written.contains(&column)
                            && matches!(marking(column.table), Marking::Cells | Marking::Aligned)
                    });
                    let contested = self.table(name).schema.together(&claimed);
                    let marks = shared.retain(|column| {
                        marking(column.table) == Marking::Cells
                            && (loose.contains(column.table) || contested.contains(&column))
                    });
                    PlannedTable {
                        name,
                        layout,
                        marks,
                        shared,
                        marking: marking(name),
                        parts: self
                            .tables
                            .partitions(name)
                            .map(|partition| partition.part)
                            .filter(|part| tables.contains(part.name))
                            .collect(),
                    }
                })
                .collect(),
            indexes: indexes.into_iter().collect(),
            past: kept
                .into_iter()
                .map(|table| Past {
                    table,
                    columns: layout(table, &contested),
                    echoing: match self.tables.seating().contains(table) {
                        true => Echoing::Silent,
                        false => echoing(casts, table),
                    },
                })
                .collect(),
            written: self.plans.written.get(written.clone(), || written),
        }
    }

    fn crew(&self, instance: &SystemInstance) -> Crew {
        let lanes = instance.spec.lanes;
        let lanes = lanes.under(instance.lane_mode);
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
                Lanes::Single | Lanes::Tile(_) | Lanes::Workgroup | Lanes::Search => {
                    self.device.workgroup()
                }
            },
        }
    }

    fn tiling(
        &self,
        instance: &SystemInstance,
        streams: &StreamSet,
        configs: &mut Vec<BoundArgument>,
    ) -> Tiling {
        let crew = self.crew(instance);
        match instance.spec.extent {
            Extent::Rows { table, .. } => match &instance.spec.filter {
                Some(filter) => match FilterPlan::of(filter) {
                    FilterPlan::Changed(changes) => {
                        let span = match crew.lanes {
                            Lanes::Single => crew.width,
                            _ => 1,
                        };
                        changes.prepare(
                            filter,
                            filter.name,
                            self,
                            span,
                            crew.over(self.table(table).rows),
                            configs,
                        )
                    }
                    FilterPlan::Cached(plan) | FilterPlan::Counted { build: plan, .. } => {
                        let active = self.cached(filter, *plan);
                        match crew.lanes {
                            Lanes::Single => active.tiling(crew.width),
                            Lanes::Tile(tile) => active.tiled(&self.device, tile.width()),
                            _ => crew.over(self.table(table).rows),
                        }
                    }
                    FilterPlan::Prepared(plan) => {
                        let rows = ActiveSet::build(filter, self, plan());
                        configs.push(rows.argument(filter));
                        rows.tiling(crew.width)
                    }
                },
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
                let read = |binding: &StreamBinding| streams.store(&binding.label).read_argument();
                let emit = |binding: &StreamBinding| streams.store(&binding.label).emit_argument();
                let StreamBindings {
                    input,
                    emitted,
                    looked,
                } = &instance.streams;
                let input = input.iter().map(read);
                input
                    .chain(emitted.iter().map(emit))
                    .chain(looked.iter().map(read))
                    .map(|argument| argument.argument)
            })
            .chain(counts)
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

    fn cached(
        &self,
        filter: &FilterTouch,
        plan: fn() -> crate::pipeline::CompiledPipeline,
    ) -> Arc<ActiveSet> {
        self.table(filter.table)
            .derived
            .active(filter.name, || ActiveSet::build(filter, self, plan()))
    }

    fn active_arguments(&self, casts: &[Cast]) -> Vec<BoundArgument> {
        casts
            .iter()
            .filter_map(|cast| cast.spec.filter.as_ref())
            .filter_map(|filter| match FilterPlan::of(filter) {
                FilterPlan::Cached(plan) | FilterPlan::Counted { build: plan, .. } => {
                    Some(self.cached(filter, *plan).argument(filter))
                }
                FilterPlan::Prepared(_) | FilterPlan::Changed(_) => None,
            })
            .collect()
    }

    pub fn supplies(&self, config: ConfigId) -> bool {
        self.supplies.contains_key(&config)
    }

    fn supplied(&self, casts: &[Cast]) -> Vec<BoundArgument> {
        casts
            .iter()
            .flat_map(|cast| cast.spec.sources())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .filter_map(|config| self.supplies.get(&config))
            .map(|supply| supply.argument())
            .collect()
    }

    pub fn launch_over(&self, instances: &[SystemInstance], streams: &StreamSet) {
        self.launch_bound(instances, streams, Vec::new());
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
                    let store = totals.listed(list);
                    let crew = self.crew(first);
                    let tiling = crew.over(store.capacity);
                    let outputs = systems
                        .iter()
                        .flat_map(|system| &system.spec.tallies)
                        .any(|tally| tally.posted().is_some());
                    Some(match (store.layout, crew.lanes, outputs) {
                        (Layout::Packed { width }, Lanes::Single, false) if width == crew.width => {
                            tiling.indirect(&store.words, Counts::dispatch_word(store.slot))
                        }
                        _ => tiling,
                    })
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
        mut configs: Vec<BoundArgument>,
    ) {
        let casts = instances
            .iter()
            .map(SystemInstance::cast)
            .collect::<Vec<_>>();
        let plan = self.admitted(&casts);
        let derived = plan
            .derivation
            .as_ref()
            .filter(|rule| configs.is_empty() && rule.available(self));
        let idle = |instance: &&SystemInstance| {
            let current=derived.is_some_and(|rule| rule.idle(self))
                || instance.spec.filter.as_ref().is_some_and(|filter| {
                    matches!(FilterPlan::of(filter), FilterPlan::Changed(changes) if changes.idle(filter,self))
                });
            if current && let Extent::Rows { table, .. } = instance.spec.extent {
                record(
                    self,
                    Subject::Rule(instance.spec.name),
                    Action::Hit,
                    || "unchanged inputs".into(),
                    self.table(table).rows,
                    Work::None,
                );
            }
            current
        };
        let vacant = || {
            instances.iter().all(|system| {
                let spec = &system.spec;
                spec.visits_all_rows()
                    .is_some_and(|table| self.table(table).rows == 0)
                    && spec.gifts.is_empty()
                    && spec.emits.is_empty()
                    && spec.tallies.is_empty()
                    && spec.resources.is_empty()
                    && spec.configs.is_empty()
                    && spec.journals.is_empty()
            })
        };
        if let Some(first) = instances.first().filter(|first| !idle(first) && !vacant()) {
            let tiling = self.tiling(first, streams, &mut configs);
            let tiling = match derived {
                Some(rule) => rule.prepare(self, first.keys, tiling, &mut configs),
                None => tiling,
            };
            let refresh = match (derived, configs.is_empty()) {
                (Some(_), false) => Refresh::Sparse,
                _ => Refresh::Full,
            };
            let journals = refresh.journals(self, instances).unwrap_or_default();
            configs.extend(Observers::argument(self, &journals));
            self.launch_with(instances, streams, tiling, configs);
            for (id, log) in journals {
                self.table(id.column.table).derived.written_log(id, log);
            }
            if let Some(rule) = derived {
                rule.observed(self, refresh);
            }
            plan.past
                .iter()
                .filter(|past| past.echoing == Echoing::EveryRow)
                .for_each(|past| past.close(self.table(past.table)));
        }
    }

    pub(super) fn sources(&self) -> Vec<bad_econ_compute::system::RuleSource> {
        let plans = self.plans.plans.values();
        let mut seen = BTreeSet::new();
        plans
            .iter()
            .flat_map(|plan| &plan.sources)
            .filter(|source| seen.insert(Arc::as_ptr(source)))
            .map(|source| source.as_ref().clone())
            .collect()
    }

    pub fn explain_rule(&self, system: &SystemInstance) -> Option<String> {
        let report = self.reuse_report(std::slice::from_ref(system));
        let details = system
            .spec
            .functions
            .iter()
            .map(|info| format!("compiler {info}"));
        let lines = report.into_iter().chain(details).collect::<Vec<_>>();
        (!lines.is_empty()).then(|| lines.join("\n"))
    }

    pub(crate) fn reusable(&self, systems: &[SystemInstance]) -> bool {
        let casts = systems.iter().map(SystemInstance::cast).collect::<Vec<_>>();
        self.admitted(&casts)
            .derivation
            .as_ref()
            .is_some_and(|rule| rule.available(self))
    }

    pub(crate) fn reuse_report(&self, systems: &[SystemInstance]) -> Option<String> {
        let casts = systems.iter().map(SystemInstance::cast).collect::<Vec<_>>();
        self.admitted(&casts)
            .derivation
            .as_ref()
            .filter(|rule| rule.available(self))
            .map(|rule| rule.description(self))
    }

    fn plan_key(&self, kinds: impl Iterator<Item = SpecKey>) -> PlanKey {
        PlanKey {
            kinds: kinds.collect(),
            tables: self.tables.digest(),
        }
    }

    pub(crate) fn loads(
        &self,
        systems: &[SystemInstance],
        loads: impl FnOnce() -> Vec<Range<usize>>,
    ) -> Arc<Vec<Range<usize>>> {
        let key = self.plan_key(systems.iter().map(|system| system.cast().key));
        self.plans.loads.get(key, loads)
    }

    fn admitted(&self, casts: &[Cast]) -> Arc<LaunchPlan> {
        let key = self.plan_key(casts.iter().map(|cast| cast.key));
        self.plans.plans.get(key, || self.plan(casts))
    }

    pub(crate) fn shares_stage(&self, other: &Self, cast: &Cast) -> bool {
        let tables = self
            .admitted(std::slice::from_ref(cast))
            .tables
            .iter()
            .all(|table| self.table(table.name).coincides(other.table(table.name)));
        let sources = cast.spec.sources().all(|config| {
            match (self.supplies.get(&config), other.supplies.get(&config)) {
                (Some(own), Some(theirs)) => Arc::ptr_eq(own, theirs),
                (None, None) => true,
                _ => false,
            }
        });
        tables && sources
    }

    fn standing_arguments(
        &self,
        casts: &[Cast],
        plan: &LaunchPlan,
        writers: Writers,
        replaced: Option<IndexId>,
    ) -> Vec<BoundArgument> {
        let mut reserved = 0usize;
        let mut arguments = [
            BoundArgument::new::<Faults>(
                "",
                FaultsLaunch::bound(self.faults.buffer_arg(), self.fault_kinds.clone()),
            ),
            BoundArgument::new::<ClockInput>("", ClockInputLaunch::at(self.moment, &self.extents)),
        ]
        .into_iter()
        .chain(plan.tables.iter().flat_map(|planned| {
            let table = self.table(planned.name);
            let marks = match writers.parts {
                0 | 1 => &planned.marks,
                _ => &planned.shared,
            };
            let base = reserved as u32;
            let slots = match planned.marking {
                Marking::WholeRow | Marking::OnWrite => 1,
                Marking::Aligned | Marking::Cells => marks
                    .spans()
                    .iter()
                    .map(|span| span.keys() as usize)
                    .sum::<usize>(),
            };
            reserved += slots * table.stride;
            assert!(
                reserved <= u32::MAX as usize,
                "claim marks exceed the device address space"
            );
            let words = (table.layout.row_words() > 0).then(|| table.words_argument());
            let seats = self
                .tables
                .partitions(planned.name)
                .filter(|partition| planned.parts.contains(&partition.part))
                .flat_map(|partition| partition.arguments());
            words
                .into_iter()
                .chain([table.argument(
                    planned.layout.clone(),
                    planned.parts.clone(),
                    marks.clone(),
                    planned.marking,
                    base,
                )])
                .chain(seats)
                .collect::<Vec<_>>()
        }))
        .chain(
            plan.past
                .iter()
                .flat_map(|past| past.open(&self.device, self.table(past.table))),
        )
        .chain(
            plan.indexes
                .iter()
                .copied()
                .filter(|id| Some(*id) != replaced)
                .map(|id| self.index(id).argument(id)),
        )
        .chain(self.survey_arguments(casts))
        .chain(self.active_arguments(casts))
        .collect::<Vec<_>>();
        if reserved > 0 {
            assert!(
                self.fault_kinds.records(FaultId::of::<DoubleClaim>()),
                "a world with claimed writes must record DoubleClaim"
            );
            arguments.push(
                self.plans
                    .claims
                    .audit(&self.device, reserved, writers, casts),
            );
        }
        arguments
    }

    fn launch_with(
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
        let own = self.stream_arguments(instances, streams);
        let replaced = match instances {
            [system]
                if let Some(filter) = &system.spec.filter
                    && let FilterPlan::Changed(changes) = FilterPlan::of(filter) =>
            {
                changes.replaced_index(&configs)
            }
            _ => None,
        };
        self.host_stage(&casts, tiling.writers(), replaced, |plan, standing| {
            let launch = || {
                (own.is_empty() && configs.is_empty()).then_some(())?;
                instances.first()?.spec.tracing.model()?;
                plan.rows
                    .get_or_init(|| rows::Rows::of(plan, instances))
                    .as_ref()?
                    .launch(self, instances, &tiling)
            };
            if launch().is_none() {
                let arguments = own.into_iter().chain(configs).chain(standing);
                Stage::holding(
                    instances.iter().map(|instance| instance.handle.clone()),
                    arguments,
                )
                .launch(&self.device, tiling);
            }
        });
    }
}

impl ProgramHost for World {
    fn query_mode(
        &self,
        spec: &SystemSpec,
        work: &[bad_econ_compute::system::QueryWork],
    ) -> LaneMode {
        World::query_mode(self, spec, work)
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn host(&self, casts: &[Cast], writers: Writers, launch: impl FnOnce(Vec<BoundArgument>)) {
        self.host_stage(casts, writers, None, |_, standing| launch(standing));
    }
}

impl World {
    fn host_stage(
        &self,
        casts: &[Cast],
        writers: Writers,
        replaced: Option<IndexId>,
        launch: impl FnOnce(&LaunchPlan, Vec<BoundArgument>),
    ) {
        let recorder = Recorder::on(&self.device);
        if let Some(recorder) = &recorder {
            recorder.hosting(self, casts);
        }
        let witness = recorder
            .as_ref()
            .and_then(|recorder| recorder.witness(self));
        let plan = self.admitted(casts);
        let gifts = OpenGift::all(self, gifts(casts));
        let journals = casts
            .iter()
            .flat_map(|cast| cast.spec.journals.iter().copied())
            .map(|id| (id, self.table(id.column.table).derived.journal(id, self)))
            .collect::<BTreeMap<_, _>>();
        let standing = self
            .standing_arguments(casts, &plan, writers, replaced)
            .into_iter()
            .chain(
                casts
                    .iter()
                    .flat_map(|cast| &cast.spec.temporaries)
                    .enumerate()
                    .map(|(slot, space)| crate::model::vector::bind(self, space, slot)),
            )
            .chain(journals.iter().map(|(id, log)| log.argument(self, *id)))
            .chain(gifts.iter().map(OpenGift::argument))
            .chain(self.supplied(casts))
            .chain(witness)
            .collect();
        self.tracked(casts, || launch(&plan, standing));
        gifts.into_iter().for_each(|gift| gift.settle(self));
        self.wrote(&plan.written);
        for filter in casts.iter().filter_map(|cast| cast.spec.filter.as_ref()) {
            if let FilterPlan::Changed(changes) = FilterPlan::of(filter) {
                changes.observed(filter, self);
            }
        }
        for (id, log) in journals {
            let complete = casts.iter().all(|cast| {
                cast.spec.journals.contains(&id)
                    || !cast
                        .spec
                        .writes
                        .iter()
                        .any(|write| write.column == id.column)
            });
            if complete {
                self.table(id.column.table).derived.written_log(id, log);
            }
        }
        if let Some(recorder) = &recorder {
            recorder.hosted(self);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::prelude::*;
    use crate::{
        Ticks,
        fault::Fault,
        policy::{Conserved, Daily, Quantity, Reset},
        system,
        system::{Clock, Config, Group},
        table,
        table::{At, ColumnMarker, Key, KeyCount, Link, Ref, TableName},
        world::WorldBuilder,
    };
    use anyhow::Result;
    use bad_econ_compute::{
        gpu::profiling::Metering,
        storage::words::ticks,
        system::{Chain, FrameArg, Instance, Members},
        testing::device,
    };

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

    #[crate::model]
    fn award(firm: &mut Firm) {
        let previous = firm.score;
        if firm.wage > 12 {
            firm.score = firm.wage * 3 + previous;
        }
        firm.wage += previous;
    }

    #[crate::model]
    fn settle_award(firm: &mut Firm) {
        firm.wage = firm.wage + firm.score;
    }

    #[test]
    fn naga_fuses_row_updates_in_order_on_gpu() -> Result<()> {
        let count = 131;
        let mut world = world(1, count)?;
        let mut market = world.empty::<Firm, FirmMirror>();
        for row in 0..count {
            market.set_wage(row, row as u32);
            market.set_score(row, 7);
        }
        world.upload::<Firm>(&market.cells);
        let systems = [world.instance(award), world.instance(settle_award)];
        let plan = world.admitted(&systems.each_ref().map(SystemInstance::cast));
        world.launch(&systems);
        world.check()?;
        let firms = world.read::<Firm>()?;
        for row in 0..count {
            let wage = row as u32;
            let score = if wage > 12 { wage * 3 + 7 } else { 7 };
            assert_eq!(firms.score(row), score);
            assert_eq!(firms.wage(row), wage + 7 + score);
        }
        let compiled = plan
            .rows
            .get()
            .and_then(Option::as_ref)
            .is_some_and(rows::Rows::compiled);
        assert_eq!(
            compiled,
            world.device.capabilities.backend == bad_econ_compute::capabilities::Backend::Metal
        );
        Ok(())
    }

    pub struct SingleKey;

    impl Key for SingleKey {
        const COUNT: KeyCount = KeyCount::Fixed(1);
    }

    #[table]
    pub struct Register {
        value: Indexed<SingleKey, u32>,
        snapshot: u32,
    }

    #[crate::model]
    #[partitioned(register, key)]
    fn set_register(register: &mut Register, key: At<SingleKey>) {
        register.value[key] = register.id().row() + 9;
    }

    #[crate::model]
    fn snapshot_register(register: &mut Register) {
        register.snapshot = register.value[At::<SingleKey>::new(0u32)];
    }

    #[test]
    fn naga_falls_back_when_fixed_and_current_keys_alias_on_gpu() -> Result<()> {
        let mut builder = WorldBuilder::default();
        builder.populate::<Register>(97, |data, row| data.set_value(row, 0, 555));
        let world = builder.build(device(64)?, 1)?;
        let systems = [
            world.instance(set_register),
            world.instance(snapshot_register),
        ];
        assert!(systems.iter().all(|s| s.spec.tracing.model().is_some()));
        let plan = world.admitted(&systems.each_ref().map(SystemInstance::cast));
        world.launch(&systems);
        world.check()?;
        assert!(plan.rows.get().and_then(Option::as_ref).is_none());
        let data = world.read::<Register>()?;
        for row in 0..97 {
            assert_eq!(data.snapshot(row), row as u32 + 9);
        }
        Ok(())
    }

    #[table]
    pub struct Payee {
        firm: Ref<Firm>,
        amount: u32,
    }

    #[crate::model]
    fn quote_wage(payee: &mut Payee, firms: Firms) {
        payee.amount = firms.at(payee.firm).wage();
    }

    #[test]
    fn naga_relationship_reads_preserve_paths_and_bounds_on_gpu() -> Result<()> {
        let count = 133;
        let mut builder = WorldBuilder::default();
        builder
            .populate::<Firm>(11, |firms, i| {
                firms.set_wage(i, i as u32 + 41);
                firms.set_score(i, 765);
            })
            .populate::<Payee>(count, |rows, i| {
                rows.set_firm(i, if i == 132 { u32::MAX } else { i as u32 % 13 });
            });
        let mut world = builder.build(device(64)?, 7)?;
        let opening = world.read::<Payee>()?;
        let system = world.instance(quote_wage);
        let plan = world.admitted(&[system.cast()]);
        assert!(system.spec.tracing.model().is_some());
        let trace = system.spec.tracing.rule().expect("relationship");
        assert_eq!(trace.paths[&firm::wage::ID], [payee::firm::ID]);
        let systems = [system];
        world.launch(&systems);
        world.check()?;
        let actual = world.read::<Payee>()?;
        let compiled = plan
            .rows
            .get()
            .and_then(Option::as_ref)
            .is_some_and(rows::Rows::compiled);
        assert_eq!(
            compiled,
            world.device.capabilities.backend == bad_econ_compute::capabilities::Backend::Metal
        );
        world.upload::<Payee>(&opening.cells);
        world.launch_with(
            &systems,
            &StreamSet::none(&world),
            Tiling::items(count).parts(1),
            Vec::new(),
        );
        world.check()?;
        let reference = world.read::<Payee>()?;
        for row in 0..count {
            let firm = actual.firm(row);
            assert_eq!(actual.amount(row), if firm < 11 { firm + 41 } else { 0 });
            assert_eq!(actual.amount(row), reference.amount(row));
        }
        Ok(())
    }

    #[table]
    pub struct Portfolio {
        base: u32,
        values: Indexed<Good, u32>,
        #[wide]
        total: u64,
        check: u32,
    }

    #[crate::model]
    #[partitioned(book, good)]
    fn distribute(book: &mut Portfolio, good: At<Good>) {
        book.values[good] = book.base + book.id().row() + good.index();
    }

    #[crate::model]
    fn subtotal(book: &mut Portfolio) {
        let mut sum = 0u32;
        for slot in 0..3u32 {
            sum += book.values[At::<Good>::new(slot)];
        }
        book.total = book.total + (sum as u64) * 4294967297u64;
    }

    #[crate::model]
    fn reconcile(book: &mut Portfolio) {
        let low = book.total as u32;
        if book.id().row() % 2 == 0 {
            book.check = low;
        } else {
            book.check = low + book.base;
        }
    }

    #[test]
    fn naga_row_ir_drives_indexed_writes_reductions_and_wide_fusion_on_gpu() -> Result<()> {
        let count = 131;
        let mut builder = WorldBuilder::default();
        builder.populate::<Portfolio>(count, |books, row| {
            books.set_base(row, row as u32 + 1);
            books.set_total(row, (3u64 << 32) - 5);
        });
        let mut world = builder.build(device(64)?, 7)?;
        let opening = world.read::<Portfolio>()?;
        let groups = [
            vec![world.instance(distribute)],
            vec![world.instance(subtotal), world.instance(reconcile)],
        ];
        for systems in &groups {
            for system in systems {
                assert!(
                    system.spec.tracing.model().is_some(),
                    "missing model IR for {}",
                    system.spec.name
                );
            }
            let casts = systems.iter().map(SystemInstance::cast).collect::<Vec<_>>();
            let plan = world.admitted(&casts);
            world.launch(systems);
            world.check()?;
            let compiled = plan
                .rows
                .get()
                .and_then(Option::as_ref)
                .is_some_and(rows::Rows::compiled);
            assert_eq!(
                compiled,
                world.device.capabilities.backend == bad_econ_compute::capabilities::Backend::Metal,
                "{}",
                systems[0].spec.name
            );
        }
        let data = world.read::<Portfolio>()?;
        world.upload::<Portfolio>(&opening.cells);
        for systems in &groups {
            let items = count * systems[0].keys as usize;
            world.launch_with(
                systems,
                &StreamSet::none(&world),
                Tiling::items(items).parts(1),
                Vec::new(),
            );
        }
        world.check()?;
        assert_eq!(data, world.read::<Portfolio>()?);
        for row in 0..count {
            for key in 0..3 {
                assert_eq!(data.values(row, key), (row * 2 + key + 1) as u32);
            }
            let expected = (3u64 << 32) - 5 + (row as u64 * 6 + 6) * 4294967297;
            assert_eq!(data.total(row), expected);
            assert_eq!(
                data.check(row),
                expected as u32 + if row % 2 == 0 { 0 } else { row as u32 + 1 }
            );
        }
        Ok(())
    }

    #[crate::model]
    mod meters {
        pub struct Meter {
            pub current: u32,
            pub next: u32,
        }
        impl Meter {
            fn tick(&mut self) {
                let old = self.current;
                self.current = self.next;
                self.next = old + 1;
            }
        }
    }

    #[test]
    fn naga_model_methods_use_the_same_row_program_on_gpu() -> Result<()> {
        let mut builder = meters::builder();
        builder.create(129, |i| meters::Meter {
            current: i as u32,
            next: 900,
        });
        let mut world = builder.open(1)?;
        world.advance()?;
        for (i, meter) in world.entities::<meters::Meter>()?.iter().enumerate() {
            assert_eq!(meter.current, 900);
            assert_eq!(meter.next, i as u32 + 1);
        }
        let compiled = world.plans.plans.values().iter().any(|plan| {
            plan.rows
                .get()
                .and_then(Option::as_ref)
                .is_some_and(rows::Rows::compiled)
        });
        assert_eq!(
            compiled,
            world.device.capabilities.backend == bad_econ_compute::capabilities::Backend::Metal
        );
        Ok(())
    }

    #[table]
    pub struct Account {
        balance: i32,
        entries: u32,
    }

    #[crate::model]
    fn post_entry(account: &mut Account) {
        account.entries += 1;
    }

    #[crate::model]
    fn count_overdraft(account: &mut Account) {
        if account.balance < 0 {
            account.entries += 4;
        }
    }

    #[test]
    fn naga_falls_back_before_writing_a_stage_with_a_signed_input_on_gpu() -> Result<()> {
        let mut builder = WorldBuilder::default();
        builder.populate::<Account>(97, |accounts, row| {
            accounts.set_balance(row, row as i32 - 30);
            accounts.set_entries(row, 7);
        });
        let world = builder.build(device(64)?, 9)?;
        let systems = [world.instance(post_entry), world.instance(count_overdraft)];
        let plan = world.admitted(&systems.each_ref().map(SystemInstance::cast));
        world.launch(&systems);
        world.check()?;
        assert!(systems[0].spec.tracing.model().is_some());
        assert!(systems[1].spec.tracing.model().is_none());
        assert!(plan.rows.get().and_then(Option::as_ref).is_none());
        let accounts = world.read::<Account>()?;
        for row in 0..97 {
            assert_eq!(accounts.balance(row), row as i32 - 30);
            assert_eq!(accounts.entries(row), if row < 30 { 12 } else { 8 });
        }
        Ok(())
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

    #[value(settings)]
    #[derive(FrameArg)]
    pub struct Raise {
        rate: u32,
        bonus: u32,
    }

    #[system(threads)]
    #[access(writes(Firm::wage))]
    fn raise_wages(firms: Firms, raise: Config<Raise>, members: Members) {
        if members.item < firms.count() {
            let mut row = firms.claim_at(Ref::<Firm>::new(members.item));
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

    #[system(over = Household)]
    fn project_hours(mut row: HouseholdRow, firms: Option<Firms>) {
        match &firms {
            Some(firms) => {
                let _wage = firms.at(Ref::<Firm>::new(0u32)).pick(firm::wage::ID, 0u32);
            }
            None => {
                let _cash = row.view().pick(household::cash::ID, 0u32);
            }
        }
        row.set_hours(row.hours() + 1);
    }

    #[test]
    fn traced_launch_keeps_addresses_without_reading_unrelated_columns_on_gpu() -> Result<()> {
        let world = world(4, 1)?;
        let system = world.instance(project_hours);
        let plan = world.plan(&[system.cast()]);
        let layout = |name| {
            &plan
                .tables
                .iter()
                .find(|table| table.name == name)
                .expect("projected layout")
                .layout
        };
        assert_eq!(layout(Firm::NAME).spans().len(), 1);
        assert!(layout(Firm::NAME).lists(firm::wage::ID));
        let layout = layout(Household::NAME);
        assert_eq!(layout.spans().len(), 2);
        assert!(layout.lists(household::hours::ID));
        assert!(layout.lists(household::cash::ID));
        assert!(
            system
                .spec
                .observed()
                .iter()
                .all(|touch| touch.column == household::hours::ID)
        );
        assert_eq!(*plan.written, BTreeSet::from([household::hours::ID]));
        world.launch(&[system]);
        world.check()?;
        assert_eq!(world.read::<Household>()?.hours(3), 1);
        let mut builder = WorldBuilder::default();
        builder
            .extent(RING, 4)
            .table::<Household>()
            .rows::<Household>(4);
        let bare = builder.build(device(64)?, 42)?;
        bare.launch(&[bare.instance(project_hours)]);
        bare.check()?;
        assert_eq!(bare.read::<Household>()?.hours(3), 1);
        Ok(())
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
