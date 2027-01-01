mod dependencies;
use super::{
    Cadence, ConfigSource, Driver, Gate, Gating, Node, Schedule, StageDeclaration, StageLaunch,
    graph::{Edge, EdgeReason, Graph, StageAccess},
};
use crate::{
    filter::FilterPlan,
    system::{ConfigId, Extent, Form, LaneMode, Lanes, Reach, SystemInstance},
    table::ColumnId,
    tally::Totals,
    world::{Offer, RuleSnapshot, Scope, World, recorded},
};
use anyhow::{Result, anyhow};
use bad_econ_compute::system::{AccessScope, Overlap, Settling, Standings, TallyUse};
use dependencies::Dependencies;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
    ops::Range,
    sync::OnceLock,
};

const STAGE_BINDINGS: usize = 24;
const INDEX_BINDINGS: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pace {
    Stepwise,
    Strides,
}

#[derive(Clone, Copy)]
struct Origin {
    stage: usize,
    pass: usize,
}

struct Placed {
    origin: Origin,
    instance: SystemInstance,
}

#[derive(Default)]
struct Variants {
    tiles: [OnceLock<Box<SystemInstance>>; 4],
    single: OnceLock<Box<SystemInstance>>,
    plane: OnceLock<Box<SystemInstance>>,
    shared: OnceLock<Box<SystemInstance>>,
}

impl Variants {
    fn get(&self, mode: LaneMode, bind: impl FnOnce() -> SystemInstance) -> &SystemInstance {
        let slot = match mode {
            LaneMode::Tile(tile) => &self.tiles[tile as usize],
            LaneMode::Single => &self.single,
            LaneMode::Plane => &self.plane,
            LaneMode::Shared => &self.shared,
        };
        slot.get_or_init(|| Box::new(bind()))
    }
}

struct CompiledPass {
    variants: Vec<Variants>,
    systems: Vec<SystemInstance>,
    origins: Vec<Origin>,
    configs: Vec<ConfigId>,
}

impl CompiledPass {
    fn of(placed: Vec<Placed>, configs: Vec<ConfigId>) -> Self {
        Self {
            variants: placed.iter().map(|_| Default::default()).collect(),
            origins: placed.iter().map(|placed| placed.origin).collect(),
            systems: placed.into_iter().map(|placed| placed.instance).collect(),
            configs,
        }
    }

    fn needed(&self, systems: &[SystemInstance]) -> impl Iterator<Item = ConfigId> {
        let sources = systems.iter().flat_map(|system| system.spec.sources());
        let sources = sources.collect::<BTreeSet<_>>();
        let configs = self.configs.iter().copied();
        configs.filter(move |config| sources.contains(config))
    }
}

enum CompiledStep {
    Passes(Vec<CompiledPass>),
    Stage(usize),
}

struct Reuse {
    columns: Vec<crate::table::ColumnId>,
    settings: Vec<ConfigId>,
    previous: std::sync::Mutex<RuleSnapshot>,
    skips: std::sync::atomic::AtomicU64,
}

impl Reuse {
    fn for_stage(
        declared: &[crate::table::ColumnId],
        access: &StageAccess,
    ) -> Option<BTreeSet<crate::table::ColumnId>> {
        let writes = access
            .writes
            .iter()
            .map(|touch| touch.column)
            .collect::<BTreeSet<_>>();
        let reads = access
            .reads
            .iter()
            .map(|touch| touch.column)
            .collect::<BTreeSet<_>>();
        let stable =
            access.scope == AccessScope::Listed && !writes.is_empty() && reads.is_disjoint(&writes);
        stable.then(|| {
            let mut columns = reads.union(&writes).copied().collect::<BTreeSet<_>>();
            columns.extend(declared);
            for &table in &access.tables {
                if !columns.iter().any(|column| column.table == table) {
                    columns.insert(crate::table::ColumnId { table, name: "" });
                }
            }
            columns
        })
    }

    fn group<C>(
        stages: &[usize],
        declarations: &[StageDeclaration<C>],
        graph: &Graph<'_, C>,
        step: &CompiledStep,
    ) -> Option<Self> {
        let CompiledStep::Passes(passes) = step else {
            None?
        };
        passes
            .iter()
            .all(|pass| {
                pass.configs.is_empty()
                    && pass.systems.iter().all(|system| {
                        !system
                            .spec
                            .functions
                            .iter()
                            .any(|info| info.requires_turn())
                    })
            })
            .then_some(())?;
        let settings = passes
            .iter()
            .flat_map(|pass| &pass.systems)
            .flat_map(|system| system.spec.configs.iter().copied())
            .collect::<BTreeSet<_>>();
        let mut columns = BTreeSet::new();
        for &stage in stages {
            let declared = declarations[stage].derived.as_ref()?;
            let next = Self::for_stage(declared, graph.access(stage))?;
            columns.extend(next);
        }
        Some(Self {
            settings: settings.into_iter().collect(),
            columns: columns.into_iter().collect(),
            previous: Default::default(),
            skips: Default::default(),
        })
    }

    fn current(&self, world: &World) -> bool {
        self.previous
            .lock()
            .expect("derived rule revisions")
            .matches(world, &self.columns, &self.settings)
    }
}

struct PlannedStep<C> {
    reuse: Option<Reuse>,
    stages: Vec<usize>,
    step: CompiledStep,
    cadence: Cadence,
    phase: Option<&'static str>,
    gate: Option<Gate<C>>,
}

pub struct CompiledSchedule<C = World> {
    dependencies: Dependencies,
    stages: Vec<StageDeclaration<C>>,
    steps: Vec<PlannedStep<C>>,
    edges: Vec<Edge>,
    configs: BTreeMap<ConfigId, ConfigSource<C>>,
}

fn offered<C>(configs: &BTreeMap<ConfigId, ConfigSource<C>>, config: ConfigId) -> Offer {
    match configs.contains_key(&config) {
        true => Offer::Unknown,
        false => Offer::Elsewhere,
    }
}

fn crosses(writer: &StageAccess, other: &StageAccess) -> bool {
    writer.writes.iter().any(|write| {
        other.reads(write.column).any(|touch| {
            matches!(
                (write.reach, touch.reach),
                (Reach::Any, _) | (_, Reach::Any)
            )
        })
    })
}

fn resources(stages: &[&StageAccess]) -> usize {
    stages
        .iter()
        .flat_map(|access| &access.resources)
        .map(|touch| (touch.id, touch.bindings))
        .collect::<BTreeMap<_, _>>()
        .into_values()
        .sum()
}

fn tables(stages: &[&StageAccess], world: &World) -> usize {
    stages
        .iter()
        .flat_map(|access| {
            let touched = access.reads.iter().chain(&access.writes);
            touched
                .flat_map(|touch| world.bound_for(touch.column))
                .chain(access.tables.iter().copied())
        })
        .collect::<BTreeSet<_>>()
        .len()
}

fn indexes(stages: &[&StageAccess]) -> usize {
    let indexes = stages
        .iter()
        .flat_map(|access| &access.indexes)
        .collect::<BTreeSet<_>>();
    INDEX_BINDINGS * indexes.len()
}

fn bound_together(stages: &[&StageAccess], world: &World) -> bool {
    let bindings = world.device.client.properties().hardware.max_bindings as usize;
    tables(stages, world) + indexes(stages) + resources(stages)
        <= STAGE_BINDINGS.min(bindings.saturating_sub(6))
}

fn packed(systems: usize, fits: impl Fn(Range<usize>) -> bool) -> Vec<Range<usize>> {
    (0..systems).fold(Vec::<Range<usize>>::new(), |mut loads, at| {
        match loads.last_mut().filter(|load| fits(load.start..at + 1)) {
            Some(load) => load.end = at + 1,
            None => loads.push(at..at + 1),
        }
        loads
    })
}

fn loads(systems: &[SystemInstance], world: &World) -> Vec<Range<usize>> {
    let accesses = systems
        .iter()
        .map(|system| StageAccess::of([system.spec.as_ref()]))
        .collect::<Vec<_>>();
    packed(systems.len(), |load| {
        bound_together(&accesses[load].iter().collect::<Vec<_>>(), world)
    })
}

fn depends(edges: &[Edge], from: &[usize], to: usize) -> bool {
    edges
        .iter()
        .any(|edge| edge.to == to && from.contains(&edge.from))
}

fn same_rows(left: &[SystemInstance], right: &[SystemInstance]) -> bool {
    match (left, right) {
        ([first], [second]) => {
            let a = &first.spec;
            let b = &second.spec;
            let derived = |spec: &crate::system::SystemSpec| {
                spec.tracing.rule().and_then(|rule| rule.derived).is_some()
            };
            derived(a) == derived(b)
                && a.form == Form::Rows
                && b.form == Form::Rows
                && a.lanes == Lanes::Single
                && b.lanes == Lanes::Single
                && a.extent == b.extent
                && a.walk() == b.walk()
                && a.filter
                    .as_ref()
                    .is_none_or(|f| matches!(FilterPlan::of(f), FilterPlan::Cached(_)))
                && a.filter.as_ref().map(|filter| filter.name)
                    == b.filter.as_ref().map(|filter| filter.name)
        }
        _ => false,
    }
}

fn value_words(world: &World, column: ColumnId) -> usize {
    world
        .tables
        .get(column.table)
        .and_then(|table| {
            table
                .layout
                .spans()
                .iter()
                .find(|span| span.column == column)
        })
        .map_or(2, |span| span.value_words() as usize)
}

fn peak_words<'a>(
    systems: impl Iterator<Item = &'a SystemInstance> + Clone,
    world: &World,
) -> usize {
    let last_read = systems
        .clone()
        .enumerate()
        .flat_map(|(at, system)| {
            system
                .spec
                .observed()
                .into_iter()
                .map(move |read| (read.column, at))
        })
        .collect::<BTreeMap<_, _>>();
    let mut live = BTreeMap::new();
    systems
        .enumerate()
        .map(|(at, system)| {
            live.retain(|column, _| last_read[column] >= at);
            let carried = live.values().sum::<usize>();
            for write in &system.spec.writes {
                if last_read.get(&write.column).is_some_and(|&last| last > at) {
                    live.insert(write.column, value_words(world, write.column));
                }
            }
            let local = system
                .spec
                .functions
                .iter()
                .map(|function| function.peak_words)
                .max()
                .unwrap_or_default();
            local
                .saturating_add(system.spec.tracing.private_words())
                .saturating_add(carried)
        })
        .max()
        .unwrap_or_default()
}

fn joins<C>(
    group: &[usize],
    stage: usize,
    declarations: &[StageDeclaration<C>],
    instances: &[Vec<SystemInstance>],
    graph: &Graph<'_, C>,
    world: &World,
) -> bool {
    let first = &declarations[group[0]];
    let next = &declarations[stage];
    let same_extent = same_rows(&instances[group[0]], &instances[stage]);
    let cacheable = match (&first.derived, &next.derived) {
        (None, None) => true,
        (Some(_), Some(_)) => {
            let written = graph.access(stage).written();
            let prior = group.iter().map(|&index| graph.access(index));
            let forward = prior.clone().all(|access| {
                access.read().is_disjoint(&written) && access.written().is_disjoint(&written)
            });
            let consumes = prior
                .flat_map(StageAccess::written)
                .any(|column| graph.access(stage).reads(column).next().is_some());
            forward && consumes
        }
        _ => false,
    };
    let same_gate = cacheable
        && first.cadence == next.cadence
        && first.phase == next.phase
        && first.gate.map(|gate| gate as usize) == next.gate.map(|gate| gate as usize);
    let access = graph.access(stage);
    let independent = group.iter().all(|&member| {
        let other = graph.access(member);
        !crosses(access, other)
            && !crosses(other, access)
            && access.contends(other) == Overlap::Compatible
            && access.overlaps_unlisted(other) == Overlap::Compatible
    });
    let members = group.iter().chain([&stage]);
    let members = members
        .map(|&member| graph.access(member))
        .collect::<Vec<_>>();
    let live = members
        .iter()
        .flat_map(|access| access.reads.iter().chain(&access.writes))
        .map(|touch| touch.column)
        .collect::<BTreeSet<_>>();
    let budget = world.device.capabilities.live_columns();
    let pressure = || {
        peak_words(
            group
                .iter()
                .chain([&stage])
                .flat_map(|&at| instances[at].iter()),
            world,
        )
    };
    same_extent
        && same_gate
        && independent
        && live.len() <= budget
        && pressure() <= budget * 2
        && bound_together(&members, world)
}

fn fuse<C>(
    order: &[usize],
    declarations: &[StageDeclaration<C>],
    instances: &[Vec<SystemInstance>],
    graph: &Graph<'_, C>,
    world: &World,
) -> Vec<Vec<usize>> {
    order
        .iter()
        .fold(Vec::<Vec<usize>>::new(), |mut groups, &stage| {
            let movable = groups
                .iter()
                .rev()
                .take_while(|group| !depends(&graph.edges, group, stage))
                .count();
            let earliest = groups.len().saturating_sub(movable + 1);
            let target = (earliest..groups.len())
                .rev()
                .find(|&at| joins(&groups[at], stage, declarations, instances, graph, world));
            match target {
                Some(at) => groups[at].push(stage),
                None => groups.push(vec![stage]),
            }
            groups
        })
}

fn check_initialized<C>(order: &[usize], graph: &Graph<'_, C>, world: &World) -> Result<()> {
    let mut written = BTreeSet::new();
    order
        .iter()
        .enumerate()
        .take_while(|&(_, &stage)| graph.access(stage).scope != AccessScope::Everything)
        .find_map(|(position, &stage)| {
            let access = graph.access(stage);
            written.extend(access.written());
            access
                .read()
                .into_iter()
                .find(|&column| !world.opens(column) && !written.contains(&column))
                .map(|column| (column, position))
        })
        .map_or(Ok(()), |(column, position)| {
            Err(anyhow!(
                "stage {} of the day reads {}::{} before anything writes it; mark it #[opening] \
                 if the scenario supplies it",
                position + 1,
                column.table,
                column.name
            ))
        })
}

fn instance<C>(
    stages: &[StageDeclaration<C>],
    configs: &BTreeMap<ConfigId, ConfigSource<C>>,
    origin: Origin,
    world: &World,
) -> SystemInstance {
    let pass = &stages[origin.stage].node.passes()[origin.pass];
    (pass.instantiate)(world, &|config| offered(configs, config), None)
}

impl<C> Schedule<C> {
    fn instances(&self, world: &World) -> Vec<Vec<SystemInstance>> {
        (0..self.stages.len())
            .map(|stage| {
                (0..self.stages[stage].node.passes().len())
                    .map(|pass| {
                        instance(&self.stages, &self.configs, Origin { stage, pass }, world)
                    })
                    .collect()
            })
            .collect()
    }

    fn access(&self, instances: &[Vec<SystemInstance>]) -> Vec<StageAccess> {
        self.stages
            .iter()
            .zip(instances)
            .map(|(stage, instances)| match &stage.node {
                Node::Passes(_) => {
                    StageAccess::of(instances.iter().map(|instance| instance.spec.as_ref()))
                }
                Node::Pipeline { .. } | Node::Host { .. } => stage.node.access(),
            })
            .collect()
    }

    fn instantiated(&self, stage: usize, instances: &[SystemInstance]) -> Result<Vec<Placed>> {
        let StageDeclaration { name, node, .. } = &self.stages[stage];
        node.passes()
            .iter()
            .zip(instances)
            .enumerate()
            .scan(BTreeSet::new(), |posted, (at, (pass, instance))| {
                let tallies = pass.spec.tallies.iter().copied();
                let missing = tallies
                    .clone()
                    .filter_map(TallyUse::read)
                    .find(|id| !posted.contains(id.name));
                posted.extend(tallies.filter_map(TallyUse::posted).map(|id| id.name));
                let placed = Placed {
                    origin: Origin { stage, pass: at },
                    instance: instance.clone(),
                };
                Some((pass, missing, placed))
            })
            .map(
                |(pass, missing, placed)| match (missing, pass.spec.extent, &pass.tiling) {
                    (Some(tally), ..) => Err(anyhow!(
                        "{} reads the tally {}, which no earlier pass of {name} posts",
                        pass.spec.name,
                        tally.name
                    )),
                    (None, Extent::Dispatched, None) => Err(anyhow!(
                        "stage {name} launches {}, which runs over no table; register it with \
                         tiled()",
                        pass.spec.name
                    )),
                    _ => Ok(placed),
                },
            )
            .collect()
    }

    fn admitted(&self, passes: &[Placed]) -> Result<()> {
        passes
            .iter()
            .find_map(|placed| {
                let spec = &placed.instance.spec;
                let unread = spec.emits.first().map(|record| {
                    anyhow!(
                        "{} emits {record}, but nothing reads it; start a Pipeline from {}",
                        spec.name,
                        spec.name
                    )
                });
                let misclaimed =
                    spec.gifts
                        .iter()
                        .find_map(|gift| match (gift.settling, spec.extent) {
                            (Settling::Winner { claimant }, Extent::Rows { table, .. })
                                if claimant == table =>
                            {
                                None
                            }
                            (Settling::Winner { claimant }, _) => Some(anyhow!(
                                "{} claims {}::{}, which holds a {claimant}, so it must run over \
                             {claimant}",
                                spec.name,
                                gift.column.table,
                                gift.column.name
                            )),
                            (Settling::Sum(_) | Settling::Most, _) => None,
                        });
                unread.or(misclaimed)
            })
            .map_or(Ok(()), Err)
    }

    fn supplied(&self, passes: &[Placed], world: &World) -> Result<Vec<ConfigId>> {
        self.admitted(passes)?;
        passes
            .iter()
            .flat_map(|placed| {
                let spec = &placed.instance.spec;
                spec.sources().map(move |config| (spec, config))
            })
            .filter_map(|(spec, config)| {
                let scheduled = self.configs.contains_key(&config);
                let held = world.supplies(config) || spec.spare.configs.contains(&config);
                match (scheduled, held) {
                    (true, _) => Some(Ok(config)),
                    (false, true) => None,
                    (false, false) => Some(Err(anyhow!(
                        "{} needs the config {config}, but nothing supplies it",
                        spec.name
                    ))),
                }
            })
            .collect::<Result<BTreeSet<_>>>()
            .map(|configs| configs.into_iter().collect())
    }

    fn step(
        &self,
        stages: &[usize],
        instances: &[Vec<SystemInstance>],
        world: &World,
    ) -> Result<CompiledStep> {
        let passes = stages
            .iter()
            .map(|&stage| self.instantiated(stage, &instances[stage]))
            .collect::<Result<Vec<_>>>()?;
        let launches = match <[_; 1]>::try_from(passes) {
            Ok([series]) => series.into_iter().map(|placed| vec![placed]).collect(),
            Err(fused) => vec![fused.into_iter().flatten().collect::<Vec<_>>()],
        };
        match launches.is_empty() {
            true => Ok(CompiledStep::Stage(stages[0])),
            false => launches
                .into_iter()
                .map(|placed| {
                    let configs = self.supplied(&placed, world)?;
                    Ok(CompiledPass::of(placed, configs))
                })
                .collect::<Result<_>>()
                .map(CompiledStep::Passes),
        }
    }

    pub fn compile(self, world: &World) -> Result<CompiledSchedule<C>> {
        let instances = self.instances(world);
        let graph = Graph::new(
            &self.stages,
            self.access(&instances),
            &self.phases,
            self.conflicts,
        )?;
        let order = graph.order()?;
        check_initialized(&order, &graph, world)?;
        let steps: Vec<PlannedStep<C>> = fuse(&order, &self.stages, &instances, &graph, world)
            .into_iter()
            .map(|stages| {
                let first = &self.stages[stages[0]];
                let step = self.step(&stages, &instances, world)?;
                Ok(PlannedStep {
                    reuse: Reuse::group(&stages, &self.stages, &graph, &step),
                    step,
                    cadence: first.cadence,
                    phase: first.phase,
                    gate: first.gate,
                    stages,
                })
            })
            .collect::<Result<_>>()?;
        let dependencies = Dependencies::compile(&steps, &graph);
        let edges = graph.edges;
        Ok(CompiledSchedule {
            dependencies,
            stages: self.stages,
            steps,
            edges,
            configs: self.configs,
        })
    }
}

impl<C: Driver> CompiledSchedule<C> {
    pub(crate) fn pace(&self) -> Pace {
        let hosted = self
            .stages
            .iter()
            .any(|stage| matches!(stage.node, Node::Host { .. }) || stage.gate.is_some());
        match hosted || !self.configs.is_empty() {
            true => Pace::Stepwise,
            false => Pace::Strides,
        }
    }

    pub fn groups(&self) -> Vec<Vec<&'static str>> {
        self.steps
            .iter()
            .map(|step| {
                step.stages
                    .iter()
                    .map(|&stage| self.stages[stage].name)
                    .collect()
            })
            .collect()
    }

    pub(crate) fn evaluate(
        &self,
        context: &mut C,
        columns: &[crate::table::ColumnId],
    ) -> Result<()> {
        self.dependencies
            .select(&self.steps, context.world(), columns)
            .into_iter()
            .try_for_each(|index| self.run_planned(&self.steps[index], context))
    }

    pub fn run(&self, context: &mut C) -> Result<()> {
        self.steps
            .iter()
            .try_for_each(|planned| self.run_planned(planned, context))
    }

    pub fn run_phase(&self, phase: &'static str, context: &mut C) -> Result<()> {
        recorded(
            context,
            Scope::Phase,
            || phase.to_string(),
            |context| {
                self.dependencies
                    .phase(phase)
                    .try_for_each(|index| self.run_planned(&self.steps[index], context))
            },
        )
    }

    fn name(&self, planned: &PlannedStep<C>) -> String {
        let names = planned.stages.iter().map(|&stage| self.stages[stage].name);
        names.collect::<Vec<_>>().join(" + ")
    }

    pub fn run_stage(&self, name: &str, context: &mut C) -> Result<()> {
        self.steps
            .iter()
            .find(|planned| {
                planned
                    .stages
                    .iter()
                    .any(|&stage| self.stages[stage].name == name)
            })
            .ok_or_else(|| anyhow!("no stage is named {name}"))
            .and_then(|planned| self.run_planned(planned, context))
    }

    fn run_planned(&self, planned: &PlannedStep<C>, context: &mut C) -> Result<()> {
        let gated = planned.gate.map_or(Gating::Run, |gate| gate(context));
        match (planned.cadence.runs_on(context.world().moment.day), gated) {
            (Gating::Run, Gating::Run) => match &planned.reuse {
                Some(reuse) if reuse.current(context.world()) => {
                    use crate::world::incremental::{Action, Subject, Work, record};
                    if let CompiledStep::Passes(passes) = &planned.step {
                        for system in passes.iter().flat_map(|pass| &pass.systems) {
                            if let Extent::Rows { table, .. } = system.spec.extent {
                                record(
                                    context.world(),
                                    Subject::Rule(system.spec.name),
                                    Action::Hit,
                                    || "unchanged stage".into(),
                                    context.world().table(table).rows,
                                    Work::None,
                                );
                            }
                        }
                    }
                    reuse
                        .skips
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    Ok(())
                }
                reuse => {
                    recorded(
                        context,
                        Scope::Stage,
                        || self.name(planned),
                        |context| self.run_step(planned, context),
                    )?;
                    if let Some(reuse) = reuse
                        && RuleSnapshot::available(context.world(), &reuse.settings)
                    {
                        *reuse.previous.lock().expect("derived rule revisions") =
                            RuleSnapshot::of(context.world(), &reuse.columns, &reuse.settings);
                    }
                    Ok(())
                }
            },
            _ => Ok(()),
        }
    }

    fn current(&self, pass: &CompiledPass, world: &World) -> Result<()> {
        pass.systems
            .iter()
            .zip(&pass.origins)
            .filter(|(compiled, _)| matches!(compiled.standings, Standings::Given(_)))
            .find(|(compiled, origin)| {
                instance(&self.stages, &self.configs, **origin, world).key != compiled.key
            })
            .map_or(Ok(()), |(compiled, _)| {
                Err(anyhow!(
                    "{} was traced under other comptime inputs; compile the schedule again",
                    compiled.spec.name
                ))
            })
    }

    fn systems<'a>(
        &self,
        pass: &'a CompiledPass,
        world: &World,
    ) -> std::borrow::Cow<'a, [SystemInstance]> {
        use std::borrow::Cow;
        let mut systems = Cow::Borrowed(pass.systems.as_slice());
        for (at, system) in pass
            .systems
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.work.is_empty())
        {
            let mode = world.query_mode(&system.spec, system.work);
            if mode != system.lane_mode {
                let origin = pass.origins[at];
                let spec = &self.stages[origin.stage].node.passes()[origin.pass];
                let bind = || {
                    (spec.instantiate)(world, &|config| offered(&self.configs, config), Some(mode))
                };
                let cached = pass.variants[at].get(mode, bind);
                let matches = cached.lane_mode == mode
                    && cached.key == system.key
                    && cached.keys == system.keys;
                match (matches, pass.systems.len()) {
                    (true, 1) => systems = Cow::Borrowed(std::slice::from_ref(cached)),
                    (true, _) => systems.to_mut()[at] = cached.clone(),
                    (false, _) => systems.to_mut()[at] = bind(),
                }
            }
        }
        systems
    }

    fn run_step(&self, planned: &PlannedStep<C>, context: &mut C) -> Result<()> {
        match &planned.step {
            CompiledStep::Passes(passes) => {
                let totals = Totals::default();
                let declared = self.stages[planned.stages[0]].node.passes();
                passes
                    .iter()
                    .zip(declared)
                    .try_for_each(|(pass, declared)| {
                        self.current(pass, context.world())?;
                        let world = context.world();
                        let current = self.systems(pass, world);
                        let loads = world.loads(&current, || loads(&current, world));
                        loads.iter().try_for_each(|load| {
                            let systems = &current[load.clone()];
                            let configs = pass
                                .needed(systems)
                                .map(|config| self.configs[&config](context))
                                .collect::<Result<_>>()?;
                            context.world().launch_stage(StageLaunch {
                                systems,
                                configs,
                                tiling: declared.tiling(context),
                                totals: &totals,
                            });
                            Ok(())
                        })
                    })
            }
            CompiledStep::Stage(stage) => match &self.stages[*stage].node {
                Node::Passes(_) => Err(anyhow!("stage {stage} was never instantiated")),
                Node::Pipeline { plan, .. } => plan.run_stage(context.world()),
                Node::Host { run, .. } => run(context),
            },
        }
    }

    pub fn explain_execution(&self, world: &World) -> String {
        let mut text = self.explain();
        for step in &self.steps {
            if let Some(reuse) = &step.reuse {
                let skips = reuse.skips.load(std::sync::atomic::Ordering::Relaxed);
                let _ = writeln!(
                    text,
                    "{} derived, skipped {skips} times, watching {}",
                    self.name(step),
                    reuse
                        .columns
                        .iter()
                        .map(ToString::to_string)
                        .chain(reuse.settings.iter().map(ToString::to_string))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
            }
            if let CompiledStep::Passes(passes) = &step.step {
                for pass in passes {
                    let systems = self.systems(pass, world);
                    if systems.len() > 1 {
                        let _ = writeln!(
                            text,
                            "    fused {} rules, budget {} columns, peak {} estimated live words",
                            systems.len(),
                            world.device.capabilities.live_columns(),
                            peak_words(systems.iter(), world)
                        );
                    }
                    let report = systems
                        .iter()
                        .all(|s| s.spec.tracing.rule().is_some())
                        .then(|| world.reuse_report(&systems))
                        .flatten();
                    if let Some(reason) = &report {
                        let _ = writeln!(text, "    {reason}");
                    }
                    for system in systems.iter() {
                        let spec = &system.spec;
                        let _ = writeln!(
                            text,
                            "{} {:?} -> {:?}, {} reads, {} writes, {} indexes",
                            spec.name,
                            spec.lanes,
                            spec.lanes.under(system.lane_mode),
                            spec.reads.len(),
                            spec.writes.len(),
                            spec.indexes.len()
                        );
                        let _ = writeln!(text, "    defined at {}", spec.location);
                        for function in &spec.functions {
                            let _ = writeln!(text, "    compiler {function}");
                        }
                        if report.is_none() && step.reuse.is_none() {
                            let _ = writeln!(text, "    {}", spec.execution_reason());
                        }
                        if let Some(source) = spec.tracing.source() {
                            let counts = source.lines.values();
                            let _ = writeln!(
                                text,
                                "    expanded IR, {} operations, {} global loads, {} global stores",
                                counts.clone().map(|line| line.operations).sum::<usize>(),
                                counts.clone().map(|line| line.global_loads).sum::<usize>(),
                                counts.map(|line| line.global_stores).sum::<usize>()
                            );
                        }
                        if let Some(filter) = &spec.filter
                            && let FilterPlan::Changed(plan) = FilterPlan::of(filter)
                        {
                            let _ = writeln!(text, "    {}", plan.description(world));
                        }
                        if !spec.aligned_rows.is_empty() {
                            let _ = writeln!(
                                text,
                                "    one writer per row for {}",
                                spec.aligned_rows.join(", ")
                            );
                        }
                        if !spec.whole_rows.is_empty() {
                            let _ = writeln!(
                                text,
                                "    row ownership for {}",
                                spec.whole_rows.join(", ")
                            );
                        }
                        if !spec.deferred_rows.is_empty() {
                            let _ = writeln!(
                                text,
                                "    first write claims {}",
                                spec.deferred_rows.join(", ")
                            );
                        }
                        for work in system.work {
                            let rows = work.source.count(|table| world.table(table).rows);
                            let per_owner = work.source.per_owner(|table| world.table(table).rows);
                            let _ = write!(
                                text,
                                "    {} has {rows} rows, {per_owner} per owner, serial through {}",
                                work.source.name(),
                                work.serial_through
                            );
                            if let Some(first) = work.workgroup_from {
                                let _ = write!(text, ", workgroup from {first}");
                            }
                            text.push('\n');
                        }
                    }
                }
            }
        }
        text
    }

    pub fn explain(&self) -> String {
        self.steps.iter().zip(self.groups()).enumerate().fold(
            String::new(),
            |mut text, (at, (step, names))| {
                let _ = writeln!(text, "{:>3}. {}", at + 1, names.join(" + "));
                step.stages.iter().for_each(|&stage| {
                    self.edges
                        .iter()
                        .filter(|edge| edge.to == stage)
                        .for_each(|edge| {
                            let from = self.stages[edge.from].name;
                            let to = self.stages[edge.to].name;
                            let reason = match edge.reason {
                                EdgeReason::Declared => "declared".to_string(),
                                EdgeReason::WriteBeforeRead(shared) => format!("reads {shared}"),
                                EdgeReason::Phase(phase) => format!("starts {phase}"),
                                EdgeReason::Barrier => "keeps its registered place".to_string(),
                                EdgeReason::Registered(shared) => {
                                    format!("registered later, shares {shared}")
                                }
                            };
                            let _ = writeln!(text, "       {to} after {from}: {reason}");
                        });
                });
                text
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn systems_that_outgrow_one_launch_run_in_the_same_order_over_several() {
        let bindings = [9, 9, 9, 30, 2, 2, 20, 1];
        let fits = |load: Range<usize>| bindings[load].iter().sum::<usize>() <= STAGE_BINDINGS;
        assert_eq!(packed(bindings.len(), fits), [0..2, 2..3, 3..4, 4..7, 7..8]);
        assert!(packed(0, |_| false).is_empty());
    }
}
