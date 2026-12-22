use super::{
    Cadence, ConfigSource, Driver, Gate, Gating, Node, Schedule, StageDeclaration, StageLaunch,
    graph::{Edge, EdgeReason, Graph, StageAccess},
};
use crate::{
    system::{ConfigId, Extent, Reach, SystemInstance},
    tally::Totals,
    world::{Offer, World},
};
use anyhow::{Result, anyhow};
use bad_econ_compute::system::{AccessScope, Overlap, Settling, Standings, TallyUse};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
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

struct CompiledPass {
    systems: Vec<SystemInstance>,
    origins: Vec<Origin>,
    configs: Vec<ConfigId>,
}

impl CompiledPass {
    fn of(placed: Vec<Placed>, configs: Vec<ConfigId>) -> Self {
        Self {
            origins: placed.iter().map(|placed| placed.origin).collect(),
            systems: placed.into_iter().map(|placed| placed.instance).collect(),
            configs,
        }
    }
}

enum CompiledStep {
    Passes(Vec<CompiledPass>),
    Stage(usize),
}

struct PlannedStep<C> {
    stages: Vec<usize>,
    step: CompiledStep,
    cadence: Cadence,
    phase: Option<&'static str>,
    gate: Option<Gate<C>>,
}

pub struct CompiledSchedule<C = World> {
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

fn resources<C>(stages: &[usize], graph: &Graph<'_, C>) -> usize {
    stages
        .iter()
        .flat_map(|&stage| &graph.access(stage).resources)
        .map(|touch| (touch.id, touch.bindings))
        .collect::<BTreeMap<_, _>>()
        .into_values()
        .sum()
}

fn tables<C>(stages: &[usize], graph: &Graph<'_, C>, world: &World) -> usize {
    stages
        .iter()
        .flat_map(|&stage| {
            let access = graph.access(stage);
            let touched = access.reads.iter().chain(&access.writes);
            touched
                .flat_map(|touch| world.bound_for(touch.column))
                .chain(access.tables.iter().copied())
        })
        .collect::<BTreeSet<_>>()
        .len()
}

fn indexes<C>(stages: &[usize], graph: &Graph<'_, C>) -> usize {
    let indexes = stages
        .iter()
        .flat_map(|&stage| &graph.access(stage).indexes)
        .collect::<BTreeSet<_>>();
    INDEX_BINDINGS * indexes.len()
}

fn depends(edges: &[Edge], from: &[usize], to: usize) -> bool {
    edges
        .iter()
        .any(|edge| edge.to == to && from.contains(&edge.from))
}

fn joins<C>(
    group: &[usize],
    stage: usize,
    declarations: &[StageDeclaration<C>],
    graph: &Graph<'_, C>,
    world: &World,
) -> bool {
    let first = &declarations[group[0]];
    let next = &declarations[stage];
    let same_extent = match (first.node.fusable(), next.node.fusable()) {
        (Some(left), Some(right)) => left == right,
        _ => false,
    };
    let same_gate = first.cadence == next.cadence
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
    let bindings = group.iter().copied().chain([stage]).collect::<Vec<_>>();
    let bound =
        tables(&bindings, graph, world) + indexes(&bindings, graph) + resources(&bindings, graph);
    same_extent && same_gate && independent && bound <= STAGE_BINDINGS
}

fn fuse<C>(
    order: &[usize],
    declarations: &[StageDeclaration<C>],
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
                .find(|&at| joins(&groups[at], stage, declarations, graph, world));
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
    (pass.instantiate)(world, &|config| offered(configs, config))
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

    fn admitted(&self, systems: &[SystemInstance]) -> Result<()> {
        systems
            .iter()
            .find_map(|instance| {
                let spec = &instance.spec;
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
                            (Settling::Sum(_), _) => None,
                        });
                unread.or(misclaimed)
            })
            .map_or(Ok(()), Err)
    }

    fn supplied(&self, systems: &[SystemInstance], world: &World) -> Result<Vec<ConfigId>> {
        self.admitted(systems)?;
        systems
            .iter()
            .flat_map(|instance| {
                let spec = &instance.spec;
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
                    let systems = placed
                        .iter()
                        .map(|placed| placed.instance.clone())
                        .collect::<Vec<_>>();
                    Ok(CompiledPass::of(placed, self.supplied(&systems, world)?))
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
        let steps: Vec<PlannedStep<C>> = fuse(&order, &self.stages, &graph, world)
            .into_iter()
            .map(|stages| {
                let first = &self.stages[stages[0]];
                Ok(PlannedStep {
                    step: self.step(&stages, &instances, world)?,
                    cadence: first.cadence,
                    phase: first.phase,
                    gate: first.gate,
                    stages,
                })
            })
            .collect::<Result<_>>()?;
        let edges = graph.edges;
        Ok(CompiledSchedule {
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

    pub fn run(&self, context: &mut C) -> Result<()> {
        self.steps
            .iter()
            .try_for_each(|planned| self.run_planned(planned, context))
    }

    pub fn run_phase(&self, phase: &'static str, context: &mut C) -> Result<()> {
        self.steps
            .iter()
            .filter(|planned| planned.phase == Some(phase))
            .try_for_each(|planned| self.run_planned(planned, context))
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
            (Gating::Run, Gating::Run) => self.run_step(planned, context),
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
                        let configs = pass
                            .configs
                            .iter()
                            .map(|config| self.configs[config](context))
                            .collect::<Result<_>>()?;
                        context.world().launch_stage(StageLaunch {
                            systems: &pass.systems,
                            configs,
                            tiling: declared.tiling(context),
                            totals: &totals,
                        });
                        Ok(())
                    })
            }
            CompiledStep::Stage(stage) => match &self.stages[*stage].node {
                Node::Passes(_) => Err(anyhow!("stage {stage} was never instantiated")),
                Node::Pipeline { plan, .. } => plan.run(context.world()).map(drop),
                Node::Host { run, .. } => run(context),
            },
        }
    }

    pub fn explain(&self) -> String {
        self.steps
            .iter()
            .enumerate()
            .fold(String::new(), |mut text, (at, step)| {
                let names = step
                    .stages
                    .iter()
                    .map(|&stage| self.stages[stage].name)
                    .collect::<Vec<_>>()
                    .join(" + ");
                let _ = writeln!(text, "{:>3}. {names}", at + 1);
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
            })
    }
}
