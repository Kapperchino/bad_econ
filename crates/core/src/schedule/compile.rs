use super::{
    Cadence, ConfigSource, Context, Gate, Gating, Node, Schedule, StageDeclaration, StageLaunch,
    graph::{Edge, EdgeReason, Graph, StageAccess},
};
use crate::{
    system::{ConfigId, Extent, Reach, SystemInstance},
    table::ColumnId,
    world::World,
};
use anyhow::{Result, anyhow};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
};

const STAGE_BINDINGS: usize = 24;

pub enum CompiledStep {
    Launch {
        systems: Vec<SystemInstance>,
        configs: Vec<ConfigId>,
    },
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
    pub written: BTreeSet<ColumnId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Compatibility {
    Fusable,
    Separate,
}

fn crosses(writer: &StageAccess, other: &StageAccess) -> Compatibility {
    let crossing = writer.writes.iter().any(|write| {
        other.reads(write.column).any(|touch| {
            matches!(
                (write.reach, touch.reach),
                (Reach::Any, _) | (_, Reach::Any)
            )
        })
    });
    match crossing {
        true => Compatibility::Separate,
        false => Compatibility::Fusable,
    }
}

fn compatible(left: &StageAccess, right: &StageAccess) -> Compatibility {
    match (crosses(left, right), crosses(right, left)) {
        (Compatibility::Fusable, Compatibility::Fusable) => Compatibility::Fusable,
        _ => Compatibility::Separate,
    }
}

fn tables<C>(stages: &[usize], graph: &Graph<'_, C>) -> usize {
    stages
        .iter()
        .flat_map(|&stage| {
            let access = graph.access(stage);
            access
                .reads
                .iter()
                .chain(&access.writes)
                .map(|touch| touch.column.table)
        })
        .collect::<BTreeSet<_>>()
        .len()
}

fn depends(edges: &[Edge], from: &[usize], to: usize) -> Compatibility {
    let blocked = edges
        .iter()
        .any(|edge| edge.to == to && from.contains(&edge.from));
    match blocked {
        true => Compatibility::Separate,
        false => Compatibility::Fusable,
    }
}

fn joins<C>(
    group: &[usize],
    stage: usize,
    declarations: &[StageDeclaration<C>],
    graph: &Graph<'_, C>,
) -> Compatibility {
    let first = &declarations[group[0]];
    let next = &declarations[stage];
    let same_extent = match (first.node.fusable(), next.node.fusable()) {
        (Some(left), Some(right)) => left == right,
        _ => false,
    };
    let same_gate = first.cadence == next.cadence
        && first.phase == next.phase
        && first.gate.map(|gate| gate as usize) == next.gate.map(|gate| gate as usize);
    let independent = group.iter().all(|&member| {
        compatible(graph.access(member), graph.access(stage)) == Compatibility::Fusable
    });
    let bindings = group.iter().copied().chain([stage]).collect::<Vec<_>>();
    match same_extent && same_gate && independent && tables(&bindings, graph) <= STAGE_BINDINGS {
        true => Compatibility::Fusable,
        false => Compatibility::Separate,
    }
}

fn fuse<C>(
    order: &[usize],
    declarations: &[StageDeclaration<C>],
    graph: &Graph<'_, C>,
) -> Vec<Vec<usize>> {
    order
        .iter()
        .fold(Vec::<Vec<usize>>::new(), |mut groups, &stage| {
            let movable = groups
                .iter()
                .rev()
                .take_while(|group| depends(&graph.edges, group, stage) == Compatibility::Fusable)
                .count();
            let earliest = groups.len().saturating_sub(movable + 1);
            let target = (earliest..groups.len()).rev().find(|&at| {
                joins(&groups[at], stage, declarations, graph) == Compatibility::Fusable
            });
            match target {
                Some(at) => groups[at].push(stage),
                None => groups.push(vec![stage]),
            }
            groups
        })
}

fn check_initialized<C>(order: &[usize], graph: &Graph<'_, C>, world: &World) -> Result<()> {
    let positions = order
        .iter()
        .enumerate()
        .map(|(position, &stage)| (stage, position))
        .collect::<BTreeMap<_, _>>();
    let first_writes = positions
        .iter()
        .flat_map(|(&stage, &position)| {
            graph
                .access(stage)
                .written()
                .into_iter()
                .map(move |column| (column, position))
        })
        .fold(BTreeMap::new(), |mut first, (column, position)| {
            first
                .entry(column)
                .and_modify(|known: &mut usize| *known = position.min(*known))
                .or_insert(position);
            first
        });
    positions
        .iter()
        .flat_map(|(&stage, &position)| {
            graph
                .access(stage)
                .read()
                .into_iter()
                .map(move |column| (column, position))
        })
        .find(|(column, position)| {
            !world.opened.contains(column)
                && first_writes
                    .get(column)
                    .is_none_or(|first| first > position)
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

impl<C> Schedule<C> {
    fn instantiated(&self, stage: usize, world: &World) -> Result<Option<SystemInstance>> {
        match &self.stages[stage].node {
            Node::System {
                spec, tiling: None, ..
            } if spec.extent == Extent::Dispatched => Err(anyhow!(
                "stage {} launches {}, which runs over no table; register it with tiled()",
                self.stages[stage].name,
                spec.name
            )),
            Node::System { instantiate, .. } => Ok(Some(instantiate(world))),
            Node::Pipeline { .. } | Node::Host { .. } => Ok(None),
        }
    }

    fn supplied(&self, systems: &[SystemInstance], world: &World) -> Result<Vec<ConfigId>> {
        systems
            .iter()
            .flat_map(|instance| {
                instance
                    .spec
                    .configs
                    .iter()
                    .map(|&config| (instance.spec.name, config))
            })
            .filter_map(|(system, config)| {
                match (self.configs.contains_key(&config), world.supplies(config)) {
                    (true, _) => Some(Ok(config)),
                    (false, true) => None,
                    (false, false) => Some(Err(anyhow!(
                        "{system} needs the config {config}, but nothing supplies it"
                    ))),
                }
            })
            .collect::<Result<BTreeSet<_>>>()
            .map(|configs| configs.into_iter().collect())
    }

    fn step(&self, stages: &[usize], world: &World) -> Result<CompiledStep> {
        let systems = stages
            .iter()
            .filter_map(|&stage| self.instantiated(stage, world).transpose())
            .collect::<Result<Vec<_>>>()?;
        Ok(match systems.is_empty() {
            true => CompiledStep::Stage(stages[0]),
            false => CompiledStep::Launch {
                configs: self.supplied(&systems, world)?,
                systems,
            },
        })
    }

    pub fn compile(self, world: &World) -> Result<CompiledSchedule<C>> {
        let graph = Graph::new(&self.stages, &self.phases, self.conflicts)?;
        let order = graph.order()?;
        check_initialized(&order, &graph, world)?;
        let written = (0..self.stages.len())
            .flat_map(|stage| graph.access(stage).written())
            .collect();
        let steps = fuse(&order, &self.stages, &graph)
            .into_iter()
            .map(|stages| {
                let first = &self.stages[stages[0]];
                Ok(PlannedStep {
                    step: self.step(&stages, world)?,
                    cadence: first.cadence,
                    phase: first.phase,
                    gate: first.gate,
                    stages,
                })
            })
            .collect::<Result<_>>()?;
        let edges = graph.edges.clone();
        Ok(CompiledSchedule {
            stages: self.stages,
            steps,
            edges,
            configs: self.configs,
            written,
        })
    }
}

impl<C: Context> CompiledSchedule<C> {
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
        match (planned.cadence.runs_on(context.day()), gated) {
            (Gating::Run, Gating::Run) => self.run_step(planned, context),
            _ => Ok(()),
        }
    }

    fn run_step(&self, planned: &PlannedStep<C>, context: &mut C) -> Result<()> {
        match &planned.step {
            CompiledStep::Launch { systems, configs } => {
                let configs = configs
                    .iter()
                    .map(|config| self.configs[config](context))
                    .collect::<Result<_>>()?;
                let tiling = self.stages[planned.stages[0]].node.tiling(context);
                context.launch(StageLaunch {
                    systems,
                    configs,
                    tiling,
                })
            }
            CompiledStep::Stage(stage) => match &self.stages[*stage].node {
                Node::System { spec, .. } => Err(anyhow!("{} was never instantiated", spec.name)),
                Node::Pipeline { plan, .. } => context.run_pipeline(plan),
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
                                EdgeReason::WriteBeforeRead(column) => {
                                    format!("reads {}::{}", column.table, column.name)
                                }
                                EdgeReason::Phase(phase) => format!("starts {phase}"),
                                EdgeReason::Barrier => "keeps its registered place".to_string(),
                                EdgeReason::Registered(column) => {
                                    format!(
                                        "registered later, shares {}::{}",
                                        column.table, column.name
                                    )
                                }
                            };
                            let _ = writeln!(text, "       {to} after {from}: {reason}");
                        });
                });
                text
            })
    }
}
