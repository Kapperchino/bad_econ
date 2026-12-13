mod compile;
mod graph;

pub use compile::{CompiledSchedule, CompiledStep};
pub use graph::{AccessScope, ConflictRule, Edge, EdgeReason, StageAccess};

use crate::{
    pipeline::{CompiledPipeline, Pipeline},
    stream::Record,
    system::{Extent, Form, Lanes, Reach, System, SystemInstance, SystemSpec, Touch},
    world::World,
};
use anyhow::Result;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cadence {
    Daily,
    EveryDays(u32),
}

impl Cadence {
    pub fn runs_on(self, day: u32) -> Gating {
        match self {
            Self::EveryDays(days) if !day.is_multiple_of(days) => Gating::Skip,
            _ => Gating::Run,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gating {
    Run,
    Skip,
}

pub trait Context {
    fn day(&self) -> u32;
    fn launch(&self, systems: &[SystemInstance]) -> Result<()>;
    fn run_pipeline(&self, pipeline: &CompiledPipeline) -> Result<()>;
}

impl Context for World {
    fn day(&self) -> u32 {
        self.moment.day
    }

    fn launch(&self, systems: &[SystemInstance]) -> Result<()> {
        World::launch(self, systems);
        Ok(())
    }

    fn run_pipeline(&self, pipeline: &CompiledPipeline) -> Result<()> {
        pipeline.run(self);
        Ok(())
    }
}

pub type Gate<C> = fn(&C) -> Gating;
type Instantiate = Box<dyn Fn(&World) -> SystemInstance + Send + Sync>;
type HostRun<C> = Box<dyn Fn(&mut C) -> Result<()> + Send + Sync>;

pub enum Node<C> {
    System {
        spec: SystemSpec,
        instantiate: Instantiate,
    },
    Pipeline {
        access: StageAccess,
        plan: CompiledPipeline,
    },
    Host {
        access: StageAccess,
        run: HostRun<C>,
    },
}

impl<C> Node<C> {
    fn access(&self) -> StageAccess {
        match self {
            Self::System { spec, .. } => StageAccess {
                reads: spec.observed(),
                writes: spec.writes.clone(),
                scope: AccessScope::Listed,
            },
            Self::Pipeline { access, .. } | Self::Host { access, .. } => access.clone(),
        }
    }

    fn fusable(&self) -> Option<Extent> {
        match self {
            Self::System { spec, .. } => match (spec.form, spec.lanes) {
                (Form::Rows, Lanes::Single) => Some(spec.extent),
                _ => None,
            },
            Self::Pipeline { .. } | Self::Host { .. } => None,
        }
    }
}

pub trait IntoNode<C> {
    fn into_node(self) -> Node<C>;
}

impl<C, S: System> IntoNode<C> for S {
    fn into_node(self) -> Node<C> {
        Node::System {
            spec: self.spec(),
            instantiate: Box::new(move |world| world.instance(self.clone())),
        }
    }
}

impl<C, R: Record> IntoNode<C> for Pipeline<R> {
    fn into_node(self) -> Node<C> {
        let touches = self.touches();
        let any = |column| Touch {
            column,
            reach: Reach::Any,
        };
        Node::Pipeline {
            access: StageAccess {
                reads: touches.reads.into_iter().map(any).collect(),
                writes: touches.writes.into_iter().map(any).collect(),
                scope: AccessScope::Listed,
            },
            plan: self.finish(),
        }
    }
}

pub struct HostStage<C> {
    pub access: StageAccess,
    pub run: HostRun<C>,
}

impl<C> HostStage<C> {
    pub fn new(
        access: StageAccess,
        run: impl Fn(&mut C) -> Result<()> + Send + Sync + 'static,
    ) -> Self {
        Self {
            access,
            run: Box::new(run),
        }
    }
}

impl<C> IntoNode<C> for HostStage<C> {
    fn into_node(self) -> Node<C> {
        Node::Host {
            access: self.access,
            run: self.run,
        }
    }
}

pub struct StageDeclaration<C> {
    pub name: &'static str,
    pub phase: Option<&'static str>,
    pub node: Node<C>,
    pub after: Vec<&'static str>,
    pub before: Vec<&'static str>,
    pub cadence: Cadence,
    pub gate: Option<Gate<C>>,
}

pub struct Schedule<C = World> {
    pub(crate) stages: Vec<StageDeclaration<C>>,
    pub(crate) phases: Vec<&'static str>,
    pub(crate) conflicts: ConflictRule,
}

impl<C> Default for Schedule<C> {
    fn default() -> Self {
        Self {
            stages: Vec::new(),
            phases: Vec::new(),
            conflicts: ConflictRule::default(),
        }
    }
}

impl<C> Schedule<C> {
    pub fn phases(&mut self, phases: impl IntoIterator<Item = &'static str>) -> &mut Self {
        self.phases.extend(phases);
        self
    }

    pub fn stage(&mut self, name: &'static str, node: impl IntoNode<C>) -> StageHandle<'_, C> {
        self.stages.push(StageDeclaration {
            name,
            phase: None,
            node: node.into_node(),
            after: Vec::new(),
            before: Vec::new(),
            cadence: Cadence::Daily,
            gate: None,
        });
        let at = self.stages.len() - 1;
        StageHandle { schedule: self, at }
    }

    pub fn resolve_conflicts(&mut self, rule: ConflictRule) -> &mut Self {
        self.conflicts = rule;
        self
    }
}

pub struct StageHandle<'a, C = World> {
    schedule: &'a mut Schedule<C>,
    at: usize,
}

impl<'a, C> StageHandle<'a, C> {
    fn declaration(&mut self) -> &mut StageDeclaration<C> {
        &mut self.schedule.stages[self.at]
    }

    pub fn after(mut self, stage: &'static str) -> Self {
        self.declaration().after.push(stage);
        self
    }

    pub fn before(mut self, stage: &'static str) -> Self {
        self.declaration().before.push(stage);
        self
    }

    pub fn during(mut self, phase: &'static str) -> Self {
        self.declaration().phase = Some(phase);
        self
    }

    pub fn every(mut self, cadence: Cadence) -> Self {
        self.declaration().cadence = cadence;
        self
    }

    pub fn when(mut self, gate: Gate<C>) -> Self {
        self.declaration().gate = Some(gate);
        self
    }

    pub fn stage(self, name: &'static str, node: impl IntoNode<C>) -> StageHandle<'a, C> {
        self.schedule.stage(name, node)
    }
}
