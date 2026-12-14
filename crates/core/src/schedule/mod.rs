mod admission;
mod compile;
mod graph;
mod scratch;

pub(crate) use admission::Admission;
pub use compile::{CompiledSchedule, CompiledStep};
pub use graph::{AccessScope, ConflictRule, Edge, EdgeReason, Shared, StageAccess};

use crate::{
    pipeline::{CompiledPipeline, Pipeline},
    stream::Record,
    system::{ConfigId, Extent, Form, Lanes, System, SystemInstance, SystemSpec},
    world::{StreamSet, World},
};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    system::{
        BoundArgument, Constant, Resource, ResourceId, ResourceTouch, SystemSet, Tiling, Transient,
    },
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::LaunchArg;
use std::{collections::BTreeMap, sync::Arc};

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

pub enum StageTiling {
    Extent,
    Stated(Tiling),
}

pub struct StageLaunch<'a> {
    pub systems: &'a [SystemInstance],
    pub configs: Vec<BoundArgument>,
    pub tiling: StageTiling,
}

pub trait Context {
    fn day(&self) -> u32;
    fn device(&self) -> &Device;
    fn launch(&self, launch: StageLaunch<'_>) -> Result<()>;
    fn run_pipeline(&self, pipeline: &CompiledPipeline) -> Result<()>;
}

impl Context for World {
    fn day(&self) -> u32 {
        self.moment.day
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn launch(&self, launch: StageLaunch<'_>) -> Result<()> {
        let configs = launch
            .configs
            .into_iter()
            .chain(self.own_configs(launch.systems))
            .collect();
        let streams = StreamSet::none(self);
        match launch.tiling {
            StageTiling::Extent => self.launch_bound(launch.systems, &streams, configs),
            StageTiling::Stated(tiling) => {
                self.launch_with(launch.systems, &streams, tiling, |_| configs)
            }
        }
        Ok(())
    }

    fn run_pipeline(&self, pipeline: &CompiledPipeline) -> Result<()> {
        pipeline.run(self).map(|_| ())
    }
}

pub type Gate<C> = fn(&C) -> Gating;
type Instantiate = Box<dyn Fn(&World) -> SystemInstance + Send + Sync>;
type HostRun<C> = Box<dyn Fn(&mut C) -> Result<()> + Send + Sync>;
type TilingSource<C> = Box<dyn Fn(&C) -> Tiling + Send + Sync>;
struct TransientSource<C> {
    resource: ResourceId,
    words: Box<dyn Fn(&C) -> usize + Send + Sync>,
    bind: Box<dyn Fn(&CubeTensor) -> BoundArgument + Send + Sync>,
}

type ConfigSource<C> = Box<dyn Fn(&mut C) -> Result<BoundArgument> + Send + Sync>;

pub enum Node<C> {
    System {
        spec: SystemSpec,
        instantiate: Instantiate,
        tiling: Option<TilingSource<C>>,
    },
    Pipeline {
        access: StageAccess,
        plan: CompiledPipeline,
    },
    Host {
        access: StageAccess,
        launches: Arc<SystemSet>,
        run: HostRun<C>,
    },
}

impl<C> Node<C> {
    fn access(&self) -> StageAccess {
        match self {
            Self::System { spec, .. } => StageAccess::of([spec]),
            Self::Pipeline { access, .. } | Self::Host { access, .. } => access.clone(),
        }
    }

    fn tiling(&self, context: &C) -> StageTiling {
        match self {
            Self::System {
                tiling: Some(tiling),
                ..
            } => StageTiling::Stated(tiling(context)),
            Self::System { tiling: None, .. } | Self::Pipeline { .. } | Self::Host { .. } => {
                StageTiling::Extent
            }
        }
    }

    fn fusable(&self) -> Option<(Extent, Option<&'static str>)> {
        match self {
            Self::System { spec, .. } => match (spec.form, spec.lanes) {
                (Form::Rows, Lanes::Single) => {
                    Some((spec.extent, spec.filter.as_ref().map(|filter| filter.name)))
                }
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
            tiling: None,
        }
    }
}

pub struct TiledSystem<C, S> {
    system: S,
    tiling: TilingSource<C>,
}

pub fn tiled<C, S: System>(
    system: S,
    tiling: impl Fn(&C) -> Tiling + Send + Sync + 'static,
) -> TiledSystem<C, S> {
    TiledSystem {
        system,
        tiling: Box::new(tiling),
    }
}

impl<C, S: System> IntoNode<C> for TiledSystem<C, S> {
    fn into_node(self) -> Node<C> {
        let system = self.system;
        Node::System {
            spec: system.spec(),
            instantiate: Box::new(move |world| world.instance(system.clone())),
            tiling: Some(self.tiling),
        }
    }
}

impl<C, R: Record> IntoNode<C> for Pipeline<R> {
    fn into_node(self) -> Node<C> {
        Node::Pipeline {
            access: self.access(),
            plan: self.finish(),
        }
    }
}

pub struct HostStage<C> {
    pub access: StageAccess,
    pub launches: Arc<SystemSet>,
    pub run: HostRun<C>,
}

impl<C> HostStage<C> {
    pub fn new(
        access: StageAccess,
        run: impl Fn(&mut C) -> Result<()> + Send + Sync + 'static,
    ) -> Self {
        Self {
            access,
            launches: Arc::default(),
            run: Box::new(run),
        }
    }

    pub fn launching(
        systems: SystemSet,
        run: impl Fn(&mut C) -> Result<()> + Send + Sync + 'static,
    ) -> Self {
        Self {
            access: StageAccess::of(systems.specs()),
            launches: Arc::new(systems),
            run: Box::new(run),
        }
    }

    pub fn touching(mut self, resources: impl IntoIterator<Item = ResourceTouch>) -> Self {
        self.access = self.access.touching(resources);
        self
    }
}

impl<C> IntoNode<C> for HostStage<C> {
    fn into_node(self) -> Node<C> {
        Node::Host {
            access: self.access,
            launches: self.launches,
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
    configs: BTreeMap<ConfigId, ConfigSource<C>>,
    transients: BTreeMap<ConfigId, TransientSource<C>>,
}

impl<C> Default for Schedule<C> {
    fn default() -> Self {
        Self {
            stages: Vec::new(),
            phases: Vec::new(),
            conflicts: ConflictRule::default(),
            configs: BTreeMap::new(),
            transients: BTreeMap::new(),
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

    fn source<P: LaunchArg>(
        &mut self,
        source: impl Fn(&mut C) -> Result<P::RuntimeArg> + Send + Sync + 'static,
    ) -> &mut Self
    where
        P::RuntimeArg: 'static,
    {
        self.configs.insert(
            ConfigId::of::<P>(),
            Box::new(move |context| source(context).map(ConfigId::argument::<P>)),
        );
        self
    }

    pub fn config<P: Constant>(
        &mut self,
        source: impl Fn(&mut C) -> Result<P::RuntimeArg> + Send + Sync + 'static,
    ) -> &mut Self
    where
        P::RuntimeArg: 'static,
    {
        self.source::<P>(source)
    }

    pub fn resource<P: Resource>(
        &mut self,
        source: impl Fn(&mut C) -> Result<P::RuntimeArg> + Send + Sync + 'static,
    ) -> &mut Self
    where
        P::RuntimeArg: 'static,
    {
        self.source::<P>(source)
    }

    pub fn transient<P: Transient>(
        &mut self,
        words: impl Fn(&C) -> usize + Send + Sync + 'static,
    ) -> &mut Self
    where
        P::RuntimeArg: 'static,
    {
        self.transients.insert(
            ConfigId::of::<P>(),
            TransientSource {
                resource: ResourceId { name: P::NAME },
                words: Box::new(words),
                bind: Box::new(|buffer| ConfigId::argument::<P>(P::bind(buffer))),
            },
        );
        self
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
