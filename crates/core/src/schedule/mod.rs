#[doc(hidden)]
pub trait Dataflow {
    type Inputs;
    type Outputs: Default;

    fn connect(&self, _: Self::Inputs) -> Self::Outputs {
        Self::Outputs::default()
    }
}

#[macro_export]
macro_rules! checked_series {
    ($first:ident () => ($($initial:ident : $first_ty:ty),*),
     $($stage:ident ($($read:ident),*) => ($($out:ident : $ty:ty),*)),+ $(,)?) => {{
        use $crate::schedule::Dataflow as _;
        #[allow(dead_code)]
        struct Channels {
            $($initial: (),)*
            $($($out: (),)*)+
        }
        #[allow(dead_code)]
        trait Written {}
        $(impl Written for $first_ty {})*
        $($(impl Written for $ty {})*)+
        let ($($initial,)*) : ($(::std::marker::PhantomData<$first_ty>,)*) =
            $first.connect(());
        $(
            let ($($out,)*) : ($(::std::marker::PhantomData<$ty>,)*) =
                $stage.connect(($($read,)*));
        )+
        $crate::schedule::Series::of($first)$(.then($stage))+
    }};
}

mod compile;
mod graph;

pub use bad_econ_compute::system::AccessScope;
pub use compile::CompiledSchedule;
pub(crate) use compile::Pace;
pub use graph::{ConflictRule, Edge, EdgeReason, Shared, StageAccess};

use crate::{
    parameters::Parameters,
    pipeline::{CompiledPipeline, Pipeline},
    settlement::{Credit, Debit, Route},
    stream::Record,
    system::{ConfigId, StreamBindings, System, SystemInstance, SystemSpec},
    tally::Totals,
    world::{Offer, World},
};
use anyhow::Result;
use bad_econ_compute::kernel::prelude::LaunchArg;
use bad_econ_compute::system::{BoundArgument, Constant, FaultId, Resource, ResourceTouch, Tiling};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cadence {
    Daily,
    EveryDays(u32),
    At(u32),
    Starting { day: u32, interval: u32 },
}

impl Cadence {
    pub fn runs_on(self, day: u32) -> Gating {
        match self {
            Self::At(at) if at != day => Gating::Skip,
            Self::Starting {
                day: start,
                interval,
            } if day < start || !(day - start).is_multiple_of(interval) => Gating::Skip,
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
    pub totals: &'a Totals,
}

pub trait Driver {
    fn world(&self) -> &World;
}

impl Driver for World {
    fn world(&self) -> &World {
        self
    }
}

pub type Gate<C> = fn(&C) -> Gating;
type Instantiate = Box<
    dyn Fn(&World, &dyn Fn(ConfigId) -> Offer, Option<crate::system::LaneMode>) -> SystemInstance
        + Send
        + Sync,
>;
type HostRun<C> = Box<dyn Fn(&mut C) -> Result<()> + Send + Sync>;
type TilingSource<C> = Box<dyn Fn(&C) -> Tiling + Send + Sync>;
type ConfigSource<C> = Box<dyn Fn(&mut C) -> Result<BoundArgument> + Send + Sync>;

pub struct Pass<C> {
    spec: SystemSpec,
    instantiate: Instantiate,
    tiling: Option<TilingSource<C>>,
}

impl<C> Pass<C> {
    fn of<S: System>(system: S, tiling: Option<TilingSource<C>>) -> Self {
        Self {
            spec: system.spec(),
            instantiate: Box::new(move |world, offered, mode| match mode {
                None => world.instance_offered(system.clone(), StreamBindings::default(), offered),
                Some(mode) => SystemInstance::new(
                    system.clone(),
                    world.standings(&system, offered),
                    &world.extents,
                    mode,
                    StreamBindings::default(),
                ),
            }),
            tiling,
        }
    }

    fn tiling(&self, context: &C) -> StageTiling {
        self.tiling.as_ref().map_or(StageTiling::Extent, |tiling| {
            StageTiling::Stated(tiling(context))
        })
    }
}

pub enum Node<C> {
    Passes(Vec<Pass<C>>),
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
            Self::Passes(passes) => StageAccess::of(passes.iter().map(|pass| &pass.spec)),
            Self::Pipeline { access, .. } | Self::Host { access, .. } => access.clone(),
        }
    }

    fn passes(&self) -> &[Pass<C>] {
        match self {
            Self::Passes(passes) => passes,
            Self::Pipeline { .. } | Self::Host { .. } => &[],
        }
    }
}

pub trait IntoNode<C> {
    fn into_node(self) -> Node<C>;
}

pub trait IntoPass<C> {
    fn into_pass(self) -> Pass<C>;
}

impl<C, S: System> IntoPass<C> for S {
    fn into_pass(self) -> Pass<C> {
        Pass::of(self, None)
    }
}

impl<C, S: System> IntoNode<C> for S {
    fn into_node(self) -> Node<C> {
        Node::Passes(vec![self.into_pass()])
    }
}

pub struct Series<C> {
    passes: Vec<Pass<C>>,
}

impl<C> Series<C> {
    pub fn settlement<R: Route>(
        debit: Debit<R, impl System>,
        credit: Credit<R, impl System>,
    ) -> Self {
        Self::of(debit.system).then(credit.system)
    }

    pub fn of(first: impl IntoPass<C>) -> Self {
        Self {
            passes: vec![first.into_pass()],
        }
    }

    pub fn then(mut self, next: impl IntoPass<C>) -> Self {
        self.passes.push(next.into_pass());
        self
    }
}

impl<C> IntoNode<C> for Series<C> {
    fn into_node(self) -> Node<C> {
        Node::Passes(self.passes)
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

impl<C, S: System> IntoPass<C> for TiledSystem<C, S> {
    fn into_pass(self) -> Pass<C> {
        Pass::of(self.system, Some(self.tiling))
    }
}

impl<C, S: System> IntoNode<C> for TiledSystem<C, S> {
    fn into_node(self) -> Node<C> {
        Node::Passes(vec![self.into_pass()])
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

    pub fn open(run: impl Fn(&mut C) -> Result<()> + Send + Sync + 'static) -> Self {
        Self::new(StageAccess::everything(), run)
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
            run: self.run,
        }
    }
}

pub struct StageDeclaration<C> {
    derived: Option<Vec<crate::table::ColumnId>>,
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
}

impl<C> Default for Schedule<C> {
    fn default() -> Self {
        Self {
            stages: Vec::new(),
            phases: Vec::new(),
            conflicts: ConflictRule::default(),
            configs: BTreeMap::new(),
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
            derived: None,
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

    pub fn tune<P: Parameters>(
        &mut self,
        source: impl Fn(&mut C) -> Result<P> + Send + Sync + 'static,
    ) -> &mut Self {
        self.source::<P>(move |context| source(context).map(Parameters::launch))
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

    pub(crate) fn faults(&self) -> Vec<FaultId> {
        self.stages
            .iter()
            .flat_map(|stage| stage.node.access().faults)
            .collect()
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

    pub(crate) fn derived(mut self, columns: Vec<crate::table::ColumnId>) {
        self.declaration().derived = Some(columns);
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
