use crate::{
    buffers::DeviceEconomy,
    configuration::{Configuration, EconomyConfig},
    state::ActorTable,
    tables::{self, Actor, Firm},
};
use bad_econ_compute::Device;
use bad_econ_compute::memo::Memo;
use bad_econ_compute::storage::{
    flags::{FAULT_WORD, FaultFlags, KernelFaults},
    layout::TICK_WORDS,
    tiles::Words,
};
use bad_econ_compute::system::{
    AsBufferArg, Binder, BoundArgument, Cast, ProgramHost, ResourceTouch, Sharing, Tiling,
};
use bad_econ_core::{
    fault::{ArithmeticOverflow, ArithmeticUnderflow, Fault, FaultId, FaultKinds, Faults},
    policy::PolicyPlan,
    schedule::{StageLaunch, StageTiling},
    system::{ConfigId, Moment, System, SystemParam, Unit},
    table::{Extents, Storage, TableName},
    world::{Derived, HostedShape, Hosting, StreamSet, TableShape, TableStore, World as CoreWorld},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::sync::{Arc, OnceLock};

macro_rules! faults {
    ($($fault:ident),+ $(,)?) => {
        $(
            pub struct $fault;

            impl Fault for $fault {}
        )+

        fn fault_kinds() -> FaultKinds {
            FaultKinds::mapped(
                FAULT_WORD,
                [
                    FaultId::of::<ArithmeticOverflow>(),
                    $(FaultId::of::<$fault>()),+
                ],
            )
            .recording(
                FaultId::of::<ArithmeticUnderflow>(),
                FaultId::of::<ArithmeticOverflow>(),
            )
        }
    };
}

faults!(
    InvalidCoordinate,
    TransitUnderflow,
    TransitMismatch,
    UnsettledCommitments,
    DemandOverflow,
    PayrollMismatch,
    ResearchMismatch,
    PropertyCapacity,
    ClaimCapacity,
    StapleObservationCapacity,
);

#[cube]
pub fn raise(faults: &mut Faults, raised: KernelFaults) {
    let overflow = comptime!(FaultFlags::ARITHMETIC_OVERFLOW.bits());
    let invalid = comptime!(FaultFlags::INVALID_COORDINATE.bits());
    faults.raise(
        comptime!(FaultId::of::<ArithmeticOverflow>()),
        raised.bits() & overflow != 0,
    );
    faults.raise(
        comptime!(FaultId::of::<InvalidCoordinate>()),
        raised.bits() & invalid != 0,
    );
}

#[derive(CubeType)]
pub struct Books {
    pub words: Words,
    pub actors: ActorTable,
    pub config: EconomyConfig,
}

#[cube]
impl Books {
    pub fn firm(&self, row: u32) -> u32 {
        self.config.shape().first_firm + row
    }
}

impl SystemParam for Books {
    const TABLES: &'static [&'static str] = &[Actor::NAME];

    fn resources() -> Vec<ResourceTouch> {
        vec![
            ResourceTouch::hosted(PROFILE, Sharing::Read),
            economy_config(Sharing::Read),
        ]
    }

    fn fetch(unit: &Unit<'_>) -> BooksExpand {
        let arguments = unit.arguments;
        BooksExpand {
            words: arguments.read::<Words>(Actor::NAME).clone_unchecked(),
            actors: arguments.read::<ActorTable>(PROFILE).clone_unchecked(),
            config: arguments.read::<EconomyConfig>(CONFIG).clone_unchecked(),
        }
    }
}

#[derive(CubeType)]
pub struct Control {
    pub words: Box<[u32]>,
}

impl SystemParam for Control {
    fn resources() -> Vec<ResourceTouch> {
        vec![control(Sharing::Commute)]
    }

    fn fetch(unit: &Unit<'_>) -> ControlExpand {
        ControlExpand {
            words: unit.arguments.read::<Box<[u32]>>(CONTROL).clone_unchecked(),
        }
    }
}

const PROFILE: &str = "profile";
const CONFIG: &str = "config";
const CONTROL: &str = "control";

pub fn economy_config(sharing: Sharing) -> ResourceTouch {
    ResourceTouch {
        bindings: EconomyConfig::BUFFERS,
        ..ResourceTouch::hosted("economy_config", sharing)
    }
}

pub fn control(sharing: Sharing) -> ResourceTouch {
    ResourceTouch::hosted(CONTROL, sharing)
}

struct HostedLedger {
    actor: TableShape,
    firm: TableShape,
    shape: HostedShape,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ActorExtents {
    ring: u32,
    fields: u32,
}

impl HostedLedger {
    fn new(extents: ActorExtents) -> Self {
        let extents = tables::extents(extents.ring as usize, extents.fields as usize);
        let actor = TableShape::of::<Actor>(&extents);
        let firm = TableShape::of::<Firm>(&extents);
        Self {
            shape: HostedShape::new(
                extents,
                PolicyPlan::of([actor.schema.as_ref(), firm.schema.as_ref()]),
                fault_kinds(),
                [&actor.layout, &firm.layout],
            ),
            actor,
            firm,
        }
    }

    fn shared(extents: ActorExtents) -> Arc<Self> {
        static LEDGERS: Memo<ActorExtents, HostedLedger> = Memo::new();
        LEDGERS.get(extents, || Self::new(extents))
    }
}

pub struct EconomyHost<'a> {
    economy: DeviceEconomy<'a>,
    control: &'a CubeTensor,
    core: CoreWorld,
}

fn control_shape() -> &'static HostedShape {
    static SHAPE: OnceLock<HostedShape> = OnceLock::new();
    SHAPE.get_or_init(|| {
        HostedShape::new(Extents::default(), PolicyPlan::default(), fault_kinds(), [])
    })
}

pub struct ControlHost<'a> {
    control: &'a CubeTensor,
    core: CoreWorld,
}

impl<'a> ControlHost<'a> {
    pub fn new(device: &Device, control: &'a CubeTensor) -> Self {
        Self {
            control,
            core: CoreWorld::hosted(Hosting {
                device: device.clone(),
                moment: Moment::default(),
                shape: control_shape(),
                tables: Vec::new(),
                faults: control.clone(),
            }),
        }
    }

    pub fn dispatch<S: System, C: LaunchArg>(
        &self,
        system: S,
        tiling: Tiling,
        input: impl FnOnce(&Binder<'_>) -> C::RuntimeArg,
    ) where
        C::RuntimeArg: 'static,
    {
        self.core.launch_with(
            &[self.core.instance(system)],
            &StreamSet::none(&self.core),
            tiling,
            |binder| {
                vec![
                    BoundArgument::new::<Box<[u32]>>(CONTROL, self.control.buffer_arg()),
                    ConfigId::argument::<C>(input(binder)),
                ]
            },
        );
    }
}

impl<'a> DeviceEconomy<'a> {
    pub fn hosted(self, control: &'a CubeTensor, day: u32) -> EconomyHost<'a> {
        let shape = self.config.shape();
        let ledger = HostedLedger::shared(ActorExtents {
            ring: self.config.ring,
            fields: self.config.fields,
        });
        let actors = self.config.actors as usize;
        let table = |hosted: &TableShape, base, stride, rows| TableStore {
            schema: hosted.schema.clone(),
            layout: hosted.layout.clone(),
            buffer: self.state.clone(),
            storage: Storage { owner: Actor::NAME },
            base,
            stride,
            rows,
            derived: Derived::default(),
        };
        EconomyHost {
            economy: self,
            control,
            core: CoreWorld::hosted(Hosting {
                device: self.device.clone(),
                moment: Moment {
                    day,
                    ..Moment::default()
                },
                shape: &ledger.shape,
                tables: vec![
                    table(&ledger.actor, 0, shape.stride, actors),
                    table(
                        &ledger.firm,
                        shape.firm_cells() * TICK_WORDS,
                        shape.firm_rows(),
                        actors - shape.first_firm,
                    ),
                ],
                faults: control.clone(),
            }),
        }
    }
}

impl ProgramHost for EconomyHost<'_> {
    fn device(&self) -> &Device {
        self.economy.device
    }

    fn host(&self, casts: &[Cast], launch: impl FnOnce(Vec<BoundArgument>)) {
        self.core.host(casts, |standing| {
            launch(standing.into_iter().chain(self.shared()).collect());
        });
    }
}

impl EconomyHost<'_> {
    pub fn adopting(mut self, tables: impl IntoIterator<Item = TableStore>) -> Self {
        self.core.adopt(tables);
        self
    }

    pub fn run<S: System>(&self, system: S) {
        self.launch(&[self.core.instance(system)], Vec::new());
    }

    pub fn economy(&self) -> DeviceEconomy<'_> {
        self.economy
    }

    pub fn device(&self) -> &Device {
        self.economy.device
    }

    pub fn config(&self) -> &Configuration {
        self.economy.config
    }

    pub fn control(&self) -> &CubeTensor {
        self.control
    }

    pub fn run_tiled<S: System>(&self, system: S, tiling: Tiling) {
        self.launch_tiled(system, tiling, |_| None);
    }

    pub fn supply<S: System, C: LaunchArg>(&self, system: S, tiling: Tiling, input: C::RuntimeArg)
    where
        C::RuntimeArg: 'static,
    {
        self.dispatch::<S, C>(system, tiling, |_| input);
    }

    pub fn dispatch<S: System, C: LaunchArg>(
        &self,
        system: S,
        tiling: Tiling,
        input: impl FnOnce(&Binder<'_>) -> C::RuntimeArg,
    ) where
        C::RuntimeArg: 'static,
    {
        self.launch_tiled(system, tiling, |binder| {
            Some(ConfigId::argument::<C>(input(binder)))
        });
    }

    fn launch_tiled<S: System>(
        &self,
        system: S,
        tiling: Tiling,
        config: impl FnOnce(&Binder<'_>) -> Option<BoundArgument>,
    ) {
        self.core.launch_with(
            &[self.core.instance(system)],
            &StreamSet::none(&self.core),
            tiling,
            |binder| self.shared().chain(config(binder)).collect(),
        );
    }

    fn shared(&self) -> impl Iterator<Item = BoundArgument> {
        [
            BoundArgument::new::<ActorTable>(PROFILE, self.economy.actors.buffer_arg()),
            BoundArgument::new::<EconomyConfig>(CONFIG, self.economy.config.launch()),
            BoundArgument::new::<Box<[u32]>>(CONTROL, self.control.buffer_arg()),
        ]
        .into_iter()
    }

    pub fn core(&self) -> &CoreWorld {
        &self.core
    }

    pub fn launch(
        &self,
        instances: &[bad_econ_core::system::SystemInstance],
        configs: Vec<BoundArgument>,
    ) {
        self.launch_stage(StageLaunch {
            systems: instances,
            configs,
            tiling: StageTiling::Extent,
        });
    }

    pub fn launch_stage(&self, launch: StageLaunch<'_>) {
        let arguments = launch.configs.into_iter().chain(self.shared()).collect();
        let streams = StreamSet::none(&self.core);
        match launch.tiling {
            StageTiling::Extent => self.core.launch_bound(launch.systems, &streams, arguments),
            StageTiling::Stated(tiling) => {
                self.core
                    .launch_with(launch.systems, &streams, tiling, |_| arguments)
            }
        }
    }
}
