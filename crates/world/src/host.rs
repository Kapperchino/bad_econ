use crate::{
    buffers::DeviceEconomy,
    configuration::{Configuration, EconomyConfig, MarketTables},
    state::ActorTable,
    tables::{self, Actor, Firm},
};
use bad_econ_compute::Device;
use bad_econ_compute::storage::{flags::FAULT_WORD, layout::TICK_WORDS, tiles::Words};
use bad_econ_compute::system::{AsBufferArg, Binder, Tiling};
use bad_econ_core::{
    fault::{ArithmeticOverflow, Fault, FaultId, FaultKinds},
    kernel::BoundArgument,
    policy::PolicyPlan,
    system::{ConfigId, Moment, System, SystemParam, Unit},
    table::{Extents, Storage, Table, TableLayout, TableName, TableSchema},
    world::{HostedShape, Hosting, StreamSet, TableStore, World as CoreWorld},
};
use bad_econ_domain::enterprise::CommercialNetworks;
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock, RwLock},
};

macro_rules! faults {
    ($($fault:ident),+ $(,)?) => {
        $(
            pub struct $fault;

            impl Fault for $fault {}
        )+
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

pub fn fault_kinds() -> FaultKinds {
    FaultKinds::mapped(
        FAULT_WORD,
        [
            FaultId::of::<ArithmeticOverflow>(),
            FaultId::of::<InvalidCoordinate>(),
            FaultId::of::<TransitUnderflow>(),
            FaultId::of::<TransitMismatch>(),
            FaultId::of::<UnsettledCommitments>(),
            FaultId::of::<DemandOverflow>(),
            FaultId::of::<PayrollMismatch>(),
            FaultId::of::<ResearchMismatch>(),
            FaultId::of::<PropertyCapacity>(),
            FaultId::of::<ClaimCapacity>(),
            FaultId::of::<StapleObservationCapacity>(),
        ],
    )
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

    fn fetch(unit: &Unit<'_>) -> BooksExpand {
        let arguments = unit.arguments();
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
    fn fetch(unit: &Unit<'_>) -> ControlExpand {
        ControlExpand {
            words: unit
                .arguments()
                .read::<Box<[u32]>>(CONTROL)
                .clone_unchecked(),
        }
    }
}

#[derive(CubeType)]
pub struct Tables {
    pub market: MarketTables,
}

impl SystemParam for Tables {
    fn fetch(unit: &Unit<'_>) -> TablesExpand {
        TablesExpand {
            market: unit
                .arguments()
                .read::<MarketTables>(TABLES)
                .clone_unchecked(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableAccess {
    Market,
    Commercial,
}

const TABLES: &str = "tables";
const PROFILE: &str = "profile";
const CONFIG: &str = "config";
const CONTROL: &str = "control";

struct HostedTable {
    schema: Arc<TableSchema>,
    layout: TableLayout,
}

impl HostedTable {
    fn new<T: Table>(extents: &Extents) -> Self {
        let schema = Arc::new(T::schema());
        Self {
            layout: schema.layout(extents),
            schema,
        }
    }
}

struct HostedLedger {
    actor: HostedTable,
    firm: HostedTable,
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
        let actor = HostedTable::new::<Actor>(&extents);
        let firm = HostedTable::new::<Firm>(&extents);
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
        static LEDGERS: RwLock<BTreeMap<ActorExtents, Arc<HostedLedger>>> =
            RwLock::new(BTreeMap::new());
        let known = LEDGERS
            .read()
            .expect("hosted ledgers")
            .get(&extents)
            .cloned();
        known.unwrap_or_else(|| {
            LEDGERS
                .write()
                .expect("hosted ledgers")
                .entry(extents)
                .or_insert_with(|| Arc::new(Self::new(extents)))
                .clone()
        })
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
                    TableStore {
                        schema: ledger.actor.schema.clone(),
                        layout: ledger.actor.layout.clone(),
                        buffer: self.state.clone(),
                        storage: Storage { owner: Actor::NAME },
                        base: 0,
                        stride: shape.stride,
                        rows: self.config.actors as usize,
                    },
                    TableStore {
                        schema: ledger.firm.schema.clone(),
                        layout: ledger.firm.layout.clone(),
                        buffer: self.state.clone(),
                        storage: Storage { owner: Actor::NAME },
                        base: shape.firm_cells() * TICK_WORDS,
                        stride: shape.firm_rows(),
                        rows: self.config.actors as usize - shape.first_firm,
                    },
                ],
                faults: control.clone(),
            }),
        }
    }
}

impl EconomyHost<'_> {
    pub fn run<S: System>(&self, system: S) {
        self.run_with(system, Vec::new());
    }

    pub fn run_with<S: System>(&self, system: S, configs: Vec<BoundArgument>) {
        self.launch(&[self.core.instance(system)], configs);
    }

    pub fn commercial_access(&self) -> TableAccess {
        match self.economy.config.commercial_networks {
            CommercialNetworks::Enabled => TableAccess::Commercial,
            CommercialNetworks::Disabled
            | CommercialNetworks::Relationships
            | CommercialNetworks::Information => TableAccess::Market,
        }
    }

    pub fn run_trading<S: System>(&self, system: S, access: TableAccess) {
        let tables = match access {
            TableAccess::Market => self.economy.config.tables(),
            TableAccess::Commercial => self.economy.config.commercial_tables(),
        };
        self.run_with(
            system,
            vec![BoundArgument::new::<MarketTables>(TABLES, tables)],
        );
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
        self.core.launch_with(
            &[self.core.instance(system)],
            &StreamSet::none(&self.core),
            tiling,
            |_| self.shared().collect(),
        );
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
        self.core.launch_with(
            &[self.core.instance(system)],
            &StreamSet::none(&self.core),
            tiling,
            |binder| {
                self.shared()
                    .chain([ConfigId::argument::<C>(input(binder))])
                    .collect()
            },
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
        let arguments = configs.into_iter().chain(self.shared()).collect();
        self.core
            .launch_bound(instances, &StreamSet::none(&self.core), arguments);
    }
}
