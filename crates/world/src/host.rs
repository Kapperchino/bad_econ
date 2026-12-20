use crate::{
    buffers::DeviceEconomy,
    configuration::{Configuration, EconomyConfig, MarketTables, PlanningTables},
    shape::LedgerShape,
    state::ActorTable,
    tables::{self, Actor, Firm, LaterActor, Nation, RailQuote, RailRegion, RailRoute, Region},
    towns::HomeTowns,
};
use bad_econ_compute::Device;
use bad_econ_compute::memo::Memo;
use bad_econ_compute::storage::{
    flags::{FAULT_KINDS, FAULT_WORD, FaultFlags, KernelFaults},
    layout::TICK_WORDS,
    tiles::Words,
};
use bad_econ_compute::system::{
    AsBufferArg, BoundArgument, Cast, ProgramHost, ResourceTouch, Sharing, View,
};
use bad_econ_core::{
    fault::{
        ArithmeticOverflow, ArithmeticUnderflow, DanglingReference, Fault, FaultId, FaultKinds,
        Faults,
    },
    gift::GiftOutOfRange,
    play::{Play, Theatre},
    policy::PolicyPlan,
    schedule::{StageLaunch, StageTiling},
    system::{Moment, System, SystemParam, Unit},
    table::{Storage, TableName},
    tally::Totals,
    world::{HostedShape, Hosting, TableShape, TableStore, World as CoreWorld},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::sync::Arc;

macro_rules! faults {
    ($($fault:ident),+ $(,)?) => {
        $(
            pub struct $fault;

            impl Fault for $fault {}
        )+

        fn flagged() -> [FaultId; FAULT_KINDS] {
            [
                FaultId::of::<ArithmeticOverflow>(),
                $(FaultId::of::<$fault>()),+
            ]
        }

        fn fault_kinds() -> FaultKinds {
            FaultKinds::mapped(FAULT_WORD, flagged())
            .recording(
                FaultId::of::<ArithmeticUnderflow>(),
                FaultId::of::<ArithmeticOverflow>(),
            )
            .recording(
                FaultId::of::<GiftOutOfRange>(),
                FaultId::of::<ArithmeticOverflow>(),
            )
            .recording(
                FaultId::of::<DanglingReference>(),
                FaultId::of::<InvalidCoordinate>(),
            )
        }
    };
}

faults!(
    InvalidCoordinate,
    TransitUnderflow,
    TransitMismatch,
    UnsettledCommitments,
    PayrollMismatch,
    ResearchMismatch,
    PropertyCapacity,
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

    pub fn later(&self, row: u32) -> u32 {
        self.config.first_firm + row
    }
}

impl SystemParam for Books {
    const TABLES: &'static [&'static str] = &[Actor::NAME];
    const VIEW: View = View::Raw;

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
    later: TableShape,
    actor: TableShape,
    firm: TableShape,
    nation: TableShape,
    region: TableShape,
    rail_region: TableShape,
    rail_route: TableShape,
    rail_quote: TableShape,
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
            later: TableShape::rows::<LaterActor>(),
            nation: TableShape::rows::<Nation>(),
            region: TableShape::rows::<Region>(),
            rail_region: TableShape::rows::<RailRegion>(),
            rail_route: TableShape::rows::<RailRoute>(),
            rail_quote: TableShape::rows::<RailQuote>(),
            actor,
            firm,
        }
    }

    fn of(shape: LedgerShape) -> Arc<Self> {
        static LEDGERS: Memo<ActorExtents, HostedLedger> = Memo::new();
        let extents = ActorExtents {
            ring: shape.ring as u32,
            fields: shape.fields as u32,
        };
        LEDGERS.get(extents, || Self::new(extents))
    }
}

pub struct EconomyHost<'a> {
    economy: DeviceEconomy<'a>,
    control: &'a CubeTensor,
    core: CoreWorld,
}

fn ledger_table(
    state: &CubeTensor,
    hosted: &TableShape,
    base: usize,
    stride: usize,
    rows: usize,
) -> TableStore {
    TableStore {
        stride,
        ..TableStore::within(
            hosted,
            state.clone(),
            Storage { owner: Actor::NAME },
            base,
            rows,
        )
    }
}

pub struct LedgerTables {
    pub actors: TableStore,
    pub firms: TableStore,
}

impl LedgerTables {
    pub fn of(state: &CubeTensor, shape: LedgerShape, actors: usize) -> Self {
        let ledger = HostedLedger::of(shape);
        Self {
            actors: ledger_table(state, &ledger.actor, 0, shape.stride, actors),
            firms: ledger_table(
                state,
                &ledger.firm,
                shape.firm_cells() * TICK_WORDS,
                shape.firm_rows(),
                actors - shape.first_firm,
            ),
        }
    }
}

impl<'a> DeviceEconomy<'a> {
    pub fn hosted(self, control: &'a CubeTensor, day: u32) -> EconomyHost<'a> {
        let shape = self.config.shape();
        let ledger = HostedLedger::of(shape);
        let actors = self.config.actors as usize;
        let households = self.config.first_firm as usize;
        let rail = &self.config.transport.rail.topology;
        let books = LedgerTables::of(self.state, shape, actors);
        let rows = |hosted, rows| ledger_table(self.state, hosted, 0, shape.stride, rows);
        let standing = [
            rows(&ledger.later, actors - households),
            books.actors,
            books.firms,
            rows(&ledger.nation, 1),
            rows(&ledger.region, self.config.regions()),
            rows(&ledger.rail_region, rail.region_count as usize),
            rows(&ledger.rail_route, rail.route_rows as usize),
            rows(
                &ledger.rail_quote,
                rail.quote_rows(self.config.ring) as usize,
            ),
        ];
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
                tables: standing.into_iter().chain(self.config.rolls()).collect(),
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

    pub fn beside(&self, tables: impl IntoIterator<Item = TableStore>) -> Self {
        Self {
            economy: self.economy,
            control: self.control,
            core: self.core.beside(tables),
        }
    }

    pub fn run<S: System>(&self, system: S) {
        self.launch_stage(StageLaunch {
            systems: &[self.core.instance(system)],
            configs: Vec::new(),
            tiling: StageTiling::Extent,
            totals: &Totals::default(),
        });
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

    pub fn play(&self) -> Play<'_, Self> {
        Play::new(self)
            .supply::<MarketTables>(|| self.config().tables())
            .supply::<PlanningTables>(|| self.config().planning_tables())
            .supply::<HomeTowns>(|| self.config().towns.homes())
    }

    pub fn rows<T: TableName>(&self) -> usize {
        self.core.table(T::NAME).rows
    }
}

impl Theatre for EconomyHost<'_> {
    fn world(&self) -> &CoreWorld {
        &self.core
    }

    fn launch_stage(&self, launch: StageLaunch<'_>) {
        let configs = launch.configs.into_iter().chain(self.shared()).collect();
        self.core.launch_stage(StageLaunch { configs, ..launch });
    }
}

#[cfg(any(test, feature = "testing"))]
mod probing {
    use super::*;
    use bad_econ_compute::system::{Input, Launched, Tiling};
    use bad_econ_core::{
        system::{ConfigId, SystemInstance},
        world::StreamSet,
    };

    impl EconomyHost<'_> {
        pub fn dispatch<S: Launched>(&self, system: S, tiling: Tiling, input: Input<S>) {
            self.core.launch_with(
                &[self.core.instance(system)],
                &StreamSet::none(&self.core),
                tiling,
                self.shared()
                    .chain([ConfigId::argument::<S::Input>(input)])
                    .collect(),
            );
        }

        pub fn launch(&self, systems: &[SystemInstance]) {
            self.launch_stage(StageLaunch {
                systems,
                configs: Vec::new(),
                tiling: StageTiling::Extent,
                totals: &Totals::default(),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_fault_is_reported_under_its_own_name() {
        let flags = [
            FaultFlags::ARITHMETIC_OVERFLOW,
            FaultFlags::INVALID_COORDINATE,
            FaultFlags::TRANSIT_UNDERFLOW,
            FaultFlags::TRANSIT_MISMATCH,
            FaultFlags::UNSETTLED_COMMITMENTS,
            FaultFlags::PAYROLL_MISMATCH,
            FaultFlags::RESEARCH_MISMATCH,
            FaultFlags::PROPERTY_CAPACITY,
        ];
        flags.into_iter().zip(flagged()).for_each(|(flag, fault)| {
            let words = [vec![0; FAULT_WORD], flag.words().to_vec()].concat();
            assert_eq!(fault_kinds().raised(&words), [fault]);
            assert_eq!(
                flag.iter_names().map(|(name, _)| name).collect::<String>(),
                fault
                    .name()
                    .chars()
                    .enumerate()
                    .flat_map(|(at, letter)| {
                        let gap = (at > 0 && letter.is_uppercase()).then_some('_');
                        gap.into_iter().chain([letter.to_ascii_uppercase()])
                    })
                    .collect::<String>()
            );
        });
    }
}
