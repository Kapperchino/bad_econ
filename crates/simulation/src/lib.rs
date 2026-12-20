#[cfg(test)]
mod demography_tests;
#[cfg(test)]
mod economy_tests;
#[cfg(test)]
mod enterprise_tests;
mod registry;
pub mod reporting;
pub mod runtime;

use crate::runtime::{PhaseTiming, RuntimeState, SimulationCommand};
use anyhow::Result;
use bad_econ_compute::gpu::profiling::DeviceTimer;
use bad_econ_compute::storage::{
    flags::CONTROL_WORDS,
    layout::{TICK_WORDS, decode},
};
use bad_econ_compute::{Device, MemoryBudget};
use bad_econ_core::{stream::StreamStore, world::TableStore};
use bad_econ_domain::{
    ActorKind, ActorRows, Checkpoint, Good, Inspection, InspectionRequest, Legislation,
    ObservationSnapshot, Phase, PhaseEvidence, Scenario, ShopDiscovery, State, StateAudit,
    property::PropertySnapshot,
};
pub use bad_econ_economy::subsystem::Trace;
pub(crate) use bad_econ_economy::world::World;
use bad_econ_economy::{
    accounting::{audit::AuditTables, inspection},
    buffers::{DeviceEconomy, EconomyTensors},
    clock::Clock,
    configuration,
    layout::ActorMetadataRows,
    market::feedback,
    recovery::{CopyDirection, Recovery},
    registry::records::Petition,
    runtime::EconomyRuntime,
    shape::LedgerShape,
    spatial::SpatialIndex,
    subsystem::Subsystem,
    transport::NetworkActivity,
};
use bad_econ_enterprise::{
    companies::CompanyRoster, management::EnterpriseManagement, ownership::OwnershipRuntime,
    runtime::EnterpriseRuntime,
};
use bad_econ_finance::{FinanceRuntime, FinancialActor, FinancialActorKind};
use bad_econ_research::ResearchRuntime;
use registry::{commit::EnterpriseCommit, growth::EntryCommit, transitions::TransitionCommit};
use reporting::observation::Observer;
use runtime::checkpoint::StateTransfer;
use runtime::day::{self, DaySchedule, DayTurn};
use runtime::lifecycle::{Lifecycle, PhaseChecks};
pub use runtime::memory::MemoryEstimate;
use runtime::memory::{STATE_COPIES, TICK_BYTES};

pub struct Simulation {
    pub status: RuntimeState,
    pub snapshot: ObservationSnapshot,
    pub timings: Vec<PhaseTiming>,
    world: World,
    subsystems: Subsystems,
    migrations: registry::MigrationRegistry,
    petitions: StreamStore,
    pub(crate) turn: DayTurn,
    pub(crate) schedule: DaySchedule,
}

pub(crate) struct Subsystems {
    pub(crate) economy: EconomyRuntime,
    pub(crate) demography: bad_econ_demography::DemographyRuntime,
    pub(crate) enterprise: EnterpriseRuntime,
    pub(crate) research: Option<ResearchRuntime>,
    pub(crate) finance: Option<FinanceRuntime>,
}

impl Subsystems {
    pub(crate) fn all(&self) -> [&dyn Subsystem; 5] {
        [
            &self.economy,
            &self.demography,
            &self.enterprise,
            &self.research,
            &self.finance,
        ]
    }

    fn tables(&self, world: &World) -> Vec<TableStore> {
        self.all()
            .into_iter()
            .flat_map(|subsystem| subsystem.tables(world))
            .collect()
    }
}

impl Simulation {
    pub fn new(scenario: Scenario, device: Device) -> Result<Self> {
        device
            .memory_budget
            .admit_estimate("scenario", MemoryEstimate::of(&scenario).bytes())?;
        let initial = scenario.initial()?;
        Self::from_state(scenario, initial, device)
    }

    pub fn from_checkpoint(checkpoint: Checkpoint, device: Device) -> Result<Self> {
        let restored = checkpoint.restore()?;
        Self::from_state(restored.scenario, restored.state, device)
    }

    pub(crate) fn from_state(
        scenario: Scenario,
        mut initial: State,
        device: Device,
    ) -> Result<Self> {
        let mut device = device.metered();
        unsafe {
            device.client.set_stream(burn::tensor::StreamId::current());
        }
        let required = MemoryEstimate::of(&scenario).bytes().max(
            initial.values.len() as u64 * size_of::<u64>() as u64
                + LedgerShape::of(&scenario, initial.actors.len()).cells() as u64
                    * (STATE_COPIES * TICK_BYTES)
                + initial.people.len() as u64 * 144
                + initial.actors.len() as u64 * 160,
        );
        device.memory_budget.admit_estimate("scenario", required)?;
        device.reclaim_memory(required)?;
        StateAudit::new(&scenario, &initial)?;
        let snapshot = ObservationSnapshot::default();
        let demography =
            bad_econ_demography::DemographyRuntime::new(&device, &scenario, &mut initial)?;

        let mut config = configuration::Configuration::new(
            &device,
            &scenario,
            &initial,
            &bad_econ_routing::Transports,
        );
        initial.ground.clone_from(&config.towns.map.occupied);
        let count = initial.actors.len();
        let stride = match (count, scenario.config().finance.as_ref()) {
            (4096.., None) => registry::entries::registry_stride(
                &scenario,
                &initial.actors,
                device.memory_budget.bytes().saturating_sub(required),
            ),
            _ => count,
        };
        config.state_stride = stride as u32;
        config.initialize_ring_occupancy(&device);
        let actor_layouts = ActorMetadataRows::from_actors(&scenario, &initial.actors);
        let actors = device.tensor(&actor_layouts.words());
        let spatial = device.tensor(&SpatialIndex::new(&scenario, &initial).words);
        let shape = config.shape();
        let state = device.tensor(bytemuck::cast_slice(&shape.store(&initial.values, count)?));
        let recovery = Recovery::new(&device, state.meta.num_elements());
        let economy = DeviceEconomy {
            device: &device,
            state: &state,
            actors: &actors,
            config: &config,
        };
        let research = scenario
            .config()
            .research
            .as_ref()
            .map(|config| match &initial.research {
                Some(snapshot) => {
                    ResearchRuntime::restore(economy, config, &scenario, &initial, snapshot)
                }
                None => ResearchRuntime::new(&device, config, &scenario, &initial),
            })
            .transpose()?
            .map(|research| research.with_actors(&initial.actors))
            .transpose()?;
        let finance = scenario
            .config()
            .finance
            .as_ref()
            .map(|config| {
                let actors = initial
                    .actors
                    .iter()
                    .enumerate()
                    .map(|(index, actor)| FinancialActor {
                        identity: actor.identity,
                        row: index as u32,
                        kind: match actor.kind {
                            ActorKind::Household => FinancialActorKind::Household,
                            ActorKind::Firm(_) => FinancialActorKind::Firm,
                        },
                    })
                    .collect::<Vec<_>>();
                FinanceRuntime::new(&device, config, config.layout(shape.cells())?, &actors)
            })
            .transpose()?;
        let migrations = registry::MigrationRegistry::new(&initial);
        let management = EnterpriseManagement::new(
            &device,
            &initial.actors,
            CompanyRoster::new(&device, &initial.actors, &initial.companies),
        );
        initial.values = Vec::new();
        initial.research = None;
        initial.people = Vec::new();
        let control = device.tensor(&[0; CONTROL_WORDS]);
        let ownership =
            OwnershipRuntime::new(&device, initial.actors.identities(), &initial.ownership)?;
        let petitions = StreamStore::vacant::<Petition>(&device);
        let world = World {
            scenario,
            device,
            clock: Clock::opening(initial.day),
            metadata: initial,
            economy: EconomyTensors {
                state,
                actors,
                config,
                spatial,
                control,
            },
            recovery,
        };
        let subsystems = Subsystems {
            economy: EconomyRuntime {
                feedback: feedback::buffer(&world.device, count),
                network_activity: NetworkActivity::Active,
                observation: AuditTables::new(&world.device),
            },
            demography,
            enterprise: EnterpriseRuntime {
                ownership,
                management,
            },
            research,
            finance,
        };
        let schedule = day::compile(
            &world.scenario,
            world
                .gpu()
                .hosted(&world.economy.control, 0)
                .adopting(subsystems.tables(&world))
                .core(),
        )?;
        let mut simulation = Self {
            status: RuntimeState::Paused,
            snapshot,
            timings: Vec::new(),
            world,
            subsystems,
            migrations,
            petitions,
            turn: DayTurn::new(Phase::Opening, Trace::Discard, PhaseChecks::Immediate),
            schedule,
        };
        simulation.snapshot = simulation.observe()?;
        simulation.transfer().copy_audited(CopyDirection::Save)?;
        simulation.world.device.client.memory_cleanup()?;
        simulation.world.device.admit("simulation memory", 0)?;
        Ok(simulation)
    }

    pub(crate) fn replace(&mut self, scenario: Scenario, state: State) -> Result<()> {
        let device = self.world.device.clone();
        *self = Self::from_state(scenario, state, device)?;
        Ok(())
    }

    pub fn explain_schedule(&self) -> String {
        self.schedule.explain()
    }

    pub(crate) fn hosted(&self) -> Result<bad_econ_world::host::EconomyHost<'_>> {
        Ok(self
            .world
            .hosted()?
            .adopting(self.subsystems.tables(&self.world)))
    }

    #[cfg(test)]
    pub(crate) fn run_stage(&mut self, name: &str) -> Result<()> {
        self.schedule.clone().run_stage(name, self)
    }

    pub fn phase(&mut self, phase: Phase, trace: Trace) -> Result<PhaseEvidence> {
        Lifecycle::new(self).phase(phase, trace)
    }

    pub fn advance(&mut self) -> Result<()> {
        Lifecycle::new(self).advance()
    }

    pub fn command(&mut self, command: SimulationCommand) -> Result<()> {
        Lifecycle::new(self).command(command)
    }

    pub fn benchmark_day(&mut self) -> Result<()> {
        let previous = self.snapshot.produced;
        let timer = DeviceTimer::day_span(&self.world.device, self.world.clock.day + 1)?;
        let result = self.advance();
        if let Some(span) = timer.stop(&self.world.device)? {
            let method = span.method();
            let elapsed = span
                .elapsed()
                .ok_or_else(|| anyhow::anyhow!("benchmark day timing unavailable"))?;
            let output = Good::ALL
                .into_iter()
                .map(|good| {
                    u128::from(self.snapshot.produced[good].saturating_sub(previous[good]))
                        * u128::from(self.world.scenario.initial_price(good))
                })
                .sum::<u128>();
            eprintln!(
                "DAY_SPAN day={} timing={method} ns={} output={output}",
                self.snapshot.day,
                elapsed.as_nanos()
            );
        }
        result
    }

    pub fn download(&mut self) -> Result<State> {
        self.transfer().download()
    }

    pub fn checkpoint(&mut self) -> Result<Checkpoint> {
        self.transfer().checkpoint()
    }

    pub fn observe(&mut self) -> Result<ObservationSnapshot> {
        self.observer().observe()
    }

    pub fn property_snapshot(&mut self) -> Result<Option<PropertySnapshot>> {
        match self.world.scenario.config().property {
            None => Ok(None),
            Some(_) => {
                let state = self.download()?;
                PropertySnapshot::from_state(&self.world.scenario, &state)
            }
        }
    }

    pub fn inspect(&mut self, request: InspectionRequest) -> Result<Inspection> {
        let world = &self.world;
        let row = request.row(&world.metadata.actors)?;
        let fields = world.scenario.fields();
        let statement = world.device.empty(fields * TICK_WORDS);
        inspection::inspect(world.hosted()?, row.word(), &statement);
        let values = decode(&world.device.read(&statement)?);
        Inspection::from_fields(
            &world.scenario,
            &world.metadata,
            world.clock.day,
            world.metadata.actors.at(row.0),
            |field| values[field as usize],
        )
    }

    pub fn actors(&self) -> &ActorRows {
        &self.world.metadata.actors
    }

    pub fn memory_usage(&self) -> cubecl::MemoryUsage {
        self.world.device.memory_usage()
    }

    pub fn readback_bytes(&self) -> u64 {
        self.world.device.readbacks.bytes()
    }

    pub fn shop_discovery(&self) -> ShopDiscovery {
        self.world.metadata.shop_discovery
    }

    pub fn set_shop_discovery(&mut self, discovery: ShopDiscovery) {
        self.world.set_shop_discovery(discovery);
    }

    pub fn legislation(&self) -> Legislation {
        self.world.legislation()
    }

    #[cfg(test)]
    pub(crate) fn markets(&mut self) -> bad_econ_economy::trade::Markets<'_> {
        bad_econ_economy::trade::Markets::new(&mut self.world, &mut self.subsystems.economy)
    }

    #[cfg(test)]
    pub(crate) fn markets_ref(&self) -> bad_econ_economy::trade::MarketsRef<'_> {
        bad_econ_economy::trade::MarketsRef::new(&self.world, &self.subsystems.economy)
    }

    pub fn scenario(&self) -> &Scenario {
        &self.world.scenario
    }

    pub fn device(&self) -> &Device {
        &self.world.device
    }

    pub fn set_memory_budget(&mut self, budget: MemoryBudget) {
        self.world.device.memory_budget = budget;
    }

    pub(crate) fn transfer(&self) -> StateTransfer<'_> {
        StateTransfer::new(self)
    }

    pub(crate) fn observer(&self) -> Observer<'_> {
        Observer::new(self)
    }

    pub(crate) fn enterprises(&mut self) -> EnterpriseCommit<'_> {
        EnterpriseCommit::new(self)
    }

    pub(crate) fn entries(&mut self) -> EntryCommit<'_> {
        EntryCommit::new(self)
    }

    pub(crate) fn transitions(&mut self) -> TransitionCommit<'_> {
        TransitionCommit::new(self)
    }
}
