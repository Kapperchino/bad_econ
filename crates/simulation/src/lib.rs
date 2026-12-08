mod demography;
mod economy;
mod enterprise;
mod market;
mod registry;
pub mod reporting;
pub mod runtime;

use crate::runtime::{PhaseTiming, RuntimeState, SimulationCommand};
use anyhow::Result;
use bad_econ_compute::gpu::profiling::DeviceTimer;
use bad_econ_compute::gpu::tensor;
use bad_econ_compute::storage::layout::{TICK_WORDS, decode};
use bad_econ_compute::{Device, capabilities};
use bad_econ_domain::{
    ActorRows, Checkpoint, Field, Inspection, InspectionRequest, Market, ObservationSnapshot,
    Phase, PhaseEvidence, Scenario, ShopDiscovery, State, StateAudit,
};
use burn_wgpu::CubeTensor;
use bytemuck::Zeroable;
use economy::buffers::{DeviceEconomy, EconomyTensors, PhaseBuffers};
use economy::layout::{ActorMetadataRows, ObservationControlLayout, SummaryLayout};
use economy::spatial::SpatialIndex;
use economy::{
    EconomyStage, configuration, market::orders, parameters::EconomyParameters,
    transport::railway::RailStage,
};
use enterprise::{management::EnterpriseManagement, ownership::OwnershipRuntime};
use market::{
    FeedbackJournal, FeedbackStages, FreightActivity, FreightExecution, MarketClearing,
    MarketContext, MarketReplay, MarketWork,
};
use registry::{commit::EnterpriseCommit, growth::EntryCommit, transitions::TransitionCommit};
use reporting::observation::{ObservationBuffers, Observer};
use runtime::checkpoint::{CopyDirection, Recovery, StateTransfer};
use runtime::clock::Clock;
use runtime::lifecycle::{FaultControl, Lifecycle};
pub use runtime::memory::MemoryEstimate;

#[derive(Clone, Copy, Debug)]
pub enum Trace {
    Record,
    Discard,
}

pub struct Simulation {
    pub scenario: Scenario,
    pub device: Device,
    pub status: RuntimeState,
    pub snapshot: ObservationSnapshot,
    pub timings: Vec<PhaseTiming>,
    metadata: State,
    clock: Clock,
    modes: ExecutionModes,
    economy: EconomyTensors,
    market: MarketWork,
    observation: ObservationBuffers,
    recovery: Recovery,
    runtimes: Runtimes,
}

pub(crate) struct Runtimes {
    pub(crate) demography: demography::DemographyRuntime,
    pub(crate) research: Option<bad_econ_research::ResearchRuntime>,
    pub(crate) finance: Option<bad_econ_finance::FinanceRuntime>,
    pub(crate) ownership: OwnershipRuntime,
    pub(crate) management: EnterpriseManagement,
    pub(crate) migrations: registry::MigrationRegistry,
    pub(crate) enterprise_requests: CubeTensor,
}

#[derive(Clone, Copy)]
pub(crate) struct ExecutionModes {
    pub(crate) market_replay: MarketReplay,
    pub(crate) freight_activity: FreightActivity,
    pub(crate) freight_execution: FreightExecution,
}

impl ExecutionModes {
    fn initial() -> Self {
        Self {
            market_replay: MarketReplay::Reusable,
            freight_activity: FreightActivity::Active,
            freight_execution: FreightExecution::Synchronous,
        }
    }

    fn after_registry_growth(self, backend: capabilities::Backend) -> Self {
        Self {
            market_replay: match backend {
                capabilities::Backend::Metal => MarketReplay::Reusable,
                capabilities::Backend::Wgpu => MarketReplay::RegistryGrowth,
            },
            ..self
        }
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
            initial.values.len() as u64 * 24
                + initial.people.len() as u64 * 144
                + initial.actors.len() as u64 * 160,
        );
        device.memory_budget.admit_estimate("scenario", required)?;
        device.reclaim_memory(required)?;
        StateAudit::new(&scenario, &initial)?;
        let snapshot = ObservationSnapshot::default();
        let demography = demography::DemographyRuntime::new(&device, &scenario, &mut initial)?;

        let mut config = configuration::Configuration::new(&device, &scenario, &initial);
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
        let state = device.tensor(bytemuck::cast_slice(&tensor::state_values(
            &initial.values,
            count,
            stride,
        )));
        let recovery = Recovery::new(&device, state.meta.num_elements());
        let research = scenario
            .config()
            .research
            .as_ref()
            .map(|config| match &initial.research {
                Some(snapshot) => bad_econ_research::ResearchRuntime::restore(
                    &device, config, &scenario, &initial, snapshot,
                ),
                None => {
                    bad_econ_research::ResearchRuntime::new(&device, config, &scenario, &initial)
                }
            })
            .transpose()?
            .map(|research| research.with_actors(&initial.actors, stride as u32))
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
                    .map(|(index, actor)| bad_econ_finance::FinancialActor {
                        identity: actor.identity,
                        cash: initial.coordinate(Field::Cash, index),
                        kind: match actor.kind {
                            bad_econ_domain::ActorKind::Household => {
                                bad_econ_finance::FinancialActorKind::Household
                            }
                            bad_econ_domain::ActorKind::Firm(_) => {
                                bad_econ_finance::FinancialActorKind::Firm
                            }
                        },
                    })
                    .collect::<Vec<_>>();
                bad_econ_finance::FinanceRuntime::new(
                    &device,
                    config,
                    config.layout(initial.actors.len() * scenario.fields())?,
                    &actors,
                )
            })
            .transpose()?;
        let migrations = registry::MigrationRegistry::new(&initial);
        let management = EnterpriseManagement::new(&device, &initial);
        initial.values.clear();
        initial.values.shrink_to_fit();
        initial.research = None;
        initial.people.clear();
        initial.people.shrink_to_fit();
        let work = PhaseBuffers::new(&device, count, config.store_network);
        let control = device.tensor(bytemuck::cast_slice(&[ObservationControlLayout::zeroed()]));
        let summary = device.empty((scenario.fields() * TICK_WORDS).max(SummaryLayout::WORDS));
        let ownership = OwnershipRuntime::new(&device, &initial)?;
        let enterprise_requests = device.tensor(&vec![0; initial.actors.len()]);
        let audit = economy::accounting::audit::AuditBuffers::new(&device, &initial.actors);
        let searches = orders::SearchBuffers::new(&device, &initial.actors);
        let mut simulation = Self {
            scenario,
            device,
            status: RuntimeState::Paused,
            snapshot,
            timings: Vec::new(),
            clock: Clock::opening(initial.day),
            metadata: initial,
            modes: ExecutionModes::initial(),
            economy: EconomyTensors {
                state,
                actors,
                config,
                spatial,
                control,
            },
            market: MarketWork::new(work, searches),
            observation: ObservationBuffers { summary, audit },
            recovery,
            runtimes: Runtimes {
                demography,
                research,
                finance,
                ownership,
                management,
                migrations,
                enterprise_requests,
            },
        };
        simulation.snapshot = simulation.observe()?;
        simulation.transfer().copy_audited(CopyDirection::Save)?;
        simulation.device.client.memory_cleanup()?;
        simulation.device.admit("simulation memory", 0)?;
        Ok(simulation)
    }

    pub(crate) fn replace(&mut self, scenario: Scenario, state: State) -> Result<()> {
        let device = self.device.clone();
        *self = Self::from_state(scenario, state, device)?;
        Ok(())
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
        let timer = DeviceTimer::day_span(&self.device, self.clock.day + 1)?;
        let result = self.advance();
        if let Some(span) = timer.stop(&self.device)? {
            let method = span.method();
            let elapsed = span
                .elapsed()
                .ok_or_else(|| anyhow::anyhow!("benchmark day timing unavailable"))?;
            let mut output = 0u128;
            for good in bad_econ_domain::Good::ALL {
                output += u128::from(self.snapshot.produced[good].saturating_sub(previous[good]))
                    * u128::from(self.scenario.initial_price(good));
            }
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

    pub fn property_snapshot(
        &mut self,
    ) -> Result<Option<bad_econ_domain::property::PropertySnapshot>> {
        match self.scenario.config().property {
            None => Ok(None),
            Some(_) => {
                let state = self.download()?;
                bad_econ_domain::property::PropertySnapshot::from_state(&self.scenario, &state)
            }
        }
    }

    pub fn inspect(&mut self, request: InspectionRequest) -> Result<Inspection> {
        let row = request.row(&self.metadata.actors)?;
        let index = row.0;
        let parameters = EconomyParameters {
            offset: row.word(),
            ..self
                .markets()
                .phase_parameters(Phase::Audit, Market::Labor, 1)?
        };
        self.markets().run_stage(
            EconomyStage::Inspect,
            self.scenario.fields(),
            &parameters,
            &self.observation.summary,
        );
        let values = decode(&self.device.read_range(
            &self.observation.summary,
            0,
            self.scenario.fields() * TICK_WORDS,
        )?);
        Inspection::from_fields(
            &self.scenario,
            &self.metadata,
            self.clock.day,
            self.metadata.actors.at(index),
            |field| values[field as usize],
        )
    }

    pub(crate) fn gpu(&self) -> DeviceEconomy<'_> {
        self.economy.view(&self.device)
    }

    pub fn actors(&self) -> &ActorRows {
        &self.metadata.actors
    }

    pub fn memory_usage(&self) -> cubecl::MemoryUsage {
        self.device.memory_usage()
    }

    pub fn readback_bytes(&self) -> u64 {
        self.device.readbacks.bytes()
    }

    pub fn shop_discovery(&self) -> ShopDiscovery {
        self.metadata.shop_discovery
    }

    pub fn set_shop_discovery(&mut self, discovery: ShopDiscovery) {
        self.metadata.shop_discovery = discovery;
        self.economy.config.shop_discovery = discovery.per_mille();
    }

    pub(crate) fn refresh_freight_quotes(&self) {
        self.railways(RailStage::Access);
        self.railways(RailStage::Routes);
        self.railways(RailStage::Quotes);
    }

    pub(crate) fn railways(&self, stage: RailStage) {
        economy::transport::railway::launch(self.gpu(), &self.economy.control, stage);
    }

    pub(crate) fn markets(&self) -> MarketContext<'_> {
        MarketContext::new(self)
    }

    pub(crate) fn clearing(&mut self) -> MarketClearing<'_> {
        MarketClearing::new(self)
    }

    pub(crate) fn feedback(&self) -> FeedbackStages<'_> {
        FeedbackStages::new(self)
    }

    pub(crate) fn journal(&mut self) -> FeedbackJournal<'_> {
        FeedbackJournal::new(self)
    }

    pub(crate) fn faults(&self) -> FaultControl<'_> {
        FaultControl::new(self)
    }

    pub(crate) fn transfer(&mut self) -> StateTransfer<'_> {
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
