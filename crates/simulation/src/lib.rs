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
use anyhow::{Context, Result};
use bad_econ_compute::gpu::profiling::DeviceTimer;
use bad_econ_compute::{Device, MemoryBudget};
use bad_econ_core::{
    operator::Excerpt,
    schedule::Driver,
    world::{Rewound, Version, World as CoreWorld},
};
use bad_econ_demography::{DemographyRuntime, Populace};
use bad_econ_domain::{
    ActorKind, ActorRows, Checkpoint, Good, Inspection, InspectionRequest, Legislation,
    ObservationSnapshot, Phase, PhaseEvidence, Scenario, ShopDiscovery, State, StateAudit,
    ledger::Decision, property::PropertySnapshot,
};
pub use bad_econ_economy::subsystem::Trace;
pub(crate) use bad_econ_economy::world::World;
use bad_econ_economy::{
    accounting::audit,
    configuration,
    ledger::{ledger_row_limit, ledger_ticks},
    market::{feedback, news},
    production::handicrafts,
    runtime::EconomyRuntime,
    subsystem::{Hosted, Hosts, Turn},
    transport::NetworkActivity,
    world::Opening,
};
use bad_econ_enterprise::vacancies;
use bad_econ_finance::{Contracts, FinancialActor, FinancialActorKind};
use bad_econ_research::{Laboratories, ResearchRuntime};
use registry::{commit::EnterpriseCommit, growth::EntryCommit, transitions::TransitionCommit};
use reporting::observation::Observer;
use runtime::day::{self, DaySchedule, DayTurn};
use runtime::lifecycle::{Lifecycle, PhaseChecks};
pub use runtime::memory::MemoryEstimate;
use runtime::memory::{STATE_COPIES, TICK_BYTES};

pub struct Simulation {
    pub status: RuntimeState,
    pub snapshot: ObservationSnapshot,
    pub timings: Vec<PhaseTiming>,
    world: World,
    economy: EconomyRuntime,
    demography: DemographyRuntime,
    research: Option<ResearchRuntime>,
    migrations: registry::MigrationRegistry,
    audited_demography: DemographyRuntime,
    previous: Option<Box<Simulation>>,
    pub(crate) turn: DayTurn,
    pub(crate) schedule: DaySchedule,
}

impl Driver for Simulation {
    fn world(&self) -> &CoreWorld {
        &self.world
    }
}

impl Hosted for Simulation {
    fn economy(&self) -> &World {
        &self.world
    }

    fn note(&mut self, decisions: Vec<Decision>) {
        self.turn.evidence.events += decisions.len();
        if let Trace::Record = self.turn.trace {
            self.turn.evidence.decisions.extend(decisions);
        }
    }
}

macro_rules! hosts {
    ($($runtime:ty => $field:ident),+ $(,)?) => {
        $(
            impl Hosts<$runtime> for Simulation {
                fn turn(&mut self) -> Turn<'_, $runtime> {
                    Turn {
                        world: &mut self.world,
                        runtime: &mut self.$field,
                        trace: self.turn.trace,
                        evidence: &mut self.turn.evidence,
                    }
                }
            }
        )+
    };
}

hosts! {
    EconomyRuntime => economy,
    DemographyRuntime => demography,
    Option<ResearchRuntime> => research,
}

fn financial_actors(actors: &ActorRows) -> Vec<FinancialActor> {
    actors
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
        .collect()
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
            initial.values.bytes() as u64
                + ledger_ticks(&scenario, initial.actors.len()) as u64
                    * (STATE_COPIES * TICK_BYTES)
                + initial.people.len() as u64 * 144
                + initial.actors.len() as u64 * 160,
        );
        device.memory_budget.admit_estimate("scenario", required)?;
        (initial.actors.len() <= ledger_row_limit(&scenario))
            .then_some(())
            .context("population exceeds GPU address space")?;
        device.reclaim_memory(required)?;
        StateAudit::new(&scenario, &initial)?;
        let populace = DemographyRuntime::enrolled(&device, &scenario, &mut initial)?;
        let config = configuration::Configured::new(
            &device,
            &scenario,
            &initial,
            &bad_econ_routing::Transports,
        );
        initial.ground.clone_from(&config.config.towns.map.occupied);
        let count = initial.actors.len();
        let capacity = match (count, scenario.config().finance.as_ref()) {
            (4096.., None) => registry::entries::registry_stride(
                &scenario,
                &initial.actors,
                device.memory_budget.bytes().saturating_sub(required),
            ),
            _ => count,
        };
        let laboratories = scenario
            .config()
            .research
            .as_ref()
            .map(|config| Laboratories::new(&device, config, &scenario, &initial))
            .transpose()?;
        let finance = scenario.config().finance.as_ref();
        let contracts = finance
            .map(|config| Contracts::new(&device, config, &financial_actors(&initial.actors)))
            .transpose()?;
        let balances = finance.map_or_else(Vec::new, bad_econ_finance::balances);
        let holdings = registry::holdings(
            &device,
            &initial.actors,
            &initial.companies,
            &initial.ownership,
        )?;
        let migrations = registry::MigrationRegistry::new(&initial);
        let researched = initial.research.take();
        initial.people = Vec::new();
        let mut world = World::new(
            &device,
            Opening {
                scenario,
                state: initial,
                config,
                capacity,
                balances,
            },
        )?;
        world.adopt(holdings);
        world.adopt(audit::tables(&device));
        let ventures = vacancies::table(&device, &world.scenario)?;
        let firms = count - world.config().first_firm as usize;
        world.adopt(feedback::tables(&device, count));
        let crafts = handicrafts::table(&device, &world.scenario);
        world.adopt([news::sourcings(&device, firms), ventures, crafts]);
        world.adopt(contracts.into_iter().flat_map(Contracts::tables));
        let demography = populace.settle(&mut world);
        let research = laboratories
            .map(|laboratories| laboratories.settle(&mut world, researched.as_ref()))
            .transpose()?;
        let mut simulation = Self {
            status: RuntimeState::Paused,
            snapshot: ObservationSnapshot::default(),
            timings: Vec::new(),
            schedule: day::compile(&world.scenario, &world)?,
            world,
            economy: EconomyRuntime {
                network_activity: NetworkActivity::Active,
            },
            audited_demography: demography.clone(),
            demography,
            research,
            migrations,
            previous: None,
            turn: DayTurn::new(Phase::Opening, Trace::Discard, PhaseChecks::Immediate),
        };
        simulation.snapshot = simulation.observe()?;
        simulation.save()?;
        simulation.world.device.release_memory()?;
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

    pub(crate) fn populace(&self) -> Populace {
        self.demography.populace(&self.world)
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
        runtime::checkpoint::state(self, Version::Live)
    }

    pub fn checkpoint(&mut self) -> Result<Checkpoint> {
        let state = runtime::checkpoint::state(self, Version::Audited)?;
        Checkpoint::of(&self.world.scenario, state)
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
        let account = registry::accounts(world, vec![row.word()]);
        let values = Excerpt::read(&world.device, &[account])?.values();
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
        bad_econ_economy::trade::Markets::new(&mut self.world, &mut self.economy)
    }

    #[cfg(test)]
    pub(crate) fn markets_ref(&self) -> bad_econ_economy::trade::MarketsRef<'_> {
        bad_econ_economy::trade::MarketsRef::new(&self.world, &self.economy)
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

    pub(crate) fn save(&mut self) -> Result<()> {
        self.world.save()?;
        self.audited_demography = self.demography.clone();
        self.previous = None;
        Ok(())
    }

    pub(crate) fn rewind(&mut self) -> Result<Rewound> {
        let shortfall = self.world.shortfall();
        match self.previous.take() {
            Some(before) => *self = *before,
            None => (),
        }
        self.demography = self.audited_demography.clone();
        let rewound = self.world.rewind_past(shortfall?)?;
        self.migrations = registry::MigrationRegistry::read(&self.world)?;
        Ok(rewound)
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
