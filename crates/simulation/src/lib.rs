#[cfg(test)]
mod compression_tests;
#[cfg(test)]
mod demography_tests;
#[cfg(test)]
mod economy_tests;
#[cfg(test)]
mod enterprise_tests;
mod registry;
pub mod reporting;
pub mod runtime;

use crate::runtime::{Audit, PhaseTiming, RuntimeState, SimulationCommand};
use anyhow::{Context, Result};
use bad_econ_core::gpu::profiling::DeviceTimer;
use bad_econ_core::{Device, MemoryBudget};
use bad_econ_core::{
    operator::Excerpt,
    schedule::Driver,
    world::{DayProfile, Inventory, Lens, Recording, Rewound, Version, World as CoreWorld},
};
use bad_econ_demography::{DemographyRuntime, Populace};
use bad_econ_domain::{
    ActorRows, Checkpoint, ColumnIndex, Compressed, Field, Good, GroupTarget, Inspection,
    InspectionRequest, Legislation, ObservationSnapshot, Phase, PhaseEvidence, Scenario,
    ShopDiscovery, State, StateAudit, ledger::Decision, property::PropertySnapshot,
};
pub use bad_econ_economy::subsystem::Trace;
pub(crate) use bad_econ_economy::world::World;
use bad_econ_economy::{
    accounting::audit::{self, RingValidation},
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
use bad_econ_research::{Laboratories, ResearchRuntime, resettled};
use reporting::{
    observation::observe_rings,
    steps::{Followed, StepTotal},
};
use runtime::day::{self, DaySchedule, DayTurn};
use runtime::lifecycle::{self, PhaseChecks};
pub use runtime::memory::{MemoryEstimate, affordable_groups};
use runtime::memory::{STATE_COPIES, TICK_BYTES};

pub struct Simulation {
    audit: Audit,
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

    pub fn replay(start: &bad_econ_domain::Restored, device: Device) -> Result<Self> {
        Self::from_state(start.scenario.clone(), start.state.clone(), device)
    }

    pub fn compressed(&self, people: GroupTarget) -> Result<Self> {
        self.compressed_with_orders(people, GroupTarget::USUAL_ORDERS)
    }

    pub fn compressed_with_orders(&self, people: GroupTarget, orders: GroupTarget) -> Result<Self> {
        let state = runtime::checkpoint::state(self, Version::Audited)?;
        let Compressed { scenario, state } =
            Compressed::with_orders(&self.world.scenario, &state, people, orders)?;
        let config = scenario.config().research.as_ref();
        let research = config
            .zip(state.research.clone())
            .map(|(config, snapshot)| resettled(config, &scenario, &state, snapshot))
            .transpose()?;
        let state = State { research, ..state };
        Self::from_state(scenario, state, self.world.device.clone())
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
        let config = configuration::Configured::new(&device, &scenario, &initial);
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
            .map(|config| bad_econ_finance::contracts(&device, config, &initial.actors))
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
        let first_firm = world.config().first_firm as usize;
        world.adopt(feedback::tables(&device, count));
        let crafts = handicrafts::table(&device, &world.scenario);
        world.adopt([
            news::sourcings(&device, count, first_firm),
            ventures,
            crafts,
        ]);
        world.adopt(contracts.into_iter().flatten());
        let demography = populace.settle(&mut world);
        let research = laboratories
            .map(|laboratories| laboratories.settle(&mut world, researched.as_ref()))
            .transpose()?;
        let mut simulation = Self {
            audit: Audit::Daily,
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
        lifecycle::phase(self, phase, trace)
    }

    pub fn advance(&mut self) -> Result<()> {
        lifecycle::advance(self)
    }

    pub fn advance_with(&mut self, audit: Audit) -> Result<()> {
        self.audit = audit;
        let advanced = lifecycle::advance(self);
        self.audit = Audit::Daily;
        advanced
    }

    pub fn day(&self) -> u64 {
        self.world.clock.day
    }

    pub fn current_snapshot(&self) -> Option<&ObservationSnapshot> {
        Some(&self.snapshot).filter(|snapshot| snapshot.day == self.day())
    }

    pub fn record(&mut self, lens: Lens, days: u32) -> Result<Recording> {
        self.status = RuntimeState::Paused;
        Recording::of(self, lens, |simulation| {
            (0..days).try_for_each(|_| simulation.advance())
        })
    }

    pub fn follow(&mut self, fields: &[Field]) -> Result<Vec<StepTotal>> {
        let followed = Followed::households(fields, self.actors());
        let lens = Lens::default().tallying(followed.tallies.iter().cloned());
        followed.totals(&self.record(lens, 1)?)
    }

    pub fn profile(&mut self, days: u32) -> Result<DayProfile> {
        self.profile_with(days, |_| Audit::Daily)
    }

    pub fn profile_with(&mut self, days: u32, audit: impl Fn(u64) -> Audit) -> Result<DayProfile> {
        DayProfile::of(self, |simulation| {
            (0..days).try_for_each(|_| simulation.advance_with(audit(simulation.day() + 1)))
        })
    }

    pub fn investigate(&mut self) -> Result<Recording> {
        self.record(Lens::default().faults(), 1)
    }

    pub fn inventory(&self) -> Inventory {
        self.world.inventory()
    }

    pub fn command(&mut self, command: SimulationCommand) -> Result<()> {
        lifecycle::command(self, command)
    }

    pub fn benchmark_day(&mut self) -> Result<()> {
        self.benchmark_with(Audit::Daily).map(drop)
    }

    pub fn benchmark_with(&mut self, audit: Audit) -> Result<Audit> {
        let timed = DeviceTimer::measures_day(self.day() + 1);
        let audit = match (audit, timed) {
            (Audit::Incremental, true) => Audit::Daily,
            (mode, _) => mode,
        };
        let previous = match (timed, self.current_snapshot()) {
            (true, None) => self.observe()?.produced,
            _ => self.snapshot.produced,
        };
        let timer = DeviceTimer::day_span(&self.world.device, self.world.clock.day + 1)?;
        let result = self.advance_with(audit);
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
                self.day(),
                elapsed.as_nanos()
            );
        }
        result.map(|_| audit)
    }

    pub fn columns(&self, columns: &[ColumnIndex]) -> Result<Vec<Vec<u64>>> {
        self.world.read_columns(columns, 0..self.actors().len())
    }

    pub fn download(&mut self) -> Result<State> {
        runtime::checkpoint::state(self, Version::Live)
    }

    pub fn checkpoint(&mut self) -> Result<Checkpoint> {
        let state = runtime::checkpoint::state(self, Version::Audited)?;
        Checkpoint::of(&self.world.scenario, state)
    }

    pub fn observe(&mut self) -> Result<ObservationSnapshot> {
        observe_rings(self, RingValidation::All)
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

    pub fn memory_usage(&self) -> bad_econ_core::MemoryUsage {
        self.world.device.memory_usage()
    }

    pub fn readback_bytes(&self) -> u64 {
        self.world.device.readbacks.bytes()
    }

    pub fn shop_discovery(&self) -> ShopDiscovery {
        self.world.metadata.shop_discovery
    }

    pub fn legislation(&self) -> Legislation {
        self.world.legislation()
    }

    #[cfg(test)]
    pub(crate) fn markets(&mut self) -> bad_econ_economy::trade::Markets<'_> {
        bad_econ_economy::trade::Markets::new(&mut self.world, &mut self.economy)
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
}
