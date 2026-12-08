use crate::runtime::{PhaseTiming, RuntimeState, SimulationCommand};
use crate::{
    Simulation, Trace,
    economy::{
        self, EconomyStage,
        flags::CLAIM_CAPACITY_LOW_WORD,
        market::{feedback, pricing::REPLACEMENT_QUOTES, search::quotes::SEARCH_PLANE},
        policy::{self, MATCHING_ROUNDS},
        transport::railway::freight,
    },
    market::{FreightExecution, MarketTurn, MatchingRound, ProvisionMarket},
    runtime::checkpoint::CopyDirection,
};
use anyhow::{Context, Result, anyhow};
use bad_econ_compute::capabilities::PlaneWidth;
use bad_econ_compute::storage::{
    flags::{self, CONTROL_WORDS, FaultFlags},
    layout::*,
};
use bad_econ_domain::{arithmetic::add, *};
use bad_econ_finance as finance;
use bad_econ_research::PhaseSlot;
use std::time::Instant;

const MILLISECONDS_PER_SECOND: f64 = 1000.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum PhaseChecks {
    Immediate,
    Batched,
}

impl PhaseChecks {
    fn carries_faults(self, phase: Phase) -> bool {
        self == Self::Batched
            && matches!(
                phase,
                Phase::Observation | Phase::Proposal | Phase::Commitment | Phase::AccountsDecisions
            )
    }
}

#[derive(Clone, Copy)]
enum LocalStep {
    FreightQuotes,
    InputQuotes,
    ClearFeedback,
    Economy,
    FirmRent,
    RailInfrastructure,
    Property,
}

impl LocalStep {
    fn plan(phase: Phase) -> &'static [Self] {
        match phase {
            Phase::Opening => &[Self::ClearFeedback, Self::Economy, Self::Property],
            Phase::Proposal => &[
                Self::FreightQuotes,
                Self::InputQuotes,
                Self::Economy,
                Self::Property,
            ],
            Phase::AccountsDecisions => &[Self::InputQuotes, Self::Economy, Self::Property],
            Phase::PhysicalClose => &[Self::Economy, Self::Property],
            Phase::WorkPayment => &[
                Self::Economy,
                Self::FirmRent,
                Self::RailInfrastructure,
                Self::Property,
            ],
            Phase::Observation | Phase::Commitment | Phase::ProvisionPurchase | Phase::Audit => {
                &[Self::Economy, Self::Property]
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct ClaimCapacityDemand {
    records: std::num::NonZeroU64,
}

impl std::fmt::Display for ClaimCapacityDemand {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "freight claim storage requires {} records",
            self.records
        )
    }
}

impl std::error::Error for ClaimCapacityDemand {}

#[derive(Debug)]
pub(crate) struct StapleCapacityDemand;

impl std::fmt::Display for StapleCapacityDemand {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("seller demand observation journal needs more records")
    }
}

impl std::error::Error for StapleCapacityDemand {}

#[derive(Clone, Copy)]
enum DayReplay {
    Freight(u64),
    StapleObservations,
}

impl DayReplay {
    fn from_error(error: &anyhow::Error) -> Option<Self> {
        error
            .downcast_ref::<ClaimCapacityDemand>()
            .map(|demand| Self::Freight(demand.records.get()))
            .or_else(|| {
                error
                    .downcast_ref::<StapleCapacityDemand>()
                    .map(|_| Self::StapleObservations)
            })
    }
}

pub(crate) struct FaultControl<'a> {
    simulation: &'a Simulation,
}

impl<'a> FaultControl<'a> {
    pub(crate) fn new(simulation: &'a Simulation) -> Self {
        Self { simulation }
    }

    pub(crate) fn clear(&self) {
        self.simulation
            .device
            .clear(&self.simulation.economy.control);
    }

    pub(crate) fn check(&self) -> Result<()> {
        let faults = self.simulation.device.read_range(
            &self.simulation.economy.control,
            flags::FAULT_WORD,
            flags::FAULT_KINDS,
        )?;
        self.result(FaultFlags::gather(&faults)?)
    }

    pub(crate) fn result(&self, faults: FaultFlags) -> Result<()> {
        let mut faults = faults;
        let capacity = faults.contains(FaultFlags::CLAIM_CAPACITY);
        faults.remove(FaultFlags::CLAIM_CAPACITY);
        faults.into_result()?;
        match capacity {
            true => {
                let words = self.simulation.device.read_range(
                    &self.simulation.economy.control,
                    CLAIM_CAPACITY_LOW_WORD,
                    2,
                )?;
                let records =
                    std::num::NonZeroU64::new(u64::from(words[0]) | (u64::from(words[1]) << 32))
                        .context("freight capacity demand is empty")?;
                Err(ClaimCapacityDemand { records }.into())
            }
            false => Ok(()),
        }
    }
}

pub(crate) struct Lifecycle<'a> {
    simulation: &'a mut Simulation,
}

impl<'a> Lifecycle<'a> {
    pub(crate) fn new(simulation: &'a mut Simulation) -> Self {
        Self { simulation }
    }

    pub(crate) fn phase(&mut self, phase: Phase, trace: Trace) -> Result<PhaseEvidence> {
        self.simulation.status.operational()?;
        self.simulation.clock.expect(phase)?;
        self.with_replay(|lifecycle| lifecycle.catch_up(phase, trace))
    }

    fn catch_up(&mut self, phase: Phase, trace: Trace) -> Result<PhaseEvidence> {
        let start = self.simulation.clock.next_phase;
        Phase::ALL
            .into_iter()
            .skip_while(|&pending| pending != start)
            .take_while(|&pending| pending != phase)
            .chain(std::iter::once(phase))
            .try_fold(PhaseEvidence::default(), |_, pending| {
                self.advance_phase(pending, trace, PhaseChecks::Immediate)
            })
    }

    fn advance_phase(
        &mut self,
        phase: Phase,
        trace: Trace,
        checks: PhaseChecks,
    ) -> Result<PhaseEvidence> {
        self.simulation.status.operational()?;
        self.simulation.clock.expect(phase)?;
        let previous = (phase == Phase::Audit).then(|| self.simulation.snapshot.clone());
        self.simulation.status = RuntimeState::Advancing(phase);
        let result = self
            .simulation
            .device
            .reclaim_memory(0)
            .and_then(|_| self.execute_phase(phase, trace, checks))
            .and_then(|evidence| {
                self.simulation
                    .device
                    .admit(format_args!("simulation memory during {phase:?}"), 0)?;
                Ok(evidence)
            });
        match result {
            Ok(evidence) => {
                if let Phase::Audit = phase {
                    self.simulation
                        .transfer()
                        .copy_audited(CopyDirection::Save)?;
                    self.simulation.status = RuntimeState::Running;
                }
                self.simulation.clock.complete(phase);
                Ok(evidence)
            }
            Err(error) => {
                self.simulation.clock.rewind();
                if let Some(snapshot) = previous {
                    self.simulation.snapshot = snapshot;
                }
                self.simulation.status = RuntimeState::Fault {
                    last_audited_day: self.simulation.clock.audited_day,
                    message: error.to_string(),
                };
                Err(
                    match self
                        .simulation
                        .transfer()
                        .copy_audited(CopyDirection::Restore)
                    {
                        Ok(()) => error,
                        Err(restore) => error
                            .context(format!("restoring the audited state failed: {restore:#}")),
                    },
                )
            }
        }
    }

    fn execute_phase(
        &mut self,
        phase: Phase,
        trace: Trace,
        checks: PhaseChecks,
    ) -> Result<PhaseEvidence> {
        self.simulation.economy.config.heating_per_person =
            bad_econ_domain::calendar::Weather::on_day(self.simulation.clock.day)
                .heating_units_per_person;
        economy::market::construction::refresh(self.simulation.gpu());
        self.simulation.runtimes.demography.before(
            self.simulation.gpu(),
            &self.simulation.economy.control,
            phase,
            self.simulation.clock.day,
        )?;
        if let Phase::Observation = phase {
            self.simulation.runtimes.management.assign(
                &self.simulation.device,
                &self.simulation.economy.state,
                &self.simulation.economy.config,
                self.simulation.clock.kernel_day()?,
            );
        }
        let mut evidence = PhaseEvidence::default();
        if checks.carries_faults(phase) {
            self.simulation
                .device
                .clear_except_fault(&self.simulation.economy.control);
        } else {
            self.simulation.faults().clear();
        }
        if let Some(research) = &self.simulation.runtimes.research {
            research.enqueue_phase(
                &self.simulation.device,
                &self.simulation.economy.state,
                &self.simulation.economy.control,
                phase,
                PhaseSlot::Before,
                self.simulation.clock.kernel_day()?,
            )?;
        }
        self.finance_phase(phase, trace, &mut evidence)?;
        match phase {
            Phase::Commitment => {
                std::iter::once(policy::RETAINED_LABOR_ROUND)
                    .chain(0..MATCHING_ROUNDS)
                    .try_for_each(|round| {
                        self.simulation
                            .clearing()
                            .run_market(
                                MarketTurn::standard(
                                    Market::Labor,
                                    phase,
                                    trace,
                                    MatchingRound::new(round),
                                ),
                                &mut evidence,
                            )
                            .map(|_| ())
                    })?;
                self.simulation.clearing().market_result(&mut evidence)
            }
            Phase::WorkPayment => {
                self.simulation.clearing().run_market(
                    MarketTurn::standard(Market::Payroll, phase, trace, MatchingRound::LAST),
                    &mut evidence,
                )?;
                self.local(phase)?;
                self.simulation.clearing().market_result(&mut evidence)
            }
            Phase::ProvisionPurchase => {
                ProvisionMarket::provision(self.simulation, trace, &mut evidence)
            }
            Phase::AccountsDecisions => {
                self.local(phase)?;
                self.simulation
                    .runtimes
                    .ownership
                    .distribute(self.simulation.gpu(), &self.simulation.economy.control);
                self.simulation.faults().check()
            }
            Phase::Audit => self.audit_day(),
            _ => self.local(phase),
        }?;
        self.simulation.runtimes.demography.after(
            self.simulation.gpu(),
            &self.simulation.economy.control,
            phase,
            self.simulation.clock.day,
        )?;
        if matches!(
            phase,
            Phase::Opening | Phase::Observation | Phase::Proposal | Phase::PhysicalClose
        ) {
            if let Some(research) = &self.simulation.runtimes.research {
                research.enqueue_phase(
                    &self.simulation.device,
                    &self.simulation.economy.state,
                    &self.simulation.economy.control,
                    phase,
                    PhaseSlot::After,
                    self.simulation.clock.kernel_day()?,
                )?;
            }
            if checks == PhaseChecks::Immediate {
                self.simulation.faults().check()?;
            }
        }
        Ok(evidence)
    }

    fn finance_phase(
        &mut self,
        phase: Phase,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        if let Some(finance) = &self.simulation.runtimes.finance {
            match phase {
                Phase::Opening | Phase::Proposal => {
                    let stage = match phase {
                        Phase::Opening => finance::FinanceStage::Opening,
                        _ => finance::FinanceStage::Lending,
                    };
                    evidence.events += finance.phase(
                        &self.simulation.device,
                        &self.simulation.economy.state,
                        self.simulation.clock.kernel_day()?,
                        stage,
                    )?;
                    if let Trace::Record = trace {
                        let decisions = finance.decisions(&self.simulation.device)?;
                        evidence.decisions.extend(decisions);
                    }
                }
                Phase::ProvisionPurchase => {
                    let grants =
                        finance.support(&self.simulation.device, &self.simulation.economy.state)?;
                    evidence.events += grants;
                    if let Trace::Record = trace {
                        evidence.decisions.extend(std::iter::repeat_n(
                            bad_econ_domain::ledger::Decision::Accepted,
                            grants,
                        ));
                    }
                }
                _ => (),
            }
        }
        Ok(())
    }

    fn audit_day(&mut self) -> Result<()> {
        self.simulation
            .railways(economy::transport::railway::RailStage::Close);
        if let Some(research) = &self.simulation.runtimes.research {
            research.enqueue_phase(
                &self.simulation.device,
                &self.simulation.economy.state,
                &self.simulation.economy.control,
                Phase::Audit,
                PhaseSlot::After,
                self.simulation.clock.kernel_day()?,
            )?;
        }
        self.simulation.snapshot = self
            .simulation
            .observer()
            .observe_with_control(economy::accounting::audit::RingValidation::Occupied)?;
        self.simulation.clock.day = add(self.simulation.clock.day, 1)?;
        self.simulation.snapshot.day = self.simulation.clock.day;
        self.simulation.snapshot.weather =
            self.simulation.scenario.weather(self.simulation.clock.day);
        self.simulation.enterprises().commit_enterprises()?;
        Ok(())
    }

    fn local(&mut self, phase: Phase) -> Result<()> {
        let parameters = self.simulation.markets().phase_parameters(
            phase,
            Market::Labor,
            self.simulation.metadata.actors.len(),
        )?;
        LocalStep::plan(phase)
            .iter()
            .try_for_each(|&step| self.local_step(step, phase, &parameters))
    }

    fn local_step(
        &mut self,
        step: LocalStep,
        phase: Phase,
        parameters: &economy::parameters::EconomyParameters,
    ) -> Result<()> {
        match step {
            LocalStep::FreightQuotes => self.simulation.refresh_freight_quotes(),
            LocalStep::InputQuotes => {
                let quotes = (self.simulation.economy.config.actors
                    - self.simulation.economy.config.first_firm)
                    as usize
                    * REPLACEMENT_QUOTES;
                let (stage, threads) = match self.simulation.device.capabilities.plane_width() {
                    PlaneWidth::Fixed(32) => (
                        EconomyStage::InputQuotePlanes,
                        quotes * SEARCH_PLANE as usize,
                    ),
                    _ => (EconomyStage::InputQuotes, quotes),
                };
                self.simulation.markets().run_stage(
                    stage,
                    threads,
                    parameters,
                    &self.simulation.market.work.scratch,
                );
                self.simulation.markets().run_stage(
                    EconomyStage::ApplyInputQuotes,
                    quotes,
                    parameters,
                    &self.simulation.market.work.scratch,
                );
            }
            LocalStep::ClearFeedback => self.simulation.feedback().feedback_operation(
                EconomyStage::ClearFeedback,
                match self.simulation.economy.config.store_network {
                    StoreNetwork::Separate => {
                        feedback::fixed_words(self.simulation.metadata.actors.len())
                    }
                    StoreNetwork::Combined => {
                        CONTROL_WORDS + self.simulation.metadata.actors.len() * TICK_WORDS
                    }
                },
                parameters,
            ),
            LocalStep::Economy => self.simulation.markets().run_stage(
                EconomyStage::Local,
                self.simulation.metadata.actors.len(),
                parameters,
                &self.simulation.market.work.proposals,
            ),
            LocalStep::FirmRent => {
                if self.simulation.scenario.config().rent.is_some() {
                    self.simulation.markets().run_stage(
                        EconomyStage::FirmRent,
                        self.simulation.metadata.actors.len(),
                        parameters,
                        &self.simulation.market.work.proposals,
                    )
                }
            }
            LocalStep::RailInfrastructure => self
                .simulation
                .railways(economy::transport::railway::RailStage::Infrastructure),
            LocalStep::Property => {
                economy::property::launch(
                    self.simulation.gpu(),
                    &self.simulation.economy.spatial,
                    &self.simulation.economy.control,
                    phase,
                );
                economy::property::landlords::launch(
                    self.simulation.gpu(),
                    &self.simulation.economy.control,
                    phase,
                );
            }
        }
        Ok(())
    }

    pub(crate) fn advance(&mut self) -> Result<()> {
        self.simulation.status.operational()?;
        match self.simulation.clock.next_phase {
            Phase::Opening => Ok(()),
            _ => Err(anyhow!(
                "finish the current diagnostic day before advancing"
            )),
        }?;
        let previous_execution = self.simulation.modes.freight_execution;
        self.simulation.modes.freight_execution = FreightExecution::Buffered;
        let result = self.with_replay(Self::run_day);
        self.simulation.modes.freight_execution = previous_execution;
        result
    }

    fn with_replay<T>(&mut self, mut attempt: impl FnMut(&mut Self) -> Result<T>) -> Result<T> {
        let previous_status = self.simulation.status.clone();
        let mut result = attempt(self);
        while let Some(replay) = result.as_ref().err().and_then(DayReplay::from_error) {
            match replay {
                DayReplay::Freight(records) => freight::reserve_claims_for_replay(
                    &self.simulation.device,
                    &mut self.simulation.economy.config,
                    records,
                ),
                DayReplay::StapleObservations => self.grow_staple_observations(),
            }
            .inspect_err(|error| {
                self.simulation.status = RuntimeState::Fault {
                    last_audited_day: self.simulation.clock.audited_day,
                    message: error.to_string(),
                };
            })?;
            self.simulation.status = previous_status.clone();
            result = attempt(self);
        }
        result
    }

    fn grow_staple_observations(&mut self) -> Result<()> {
        let actors = self.simulation.metadata.actors.len();
        let fixed = feedback::fixed_words(actors) + actors + 1;
        let current = self.simulation.market.work.feedback.meta.num_elements();
        let words = current
            .checked_add(current - fixed)
            .filter(|&words| words <= u32::MAX as usize)
            .context("seller demand observation address space exhausted")?;
        self.simulation
            .device
            .admit("seller demand observations", (words * WORD_BYTES) as u64)?;
        self.simulation.market.work.feedback = self.simulation.device.empty(words);
        Ok(())
    }

    fn run_day(&mut self) -> Result<()> {
        self.simulation.timings.clear();
        let checks = match (
            &self.simulation.runtimes.finance,
            self.simulation.modes.freight_execution,
        ) {
            (None, FreightExecution::Buffered) => PhaseChecks::Batched,
            _ => PhaseChecks::Immediate,
        };
        Phase::ALL.into_iter().try_for_each(|phase| -> Result<()> {
            let start = Instant::now();
            let evidence = self.advance_phase(phase, Trace::Discard, checks)?;
            self.simulation.timings.push(PhaseTiming {
                phase,
                milliseconds: start.elapsed().as_secs_f64() * MILLISECONDS_PER_SECOND,
                events: evidence.events,
                frontier_depth: evidence.frontier_depth,
            });
            Ok(())
        })
    }

    pub(crate) fn command(&mut self, command: SimulationCommand) -> Result<()> {
        match command {
            SimulationCommand::Pause => {
                match self.simulation.status {
                    RuntimeState::Fault { .. } => (),
                    _ => self.simulation.status = RuntimeState::Paused,
                };
                Ok(())
            }
            SimulationCommand::Resume => {
                self.simulation.status.operational()?;
                self.simulation.status = RuntimeState::Running;
                Ok(())
            }
            SimulationCommand::AdvanceDay => {
                self.advance()?;
                self.simulation.status = RuntimeState::Paused;
                Ok(())
            }
            SimulationCommand::Reset(scenario) => {
                let initial = scenario.initial()?;
                self.simulation.replace(*scenario, initial)
            }
            SimulationCommand::Restore(checkpoint) => {
                let restored = checkpoint.restore()?;
                self.simulation.replace(restored.scenario, restored.state)
            }
        }
    }
}
