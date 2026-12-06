use crate::runtime::ProfileChannel;
use crate::simulation::capabilities::{Backend, PlaneWidth};
use crate::simulation::{
    CopyDirection, Simulation, Trace,
    economy::{
        self, EconomyStage,
        market::staple_feedback,
        phases::production_profile::ProducerPlanRecord,
        policy::{self, MATCHING_ROUNDS},
    },
    finance,
    market::FreightExecution,
    registry::RegistryAudit,
    settlement,
    storage::{
        flags::{self, CONTROL_WORDS, FaultFlags},
        layout::*,
    },
};
use crate::{
    arithmetic::add,
    domain::*,
    runtime::{PhaseTiming, RuntimeState, SimulationCommand},
};
use anyhow::{Context, Result, anyhow};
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
    BakeryReport,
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
            Phase::PhysicalClose => &[Self::Economy, Self::BakeryReport, Self::Property],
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
pub(in crate::simulation) struct ClaimCapacityDemand {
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
pub(in crate::simulation) struct StapleCapacityDemand;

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

impl Simulation {
    pub(in crate::simulation) fn clear_control(&self) {
        self.device.clear(&self.economy.control);
    }

    pub(in crate::simulation) fn fault_check(&mut self) -> Result<()> {
        let faults =
            self.device
                .read_range(&self.economy.control, flags::FAULT_WORD, flags::FAULT_KINDS)?;
        self.fault_result(FaultFlags::gather(&faults)?)
    }
    pub(in crate::simulation) fn fault_result(&mut self, faults: FaultFlags) -> Result<()> {
        let mut faults = faults;
        let capacity = faults.contains(FaultFlags::CLAIM_CAPACITY);
        faults.remove(FaultFlags::CLAIM_CAPACITY);
        faults.into_result()?;
        capacity
            .then(|| -> Result<()> {
                let words = self.device.read_range(
                    &self.economy.control,
                    flags::CLAIM_CAPACITY_LOW_WORD,
                    2,
                )?;
                let records =
                    std::num::NonZeroU64::new(u64::from(words[0]) | (u64::from(words[1]) << 32))
                        .context("freight capacity demand is empty")?;
                Err(ClaimCapacityDemand { records }.into())
            })
            .unwrap_or(Ok(()))
    }

    pub fn phase(&mut self, phase: Phase, trace: Trace) -> Result<PhaseEvidence> {
        self.advance_phase(phase, trace, PhaseChecks::Immediate)
    }

    fn advance_phase(
        &mut self,
        phase: Phase,
        trace: Trace,
        checks: PhaseChecks,
    ) -> Result<PhaseEvidence> {
        self.status.operational()?;
        self.clock.expect(phase)?;
        let previous = (phase == Phase::Audit).then(|| self.snapshot.clone());
        self.status = RuntimeState::Advancing(phase);
        let result = self
            .device
            .reclaim_memory(0)
            .and_then(|_| self.execute_phase(phase, trace, checks))
            .and_then(|evidence| {
                self.device
                    .admit(format_args!("simulation memory during {phase:?}"), 0)?;
                Ok(evidence)
            });
        match result {
            Ok(evidence) => {
                if let Phase::Audit = phase {
                    self.copy_audited(CopyDirection::Save)?;
                    self.status = RuntimeState::Running;
                }
                self.clock.complete(phase);
                Ok(evidence)
            }
            Err(error) => {
                self.clock.rewind();
                if let Some(snapshot) = previous {
                    self.snapshot = snapshot;
                }
                self.status = RuntimeState::Fault {
                    last_audited_day: self.clock.audited_day,
                    message: error.to_string(),
                };
                self.copy_audited(CopyDirection::Restore)?;
                Err(error)
            }
        }
    }
    fn execute_phase(
        &mut self,
        phase: Phase,
        trace: Trace,
        checks: PhaseChecks,
    ) -> Result<PhaseEvidence> {
        self.economy.config.heating_per_person =
            crate::domain::calendar::Weather::on_day(self.clock.day).heating_units_per_person;
        economy::market::construction::refresh(self.gpu());
        self.runtimes
            .demography
            .before(self.gpu(), phase, self.clock.day)?;
        if let Phase::Observation = phase {
            self.runtimes.management.assign(
                &self.device,
                &self.economy.state,
                &self.economy.config,
                self.clock.day as u32,
            );
        }
        let mut evidence = PhaseEvidence::default();
        if checks.carries_faults(phase) {
            self.device.clear_except_fault(&self.economy.control);
        } else {
            self.clear_control();
        }
        if let Some(research) = &self.runtimes.research {
            research.enqueue_before_phase(
                &self.device,
                &self.economy.state,
                &self.economy.control,
                phase,
                self.clock.day,
            )?;
        }
        self.finance_phase(phase, trace, &mut evidence)?;
        match phase {
            Phase::Commitment => {
                std::iter::once(policy::RETAINED_LABOR_ROUND)
                    .chain(0..MATCHING_ROUNDS)
                    .try_for_each(|round| {
                        self.clock.matching_round = round;
                        self.run_market(Market::Labor, phase, trace, &mut evidence)
                            .map(|_| ())
                    })?;
                self.market_result(&mut evidence)
            }
            Phase::WorkPayment => {
                self.run_market(Market::Payroll, phase, trace, &mut evidence)?;
                self.local(phase)?;
                self.market_result(&mut evidence)
            }
            Phase::ProvisionPurchase => self.provision(trace, &mut evidence),
            Phase::AccountsDecisions => {
                self.local(phase)?;
                match &self.runtimes.ownership {
                    Some(ownership) => {
                        ownership.distribute(self.gpu(), &self.economy.control);
                        self.fault_check()
                    }
                    None => {
                        self.fault_check()?;
                        self.run_market(Market::Distribution, phase, trace, &mut evidence)?;
                        self.market_result(&mut evidence)
                    }
                }
            }
            Phase::Audit => self.audit_day(),
            _ => self.local(phase),
        }?;
        if phase == Phase::PhysicalClose {
            self.profile_staple_household_nutrition()?;
        }
        self.runtimes
            .demography
            .after(self.gpu(), phase, self.clock.day)?;
        if matches!(
            phase,
            Phase::Opening | Phase::Observation | Phase::Proposal | Phase::PhysicalClose
        ) {
            if let Some(research) = &self.runtimes.research {
                research.enqueue_phase(
                    &self.device,
                    &self.economy.state,
                    &self.economy.control,
                    phase,
                    self.clock.day,
                )?;
            }
            if checks == PhaseChecks::Immediate {
                self.fault_check()?;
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
        if let Some(finance) = &self.runtimes.finance {
            match phase {
                Phase::Opening | Phase::Proposal => {
                    let stage = match phase {
                        Phase::Opening => finance::FinanceStage::Opening,
                        _ => finance::FinanceStage::Lending,
                    };
                    finance.phase(
                        &self.device,
                        &self.economy.state,
                        self.clock.day as u32,
                        stage,
                    )?;
                    evidence.events += finance.last_event_count();
                    if let Trace::Record = trace {
                        let decisions = finance.decisions(&self.device)?;
                        evidence.decisions.extend(decisions);
                    }
                }
                Phase::ProvisionPurchase => {
                    finance.support(&self.device, &self.economy.state)?;
                    evidence.events += finance.last_event_count();
                    if let Trace::Record = trace {
                        evidence.decisions.extend(finance.support_decisions());
                    }
                }
                _ => (),
            }
        }
        Ok(())
    }

    fn audit_day(&mut self) -> Result<()> {
        let timer = self.stage_timer(ProfileChannel::Stages);
        self.railways(economy::transport::railway::RailStage::Close);
        if let Some(research) = &self.runtimes.research {
            research.enqueue_phase(
                &self.device,
                &self.economy.state,
                &self.economy.control,
                Phase::Audit,
                self.clock.day,
            )?;
        }
        let previous_output = self.snapshot.produced;
        self.snapshot =
            self.observe_with_control(economy::accounting::audit::RingValidation::Occupied)?;
        timer.report(format_args!(
            "AUDIT {} InitialObservation",
            self.clock.day + 1
        ));
        if self.profiling(ProfileChannel::Commercial) {
            for good in crate::domain::Good::ALL {
                let i = good as usize - 1;
                let produced = self.snapshot.produced[i]
                    .checked_sub(previous_output[i])
                    .ok_or_else(|| anyhow::anyhow!("cumulative output decreased for {good:?}"))?;
                eprintln!(
                    "OUTPUT day={} good={good:?} produced={produced} reference_price={}",
                    self.clock.day + 1,
                    self.scenario.initial_price(good)
                );
            }
        }
        self.report_staple_supply()?;
        self.clock.day = add(self.clock.day, 1)?;
        self.snapshot.day = self.clock.day;
        self.snapshot.weather = self.scenario.weather(self.clock.day);
        self.commit_enterprises(RegistryAudit::Validated)?;
        Ok(())
    }

    fn local(&mut self, phase: Phase) -> Result<()> {
        let parameters = self.parameters(phase, Market::Labor, 0, self.metadata.actors.len())?;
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
            LocalStep::FreightQuotes => self.refresh_freight_quotes(),
            LocalStep::InputQuotes => {
                let quotes = (self.economy.config.actors - self.economy.config.first_firm) as usize
                    * economy::REPLACEMENT_QUOTES;
                let (stage, threads) = match self.device.capabilities.plane_width() {
                    PlaneWidth::Fixed(32) => (
                        EconomyStage::InputQuotePlanes,
                        quotes * economy::SEARCH_PLANE as usize,
                    ),
                    _ => (EconomyStage::InputQuotes, quotes),
                };
                self.run_stage(stage, threads, parameters, &self.market.work.scratch);
                self.run_stage(
                    EconomyStage::ApplyInputQuotes,
                    quotes,
                    parameters,
                    &self.market.work.scratch,
                );
            }
            LocalStep::ClearFeedback => self.feedback_operation(
                EconomyStage::ClearFeedback,
                match self.economy.config.separate_stores {
                    economy::configuration::Feature::Enabled => {
                        staple_feedback::fixed_words(self.metadata.actors.len())
                    }
                    economy::configuration::Feature::Disabled => {
                        CONTROL_WORDS + self.metadata.actors.len() * TICK_WORDS
                    }
                },
                parameters,
            ),
            LocalStep::Economy => {
                let mut local = *parameters;
                let firms = (self.economy.config.actors - self.economy.config.first_firm) as usize;
                let loss = (phase == Phase::Proposal
                    && firms > 0
                    && (self.profiling(ProfileChannel::Commercial)
                        || self.profiling(ProfileChannel::StapleProduction)))
                .then(|| self.device.empty(ProducerPlanRecord::WORDS * firms));
                if loss.is_some() {
                    local.commercial_metrics = economy::configuration::Feature::Enabled;
                }
                self.run_stage(
                    EconomyStage::Local,
                    self.metadata.actors.len(),
                    &local,
                    loss.as_ref().unwrap_or(&self.market.work.proposals),
                );
                loss.map(|loss| self.report_producer_plans(&loss))
                    .transpose()?;
            }
            LocalStep::BakeryReport => self.report_bakery_production()?,
            LocalStep::FirmRent => match self.scenario.config().rent {
                Some(_) => self.run_stage(
                    EconomyStage::FirmRent,
                    self.metadata.actors.len(),
                    parameters,
                    &self.market.work.proposals,
                ),
                None => (),
            },
            LocalStep::RailInfrastructure => {
                self.railways(economy::transport::railway::RailStage::Infrastructure)
            }
            LocalStep::Property => {
                economy::property::launch(
                    self.gpu(),
                    &self.economy.spatial,
                    &self.economy.control,
                    phase,
                );
                economy::property::landlords::launch(self.gpu(), &self.economy.control, phase);
            }
        }
        Ok(())
    }
    pub(in crate::simulation) fn refresh_freight_quotes(&self) {
        use economy::transport::railway::RailStage;
        self.railways(RailStage::Access);
        self.railways(RailStage::Routes);
        self.railways(RailStage::Quotes);
    }

    pub(in crate::simulation) fn railways(&self, stage: economy::transport::railway::RailStage) {
        let timer = self.stage_timer(ProfileChannel::Stages);
        economy::transport::railway::launch(self.gpu(), &self.economy.control, stage);
        timer
            .synced(&self.device)
            .expect("railway profiling synchronization")
            .report(format_args!("RAILWAY {stage:?}"));
    }

    pub fn advance(&mut self) -> Result<()> {
        self.status.operational()?;
        match self.clock.next_phase {
            Phase::Opening => Ok(()),
            _ => Err(anyhow!(
                "finish the current diagnostic day before advancing"
            )),
        }?;
        let previous_execution = self.modes.freight_execution;
        self.modes.freight_execution = match self.device.capabilities.backend {
            Backend::Wgpu | Backend::Metal => FreightExecution::Buffered,
            Backend::Other => FreightExecution::Synchronous,
        };
        let result = self.advance_with_replay();
        self.modes.freight_execution = previous_execution;
        result
    }

    fn advance_with_replay(&mut self) -> Result<()> {
        let previous_status = self.status.clone();
        let mut result = self.run_day();
        while let Some(replay) = result.as_ref().err().and_then(DayReplay::from_error) {
            match replay {
                DayReplay::Freight(records) => settlement::reserve_claims_for_replay(
                    &self.device,
                    &mut self.economy.config,
                    records,
                ),
                DayReplay::StapleObservations => self.grow_staple_observations(),
            }
            .inspect_err(|error| {
                self.status = RuntimeState::Fault {
                    last_audited_day: self.clock.audited_day,
                    message: error.to_string(),
                };
            })?;
            self.status = previous_status.clone();
            result = self.run_day();
        }
        result
    }

    fn grow_staple_observations(&mut self) -> Result<()> {
        let actors = self.metadata.actors.len();
        let fixed = staple_feedback::fixed_words(actors) + actors + 1;
        let current = self.market.work.feedback.meta.num_elements();
        let words = current
            .checked_add(current - fixed)
            .filter(|&words| words <= u32::MAX as usize)
            .context("seller demand observation address space exhausted")?;
        self.device
            .admit("seller demand observations", (words * WORD_BYTES) as u64)?;
        self.market.work.feedback = self.device.empty(words);
        Ok(())
    }

    fn run_day(&mut self) -> Result<()> {
        self.timings.clear();
        let day = self.clock.day + 1;
        let profile_hashes = self.profiling(ProfileChannel::PhaseHashes);
        let mut phase_hashes = Vec::new();
        let checks = match (
            &self.runtimes.finance,
            self.modes.freight_execution,
            self.modes.market_execution,
        ) {
            (
                None,
                FreightExecution::Buffered,
                crate::simulation::market::MarketExecution::Grouped,
            ) => PhaseChecks::Batched,
            _ => PhaseChecks::Immediate,
        };
        Phase::ALL.into_iter().try_for_each(|phase| -> Result<()> {
            let start = Instant::now();
            let evidence = self.advance_phase(phase, Trace::Discard, checks)?;
            self.timings.push(PhaseTiming {
                phase,
                milliseconds: start.elapsed().as_secs_f64() * MILLISECONDS_PER_SECOND,
                events: evidence.events,
                frontier_depth: evidence.frontier_depth,
            });
            if profile_hashes {
                phase_hashes.push((phase, self.download()?.digest()));
            }
            Ok(())
        })?;
        for (phase, hash) in phase_hashes {
            eprintln!("PHASE_HASH day={day} phase={phase:?} hash={hash}");
        }
        Ok(())
    }

    pub fn command(&mut self, command: SimulationCommand) -> Result<()> {
        match command {
            SimulationCommand::Pause => {
                match self.status {
                    RuntimeState::Fault { .. } => (),
                    _ => self.status = RuntimeState::Paused,
                };
                Ok(())
            }
            SimulationCommand::Resume => {
                self.status.operational()?;
                self.status = RuntimeState::Running;
                Ok(())
            }
            SimulationCommand::AdvanceDay => {
                self.advance()?;
                self.status = RuntimeState::Paused;
                Ok(())
            }
            SimulationCommand::Reset(scenario) => {
                let initial = scenario.initial()?;
                self.replace(*scenario, initial)
            }
            SimulationCommand::Restore(checkpoint) => {
                let restored = checkpoint.restore()?;
                self.replace(restored.scenario, restored.state)
            }
        }
    }
}
