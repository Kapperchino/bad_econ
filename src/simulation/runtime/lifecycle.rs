use crate::simulation::{
    CopyDirection, Simulation, Trace,
    economy::{
        self, EconomyStage,
        market::staple_feedback,
        phases::production_profile::{PRODUCTION_PROFILE, ProducerPlanRecord},
        policy::{self, MATCHING_ROUNDS},
    },
    finance,
    market::FreightExecution,
    profiling_day,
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
        self.device.clear(&self.control);
    }

    pub(in crate::simulation) fn fault_check(&mut self) -> Result<()> {
        let faults = self
            .device
            .read_range(&self.control, flags::FAULT_WORD, 1)?;
        self.readback_bytes += WORD_BYTES as u64;
        self.fault_result(faults[0])
    }
    pub(in crate::simulation) fn fault_result(&mut self, bits: u32) -> Result<()> {
        let mut faults = FaultFlags::new(bits)?;
        let capacity = faults.contains(FaultFlags::CLAIM_CAPACITY);
        faults.remove(FaultFlags::CLAIM_CAPACITY);
        faults.into_result()?;
        match capacity {
            true => {
                let words =
                    self.device
                        .read_range(&self.control, flags::CLAIM_CAPACITY_LOW_WORD, 2)?;
                self.readback_bytes += (2 * WORD_BYTES) as u64;
                let records =
                    std::num::NonZeroU64::new(u64::from(words[0]) | (u64::from(words[1]) << 32))
                        .context("freight capacity demand is empty")?;
                Err(ClaimCapacityDemand { records }.into())
            }
            false => Ok(()),
        }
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
        match (&self.status, self.next_phase == phase) {
            (RuntimeState::Fault { .. }, _) => {
                Err(anyhow!("reset or restore the faulted simulation"))
            }
            (_, false) => Err(anyhow!(
                "expected {:?}, received {phase:?}",
                self.next_phase
            )),
            (_, true) => Ok(()),
        }?;
        let previous = (phase == Phase::Audit).then(|| self.snapshot.clone());
        self.status = RuntimeState::Advancing(phase);
        let result = self
            .device
            .reclaim_memory(0)
            .and_then(|_| self.execute_phase(phase, trace, checks))
            .and_then(|evidence| {
                let memory = self.device.reclaim_memory(0)?;
                match memory.bytes_reserved <= self.device.memory_budget.bytes() {
                    true => Ok(evidence),
                    false => Err(anyhow!(
                        "simulation memory exceeded the device memory budget of {} bytes during {phase:?}: {} active, {} reserved",
                        self.device.memory_budget.bytes(),
                        memory.bytes_in_use,
                        memory.bytes_reserved
                    )),
                }
            });
        match result {
            Ok(evidence) => {
                if let Phase::Audit = phase {
                    self.copy_audited(CopyDirection::Save)?;
                    self.audited_day = self.day;
                    self.status = RuntimeState::Running;
                }
                self.next_phase = phase.next();
                Ok(evidence)
            }
            Err(error) => {
                self.day = self.audited_day;
                if let Some(snapshot) = previous {
                    self.snapshot = snapshot;
                }
                self.next_phase = Phase::Opening;
                self.status = RuntimeState::Fault {
                    last_audited_day: self.audited_day,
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
        self.config.heating_per_person =
            crate::domain::calendar::Weather::on_day(self.day).heating_units_per_person;
        economy::market::construction::refresh(self.gpu());
        self.demography.before(self.gpu(), phase, self.day)?;
        if let Phase::Observation = phase {
            self.management
                .assign(&self.device, &self.state, &self.config, self.day as u32);
        }
        let mut evidence = PhaseEvidence::default();
        if checks.carries_faults(phase) {
            self.device.clear_except_fault(&self.control);
        } else {
            self.clear_control();
        }
        if let Some(research) = &self.research {
            research.enqueue_before_phase(
                &self.device,
                &self.state,
                &self.control,
                phase,
                self.day,
            )?;
        }
        self.finance_phase(phase, trace, &mut evidence)?;
        match phase {
            Phase::Commitment => {
                std::iter::once(policy::RETAINED_LABOR_ROUND)
                    .chain(0..MATCHING_ROUNDS)
                    .try_for_each(|round| {
                        self.matching_round = round;
                        self.market(Market::Labor, phase, trace, &mut evidence)
                            .map(|_| ())
                    })?;
                self.market_result(&mut evidence)
            }
            Phase::WorkPayment => {
                self.market(Market::Payroll, phase, trace, &mut evidence)?;
                self.local(phase)?;
                self.market_result(&mut evidence)
            }
            Phase::ProvisionPurchase => self.provision(trace, &mut evidence),
            Phase::AccountsDecisions => {
                self.local(phase)?;
                match &self.ownership {
                    Some(ownership) => {
                        ownership.distribute(self.gpu(), &self.control);
                        self.fault_check()
                    }
                    None => {
                        self.fault_check()?;
                        self.market(Market::Distribution, phase, trace, &mut evidence)?;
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
        self.demography.after(self.gpu(), phase, self.day)?;
        if matches!(
            phase,
            Phase::Opening | Phase::Observation | Phase::Proposal | Phase::PhysicalClose
        ) {
            if let Some(research) = &self.research {
                research.enqueue_phase(
                    &self.device,
                    &self.state,
                    &self.control,
                    phase,
                    self.day,
                )?;
            }
            if checks == PhaseChecks::Immediate {
                self.fault_check()?;
            }
        }
        self.account_research_readbacks();
        Ok(evidence)
    }

    fn finance_phase(
        &mut self,
        phase: Phase,
        trace: Trace,
        evidence: &mut PhaseEvidence,
    ) -> Result<()> {
        if let Some(finance) = &self.finance {
            match phase {
                Phase::Opening | Phase::Proposal => {
                    let stage = match phase {
                        Phase::Opening => finance::FinanceStage::Opening,
                        _ => finance::FinanceStage::Lending,
                    };
                    finance.phase(&self.device, &self.state, self.day as u32, stage)?;
                    self.readback_bytes += finance.phase_readback_bytes();
                    evidence.events += finance.last_event_count();
                    if let Trace::Record = trace {
                        let decisions = finance.decisions(&self.device)?;
                        evidence.decisions.extend(decisions);
                        self.readback_bytes += finance.decision_readback_bytes();
                    }
                }
                Phase::ProvisionPurchase => {
                    finance.support(&self.device, &self.state)?;
                    self.readback_bytes += finance.support_readback_bytes();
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
        let started = Instant::now();
        self.railways(economy::transport::railway::RailStage::Close);
        if let Some(research) = &self.research {
            research.enqueue_phase(
                &self.device,
                &self.state,
                &self.control,
                Phase::Audit,
                self.day,
            )?;
        }
        let previous_output = self.snapshot.produced;
        self.snapshot =
            self.observe_with_control(economy::accounting::audit::RingValidation::Occupied)?;
        if profiling_day(self.day + 1) && std::env::var_os("BAD_ECON_PROFILE_STAGES").is_some() {
            eprintln!(
                "AUDIT {} InitialObservation {:.3}",
                self.day + 1,
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
        if self.market_profiling("BAD_ECON_PROFILE_COMMERCIAL") {
            for good in crate::domain::Good::ALL {
                let i = good as usize - 1;
                let produced = self.snapshot.produced[i]
                    .checked_sub(previous_output[i])
                    .ok_or_else(|| anyhow::anyhow!("cumulative output decreased for {good:?}"))?;
                eprintln!(
                    "OUTPUT day={} good={good:?} produced={produced} reference_price={}",
                    self.day + 1,
                    self.scenario.initial_price(good)
                );
            }
        }
        self.report_staple_supply()?;
        self.day = add(self.day, 1)?;
        self.snapshot.day = self.day;
        self.snapshot.weather = self.scenario.weather(self.day);
        self.commit_enterprises(RegistryAudit::Validated)?;
        Ok(())
    }

    fn local(&mut self, phase: Phase) -> Result<()> {
        let parameters = self.parameters(phase, Market::Labor, 0, self.metadata.actors.len())?;
        if let Phase::Proposal = phase {
            self.refresh_freight_quotes();
        }
        if matches!(phase, Phase::Proposal | Phase::AccountsDecisions) {
            let quotes = (self.config.actors - self.config.first_firm) as usize
                * economy::REPLACEMENT_QUOTES;
            let hardware = &self.device.client.properties().hardware;
            let (stage, threads) = match (hardware.plane_size_min, hardware.plane_size_max) {
                (32, 32) => (
                    EconomyStage::InputQuotePlanes,
                    quotes * economy::SEARCH_PLANE as usize,
                ),
                _ => (EconomyStage::InputQuotes, quotes),
            };
            self.economy(stage, threads, &parameters, &self.work.scratch);
            self.economy(
                EconomyStage::ApplyInputQuotes,
                quotes,
                &parameters,
                &self.work.scratch,
            );
        }
        if let Phase::Opening = phase {
            self.feedback_operation(
                EconomyStage::ClearFeedback,
                match self.config.separate_stores {
                    economy::configuration::Feature::Enabled => {
                        staple_feedback::fixed_words(self.metadata.actors.len())
                    }
                    economy::configuration::Feature::Disabled => {
                        CONTROL_WORDS + self.metadata.actors.len() * TICK_WORDS
                    }
                },
                &parameters,
            );
        }
        let mut local = parameters;
        let firms = (self.config.actors - self.config.first_firm) as usize;
        let loss = (phase == Phase::Proposal
            && firms > 0
            && (self.market_profiling("BAD_ECON_PROFILE_COMMERCIAL")
                || self.market_profiling(PRODUCTION_PROFILE)))
        .then(|| self.device.empty(ProducerPlanRecord::WORDS * firms));
        if loss.is_some() {
            local.commercial_metrics = economy::configuration::Feature::Enabled;
        }
        self.economy(
            EconomyStage::Local,
            self.metadata.actors.len(),
            &local,
            loss.as_ref().unwrap_or(&self.work.proposals),
        );
        if let Some(loss) = loss {
            self.report_producer_plans(&loss)?;
        }
        if let Phase::PhysicalClose = phase {
            self.report_bakery_production()?;
        }
        if let (Phase::WorkPayment, Some(_)) = (phase, self.scenario.config().rent) {
            self.economy(
                EconomyStage::FirmRent,
                self.metadata.actors.len(),
                &parameters,
                &self.work.proposals,
            );
        }
        if phase == Phase::WorkPayment {
            self.railways(economy::transport::railway::RailStage::Infrastructure);
        }
        economy::property::launch(self.gpu(), &self.spatial, &self.control, phase);
        economy::property::landlords::launch(self.gpu(), &self.control, phase);
        Ok(())
    }
    pub(in crate::simulation) fn refresh_freight_quotes(&self) {
        use economy::transport::railway::RailStage;
        self.railways(RailStage::Access);
        self.railways(RailStage::Routes);
        self.railways(RailStage::Quotes);
    }

    pub(in crate::simulation) fn railways(&self, stage: economy::transport::railway::RailStage) {
        let started = Instant::now();
        economy::transport::railway::launch(self.gpu(), &self.control, stage);
        if profiling_day(self.day + 1) && std::env::var_os("BAD_ECON_PROFILE_STAGES").is_some() {
            self.device
                .sync()
                .expect("railway profiling synchronization");
            eprintln!(
                "RAILWAY {stage:?} {:.3}",
                started.elapsed().as_secs_f64() * 1000.0
            );
        }
    }

    pub fn advance(&mut self) -> Result<()> {
        match (&self.status, self.next_phase) {
            (RuntimeState::Fault { .. }, _) => {
                Err(anyhow!("reset or restore the faulted simulation"))
            }
            (_, Phase::Opening) => Ok(()),
            _ => Err(anyhow!(
                "finish the current diagnostic day before advancing"
            )),
        }?;
        let previous_execution = self.freight_execution;
        self.freight_execution = match self.device.cube {
            cubecl::Device::Wgpu(_) | cubecl::Device::Metal(_) => FreightExecution::Buffered,
            _ => FreightExecution::Synchronous,
        };
        let result = self.advance_with_replay();
        self.freight_execution = previous_execution;
        result
    }

    fn advance_with_replay(&mut self) -> Result<()> {
        let previous_status = self.status.clone();
        let mut result = self.run_day();
        while let Some(replay) = result.as_ref().err().and_then(DayReplay::from_error) {
            match replay {
                DayReplay::Freight(records) => {
                    settlement::reserve_claims_for_replay(&self.device, &mut self.config, records)
                }
                DayReplay::StapleObservations => self.grow_staple_observations(),
            }
            .inspect_err(|error| {
                self.status = RuntimeState::Fault {
                    last_audited_day: self.audited_day,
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
        let current = self.work.feedback.meta.num_elements();
        let words = current
            .checked_add(current - fixed)
            .filter(|&words| words <= u32::MAX as usize)
            .context("seller demand observation address space exhausted")?;
        let bytes = (words * WORD_BYTES) as u64;
        let reserved = self.device.reclaim_memory(bytes)?.bytes_reserved;
        match reserved.saturating_add(bytes) <= self.device.memory_budget.bytes() {
            true => {
                self.work.feedback = self.device.empty(words);
                Ok(())
            }
            false => Err(anyhow!(
                "seller demand observations exceed the device memory budget"
            )),
        }
    }

    fn run_day(&mut self) -> Result<()> {
        self.timings.clear();
        let day = self.day + 1;
        let profile_hashes = self.market_profiling("BAD_ECON_PROFILE_PHASE_HASHES");
        let mut phase_hashes = Vec::new();
        let checks = match (&self.finance, self.freight_execution, self.market_execution) {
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
            SimulationCommand::Resume => match self.status {
                RuntimeState::Fault { .. } => {
                    Err(anyhow!("reset or restore the faulted simulation"))
                }
                _ => {
                    self.status = RuntimeState::Running;
                    Ok(())
                }
            },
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
