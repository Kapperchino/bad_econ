use crate::runtime::{PhaseTiming, RuntimeState, SimulationCommand};
use crate::{Simulation, Trace};
use anyhow::{Context, Result, anyhow};
use bad_econ_compute::storage::layout::*;
use bad_econ_domain::{arithmetic::add, *};
use bad_econ_economy::{
    faults::{ClaimCapacityDemand, StapleCapacityDemand},
    market::feedback,
    recovery::CopyDirection,
    subsystem::{Slot, Step},
    trade::FreightExecution,
    transport::railway::freight,
};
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

pub(crate) struct Lifecycle<'a> {
    simulation: &'a mut Simulation,
}

impl<'a> Lifecycle<'a> {
    pub(crate) fn new(simulation: &'a mut Simulation) -> Self {
        Self { simulation }
    }

    pub(crate) fn phase(&mut self, phase: Phase, trace: Trace) -> Result<PhaseEvidence> {
        self.simulation.status.operational()?;
        self.simulation.world.clock.expect(phase)?;
        self.with_replay(|lifecycle| lifecycle.catch_up(phase, trace))
    }

    fn catch_up(&mut self, phase: Phase, trace: Trace) -> Result<PhaseEvidence> {
        let start = self.simulation.world.clock.next_phase;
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
        self.simulation.world.clock.expect(phase)?;
        let previous = (phase == Phase::Audit).then(|| self.simulation.snapshot.clone());
        self.simulation.status = RuntimeState::Advancing(phase);
        let result = self
            .simulation
            .world
            .device
            .reclaim_memory(0)
            .and_then(|_| self.execute_phase(phase, trace, checks))
            .and_then(|evidence| {
                self.simulation
                    .world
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
                self.simulation.world.clock.complete(phase);
                Ok(evidence)
            }
            Err(error) => {
                self.simulation.world.clock.rewind();
                if let Some(snapshot) = previous {
                    self.simulation.snapshot = snapshot;
                }
                self.simulation.status = RuntimeState::Fault {
                    last_audited_day: self.simulation.world.clock.audited_day,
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
        let mut evidence = PhaseEvidence::default();
        let step = |slot| Step { phase, slot, trace };
        self.run_slot(step(Slot::Prepare), &mut evidence)?;
        if checks.carries_faults(phase) {
            self.simulation
                .world
                .device
                .clear_except_fault(&self.simulation.world.economy.control);
        } else {
            self.simulation.world.faults().clear();
        }
        self.run_slot(step(Slot::Open), &mut evidence)?;
        self.run_slot(step(Slot::Main), &mut evidence)?;
        match phase {
            Phase::AccountsDecisions => self.simulation.world.faults().check(),
            Phase::Audit => self.audit_day(),
            _ => Ok(()),
        }?;
        self.run_slot(step(Slot::Close), &mut evidence)?;
        match (checks, phase) {
            (
                PhaseChecks::Immediate,
                Phase::Opening | Phase::Observation | Phase::Proposal | Phase::PhysicalClose,
            ) => self.simulation.world.faults().check(),
            _ => Ok(()),
        }?;
        Ok(evidence)
    }

    fn run_slot(&mut self, step: Step, evidence: &mut PhaseEvidence) -> Result<()> {
        let Simulation {
            world, subsystems, ..
        } = &mut *self.simulation;
        subsystems
            .each()
            .into_iter()
            .try_for_each(|subsystem| subsystem.step(world, step, evidence))
    }

    fn audit_day(&mut self) -> Result<()> {
        self.simulation.snapshot = self
            .simulation
            .observer()
            .observe_with_control(bad_econ_economy::accounting::audit::RingValidation::Occupied)?;
        self.simulation.world.clock.day = add(self.simulation.world.clock.day, 1)?;
        self.simulation.snapshot.day = self.simulation.world.clock.day;
        self.simulation.snapshot.weather = self
            .simulation
            .world
            .scenario
            .weather(self.simulation.world.clock.day);
        self.simulation.enterprises().commit_enterprises()?;
        Ok(())
    }

    pub(crate) fn advance(&mut self) -> Result<()> {
        self.simulation.status.operational()?;
        match self.simulation.world.clock.next_phase {
            Phase::Opening => Ok(()),
            _ => Err(anyhow!(
                "finish the current diagnostic day before advancing"
            )),
        }?;
        let previous_execution = self.simulation.subsystems.economy.modes.freight_execution;
        self.simulation.subsystems.economy.modes.freight_execution = FreightExecution::Buffered;
        let result = self.with_replay(Self::run_day);
        self.simulation.subsystems.economy.modes.freight_execution = previous_execution;
        result
    }

    fn with_replay<T>(&mut self, mut attempt: impl FnMut(&mut Self) -> Result<T>) -> Result<T> {
        let previous_status = self.simulation.status.clone();
        let mut result = attempt(self);
        while let Some(replay) = result.as_ref().err().and_then(DayReplay::from_error) {
            match replay {
                DayReplay::Freight(records) => freight::reserve_claims_for_replay(
                    &self.simulation.world.device,
                    &mut self.simulation.world.economy.config,
                    records,
                ),
                DayReplay::StapleObservations => self.grow_staple_observations(),
            }
            .inspect_err(|error| {
                self.simulation.status = RuntimeState::Fault {
                    last_audited_day: self.simulation.world.clock.audited_day,
                    message: error.to_string(),
                };
            })?;
            self.simulation.status = previous_status.clone();
            result = attempt(self);
        }
        result
    }

    fn grow_staple_observations(&mut self) -> Result<()> {
        let actors = self.simulation.world.metadata.actors.len();
        let fixed = feedback::fixed_words(actors) + actors + 1;
        let current = self
            .simulation
            .subsystems
            .economy
            .market
            .work
            .feedback
            .meta
            .num_elements();
        let words = current
            .checked_add(current - fixed)
            .filter(|&words| words <= u32::MAX as usize)
            .context("seller demand observation address space exhausted")?;
        self.simulation
            .world
            .device
            .admit("seller demand observations", (words * WORD_BYTES) as u64)?;
        self.simulation.subsystems.economy.market.work.feedback =
            self.simulation.world.device.empty(words);
        Ok(())
    }

    fn run_day(&mut self) -> Result<()> {
        self.simulation.timings.clear();
        let checks = match (
            &self.simulation.subsystems.finance,
            self.simulation.subsystems.economy.modes.freight_execution,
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
