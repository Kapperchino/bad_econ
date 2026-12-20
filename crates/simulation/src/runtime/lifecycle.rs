use crate::runtime::{PhaseTiming, RuntimeState, SimulationCommand, day::DayTurn};
use crate::{Simulation, Trace};
use anyhow::{Result, anyhow};
use bad_econ_domain::*;
use bad_econ_economy::{recovery::CopyDirection, subsystem::phase_name};
use std::time::Instant;

const MILLISECONDS_PER_SECOND: f64 = 1000.0;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PhaseChecks {
    Immediate,
    Batched,
}

impl PhaseChecks {
    pub fn carries_faults(self, phase: Phase) -> bool {
        self == Self::Batched
            && matches!(
                phase,
                Phase::Observation | Phase::Proposal | Phase::Commitment | Phase::AccountsDecisions
            )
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
        self.catch_up(phase, trace)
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
        if let Phase::Opening = phase {
            self.simulation.world.open_session();
        }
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
                    self.simulation.world.close_session();
                    self.simulation.status = RuntimeState::Running;
                }
                self.simulation.world.clock.complete(phase);
                Ok(evidence)
            }
            Err(error) => {
                self.simulation.world.clock.rewind();
                self.simulation.world.reopen_books();
                if let Some(snapshot) = previous {
                    self.simulation.snapshot = snapshot;
                }
                self.record_fault(&error);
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
        self.simulation.turn = DayTurn::new(phase, trace, checks);
        let schedule = self.simulation.schedule.clone();
        schedule.run_phase(phase_name(phase), self.simulation)?;
        Ok(std::mem::take(&mut self.simulation.turn.evidence))
    }

    pub(crate) fn advance(&mut self) -> Result<()> {
        self.simulation.status.operational()?;
        match self.simulation.world.clock.next_phase {
            Phase::Opening => Ok(()),
            _ => Err(anyhow!(
                "finish the current diagnostic day before advancing"
            )),
        }?;
        self.run_day()
    }

    fn record_fault(&mut self, error: &anyhow::Error) {
        self.simulation.status = RuntimeState::Fault {
            last_audited_day: self.simulation.world.clock.audited_day,
            message: error.to_string(),
        };
    }

    fn run_day(&mut self) -> Result<()> {
        self.simulation.timings.clear();
        let checks = match &self.simulation.subsystems.finance {
            None => PhaseChecks::Batched,
            Some(_) => PhaseChecks::Immediate,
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
            SimulationCommand::Enact(legislation) => {
                self.simulation.world.clock.expect(Phase::Opening)?;
                self.simulation.world.enact(legislation);
                Ok(())
            }
        }
    }
}
