use crate::runtime::{
    PhaseTiming, RuntimeState, SimulationCommand,
    day::{DayTurn, admit_memory},
};
use crate::{Simulation, Trace};
use anyhow::{Result, anyhow};
use bad_econ_core::world::Rewound;
use bad_econ_domain::*;
use bad_econ_economy::subsystem::phase_name;
use std::{
    fmt::{self, Display, Formatter},
    time::Instant,
};

const MILLISECONDS_PER_SECOND: f64 = 1000.0;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PhaseChecks {
    Immediate,
    Batched,
}

#[derive(Debug)]
struct Outgrown;

impl Display for Outgrown {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str("the day outgrew the room its tables had")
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
        self.replayed(&|lifecycle| lifecycle.catch_up(phase, trace))
    }

    fn replayed<T>(&mut self, attempt: &impl Fn(&mut Self) -> Result<T>) -> Result<T> {
        match attempt(self) {
            Err(error) if error.is::<Outgrown>() => self.replayed(attempt),
            outcome => outcome,
        }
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
            self.simulation.world.device.return_idle_memory()?;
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
                match phase {
                    Phase::Audit => Ok(()),
                    _ => admit_memory(&self.simulation.world, phase),
                }
                .map(|()| evidence)
            });
        match result {
            Ok(evidence) => {
                if let Phase::Audit = phase {
                    self.simulation.save()?;
                    self.simulation.world.close_session();
                    self.simulation.status = RuntimeState::Running;
                }
                self.simulation.world.clock.complete(phase);
                Ok(evidence)
            }
            Err(error) => {
                let rewound = self.simulation.rewind();
                if let Some(snapshot) = previous {
                    self.simulation.snapshot = snapshot;
                }
                Err(match rewound {
                    Ok(Rewound::Roomier) => {
                        self.simulation.status = RuntimeState::Running;
                        error.context(Outgrown)
                    }
                    Ok(Rewound::Alike) => {
                        self.record_fault(&error);
                        error
                    }
                    Err(restore) => {
                        self.record_fault(&error);
                        error.context(format!("restoring the audited state failed: {restore:#}"))
                    }
                })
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
        self.replayed(&Self::run_day)
    }

    fn record_fault(&mut self, error: &anyhow::Error) {
        self.simulation.status = RuntimeState::Fault {
            last_audited_day: self.simulation.world.clock.audited_day,
            message: error.to_string(),
        };
    }

    fn run_day(&mut self) -> Result<()> {
        self.simulation.timings.clear();
        let checks = match self.simulation.world.scenario.config().finance {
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
