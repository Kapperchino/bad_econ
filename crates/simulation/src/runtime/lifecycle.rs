use crate::runtime::{
    PhaseTiming, RuntimeState, SimulationCommand,
    day::{DayTurn, admit_memory},
};
use crate::{Simulation, Trace, registry::commit::review_firms};
use anyhow::{Result, anyhow};
use bad_econ_compute::gpu::ledger::Scope;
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

pub(crate) fn phase(
    simulation: &mut Simulation,
    phase: Phase,
    trace: Trace,
) -> Result<PhaseEvidence> {
    simulation.status.operational()?;
    simulation.world.clock.expect(phase)?;
    replayed(simulation, &|simulation| catch_up(simulation, phase, trace))
}

fn replayed<T>(
    simulation: &mut Simulation,
    attempt: &impl Fn(&mut Simulation) -> Result<T>,
) -> Result<T> {
    match attempt(simulation) {
        Err(error) if error.is::<Outgrown>() => replayed(simulation, attempt),
        outcome => outcome,
    }
}

fn catch_up(simulation: &mut Simulation, phase: Phase, trace: Trace) -> Result<PhaseEvidence> {
    let start = simulation.world.clock.next_phase;
    Phase::ALL
        .into_iter()
        .skip_while(|&pending| pending != start)
        .take_while(|&pending| pending != phase)
        .chain(std::iter::once(phase))
        .try_fold(PhaseEvidence::default(), |_, pending| {
            advance_phase(simulation, pending, trace, PhaseChecks::Immediate)
        })
}

fn advance_phase(
    simulation: &mut Simulation,
    phase: Phase,
    trace: Trace,
    checks: PhaseChecks,
) -> Result<PhaseEvidence> {
    simulation.status.operational()?;
    simulation.world.clock.expect(phase)?;
    let previous = (phase == Phase::Audit).then(|| simulation.snapshot.clone());
    if let Phase::Opening = phase {
        simulation.world.device.return_idle_memory()?;
        simulation.world.open_session();
    }
    simulation.status = RuntimeState::Advancing(phase);
    let result = simulation
        .world
        .device
        .reclaim_memory(0)
        .and_then(|_| execute_phase(simulation, phase, trace, checks))
        .and_then(|evidence| {
            match phase {
                Phase::Audit => Ok(()),
                _ => admit_memory(&simulation.world, phase),
            }
            .map(|()| evidence)
        });
    match result {
        Ok(evidence) => {
            if let Phase::Audit = phase {
                simulation.save()?;
                simulation.world.close_session();
                simulation.status = RuntimeState::Running;
            }
            simulation.world.clock.complete(phase);
            Ok(evidence)
        }
        Err(error) => {
            let rewound = simulation.rewind();
            if let Some(snapshot) = previous {
                simulation.snapshot = snapshot;
            }
            Err(match rewound {
                Ok(Rewound::Roomier) => {
                    simulation.status = RuntimeState::Running;
                    error.context(Outgrown)
                }
                Ok(Rewound::Alike) => {
                    record_fault(simulation, &error);
                    error
                }
                Err(restore) => {
                    record_fault(simulation, &error);
                    error.context(format!("restoring the audited state failed: {restore:#}"))
                }
            })
        }
    }
}

fn execute_phase(
    simulation: &mut Simulation,
    phase: Phase,
    trace: Trace,
    checks: PhaseChecks,
) -> Result<PhaseEvidence> {
    simulation.turn = DayTurn::new(phase, trace, checks);
    let schedule = simulation.schedule.clone();
    schedule.run_phase(phase_name(phase), simulation)?;
    Ok(std::mem::take(&mut simulation.turn.evidence))
}

pub(crate) fn advance(simulation: &mut Simulation) -> Result<()> {
    simulation.status.operational()?;
    match simulation.world.clock.next_phase {
        Phase::Opening => Ok(()),
        _ => Err(anyhow!(
            "finish the current diagnostic day before advancing"
        )),
    }?;
    replayed(simulation, &attempt_day)?;
    review_firms(simulation)
}

fn record_fault(simulation: &mut Simulation, error: &anyhow::Error) {
    simulation.status = RuntimeState::Fault {
        last_audited_day: simulation.world.clock.audited_day,
        message: error.to_string(),
    };
}

fn attempt_day(simulation: &mut Simulation) -> Result<()> {
    let meter = simulation.world.device.meter.clone();
    let day = simulation.world.clock.day + 1;
    let attempt = || run_day(simulation);
    meter.within(Scope::Day, || format!("day {day}"), attempt)
}

fn run_day(simulation: &mut Simulation) -> Result<()> {
    simulation.timings.clear();
    let checks = match simulation.world.scenario.config().finance {
        None => PhaseChecks::Batched,
        Some(_) => PhaseChecks::Immediate,
    };
    Phase::ALL.into_iter().try_for_each(|phase| -> Result<()> {
        let start = Instant::now();
        let evidence = advance_phase(simulation, phase, Trace::Discard, checks)?;
        simulation.timings.push(PhaseTiming {
            phase,
            milliseconds: start.elapsed().as_secs_f64() * MILLISECONDS_PER_SECOND,
            events: evidence.events,
            frontier_depth: evidence.frontier_depth,
        });
        Ok(())
    })
}

pub(crate) fn command(simulation: &mut Simulation, command: SimulationCommand) -> Result<()> {
    match command {
        SimulationCommand::Pause => {
            match simulation.status {
                RuntimeState::Fault { .. } => (),
                _ => simulation.status = RuntimeState::Paused,
            };
            Ok(())
        }
        SimulationCommand::Resume => {
            simulation.status.operational()?;
            simulation.status = RuntimeState::Running;
            Ok(())
        }
        SimulationCommand::AdvanceDay => {
            advance(simulation)?;
            simulation.status = RuntimeState::Paused;
            Ok(())
        }
        SimulationCommand::Reset(scenario) => {
            let initial = scenario.initial()?;
            simulation.replace(*scenario, initial)
        }
        SimulationCommand::Restore(checkpoint) => {
            let restored = checkpoint.restore()?;
            simulation.replace(restored.scenario, restored.state)
        }
        SimulationCommand::Enact(legislation) => {
            simulation.world.clock.expect(Phase::Opening)?;
            simulation.world.enact(legislation);
            Ok(())
        }
    }
}
