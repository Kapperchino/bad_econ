use super::feedback::Cue;
use super::{
    ComparisonRun, Control, Display, DisplayState, Publication, RunTarget, SharedDisplay, Speed,
};
use anyhow::Result;
use bad_econ_domain::{Identity, InspectionRequest, Scenario, enterprise::EnterpriseState};
use bad_econ_simulation::reporting::company_report::{CompanyReport, FirmView};
use bad_econ_simulation::{
    Simulation,
    runtime::{RuntimeState, SimulationCommand},
};
use crossbeam_channel::{Receiver, RecvError, RecvTimeoutError};
use std::{cell::RefCell, time::Instant};

#[cfg(test)]
mod tests;

struct Publisher<F> {
    data: SharedDisplay,
    firms: RefCell<FirmView>,
    wake: F,
}

impl<F: Fn()> Publisher<F> {
    fn update(&self, update: impl FnOnce(&mut Display)) {
        self.data.publish(update);
        (self.wake)();
    }

    fn error(&self, simulation: &Simulation, error: anyhow::Error) {
        self.update(|display| {
            display.error = Some(error.to_string());
            display.status = DisplayState::Active(simulation.status.clone());
            display.cues.push_back(Cue::Error);
        });
    }
}

pub(super) fn run(
    mut simulation: Simulation,
    receiver: Receiver<Control>,
    data: SharedDisplay,
    wake: impl Fn(),
) -> Result<()> {
    let publisher = Publisher {
        data,
        wake,
        firms: RefCell::default(),
    };
    let mut speed = Speed::Normal;
    let mut next_day = Instant::now();
    let mut target = RunTarget::Open;
    publish(
        &mut simulation,
        &publisher,
        Publication::Restart,
        Some(Cue::Ready),
    )?;
    while let Ok(control) = next_control(&receiver, &simulation.status, next_day) {
        let result = match control {
            None => Ok(()),
            Some(Control::Simulation(command)) => {
                let (publication, cue) = match &*command {
                    SimulationCommand::Pause => (Publication::Snapshot, Cue::Paused),
                    SimulationCommand::Resume => (Publication::Snapshot, Cue::Running),
                    SimulationCommand::AdvanceDay => (Publication::Snapshot, Cue::Stepped),
                    SimulationCommand::Reset(_) | SimulationCommand::Restore(_) => {
                        (Publication::Restart, Cue::Reset)
                    }
                    SimulationCommand::Enact(_) => (Publication::Snapshot, Cue::Enacted),
                };
                simulation.command(*command).and_then(|()| {
                    if let Publication::Restart = publication {
                        target = RunTarget::Open;
                    }
                    publish(&mut simulation, &publisher, publication, Some(cue))
                })
            }
            Some(Control::Inspect(request)) => inspect(&mut simulation, &publisher, request),
            Some(Control::Speed(value)) => {
                speed = value;
                publisher.update(|display| display.speed = speed);
                next_day = Instant::now();
                Ok(())
            }
            Some(Control::Compare) => compare(&mut simulation, &publisher).map(|next| {
                target = next;
                next_day = Instant::now();
            }),
        };
        if let Err(error) = result {
            publisher.error(&simulation, error);
        }
        if let Some(cue) = finish_comparison(&mut simulation, &mut target)? {
            publish(
                &mut simulation,
                &publisher,
                Publication::Snapshot,
                Some(cue),
            )?;
        }
        if simulation.status == RuntimeState::Running && Instant::now() >= next_day {
            next_day = Instant::now() + speed.period();
            let result = simulation.advance().and_then(|()| {
                let cue = finish_comparison(&mut simulation, &mut target)?;
                publish(&mut simulation, &publisher, Publication::Snapshot, cue)
            });
            if let Err(error) = result {
                publisher.error(&simulation, error);
            }
        }
    }
    Ok(())
}

fn next_control(
    receiver: &Receiver<Control>,
    status: &RuntimeState,
    next_day: Instant,
) -> Result<Option<Control>, RecvError> {
    match status {
        RuntimeState::Running => match receiver.recv_deadline(next_day) {
            Ok(control) => Ok(Some(control)),
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => Err(RecvError),
        },
        _ => receiver.recv().map(Some),
    }
}

fn finish_comparison(simulation: &mut Simulation, target: &mut RunTarget) -> Result<Option<Cue>> {
    target
        .reached(simulation.snapshot.day)
        .then(|| {
            simulation.command(SimulationCommand::Pause)?;
            *target = RunTarget::Open;
            Ok(Cue::Compared)
        })
        .transpose()
}

fn inspect(
    simulation: &mut Simulation,
    publisher: &Publisher<impl Fn()>,
    request: InspectionRequest,
) -> Result<()> {
    let inspection = simulation.inspect(request)?;
    publisher.update(|display| {
        display.inspection = Some(inspection)
            .filter(|inspection| inspection.enterprise_state != Some(EnterpriseState::Closed));
    });
    Ok(())
}

fn compare(simulation: &mut Simulation, publisher: &Publisher<impl Fn()>) -> Result<RunTarget> {
    let mut config = simulation.scenario().config().clone();
    config.legislation = simulation.legislation();
    config.seed = config
        .seed
        .checked_add(1)
        .ok_or_else(|| anyhow::anyhow!("seed overflow"))?;
    let scenario = Scenario::new(config)?;
    let horizon = simulation.snapshot.day;
    let publication = Publication::Comparison {
        seed: simulation.scenario().config().seed,
        horizon,
    };
    simulation.command(SimulationCommand::Reset(scenario.into()))?;
    let (target, cue) = match horizon {
        0 => (RunTarget::Open, Some(Cue::Compared)),
        _ => {
            simulation.command(SimulationCommand::Resume)?;
            (RunTarget::UntilDay(horizon), None)
        }
    };
    publish(simulation, publisher, publication, cue)?;
    Ok(target)
}

fn publish(
    simulation: &mut Simulation,
    publisher: &Publisher<impl Fn()>,
    publication: Publication,
    cue: Option<Cue>,
) -> Result<()> {
    let new_observation = match publication {
        Publication::Snapshot => publisher
            .data
            .lock()
            .history
            .back()
            .is_none_or(|snapshot| snapshot.day != simulation.snapshot.day),
        Publication::Restart | Publication::Comparison { .. } => true,
    };
    let observation = new_observation
        .then(|| ObservationUpdate::new(simulation, &mut publisher.firms.borrow_mut()))
        .transpose()?;
    let request = match publication {
        Publication::Restart | Publication::Comparison { .. } => None,
        Publication::Snapshot => {
            let display = publisher.data.lock();
            let identities = observation
                .as_ref()
                .map_or(display.identities.as_slice(), |update| {
                    update.identities.as_slice()
                });
            display
                .inspection
                .as_ref()
                .filter(|inspection| inspection.day != simulation.snapshot.day)
                .and_then(|inspection| {
                    InspectionRequest::find(inspection.actor.identity, identities)
                })
        }
    };
    let refreshed = request
        .map(|request| simulation.inspect(request))
        .transpose()?;
    publisher.update(|display| {
        if let Some(inspection) = refreshed {
            display.inspection = Some(inspection);
        }
        if !matches!(publication, Publication::Snapshot) {
            display.comparison = match publication {
                Publication::Comparison { seed, horizon } => Some(ComparisonRun {
                    seed,
                    horizon,
                    history: std::mem::take(&mut display.history),
                }),
                _ => None,
            };
            display.map_size = simulation.scenario().config().map_size;
            display.history.clear();
            display.revisions.history.advance();
            display.inspection = None;
            display.revisions.map.advance();
        }
        if let Some(observation) = observation {
            display.inspection = display
                .inspection
                .take()
                .filter(|inspection| observation.identities.contains(&inspection.actor.identity));
            if display.firms != observation.report.firms {
                display.firms = observation.report.firms;
                display.revisions.map.advance();
            }
            display.identities = observation.identities;
            display.companies = observation.report.companies;
            display.revisions.observation.advance();
            display.snapshot = simulation.snapshot.clone();
            display.history.push_back(display.snapshot.clone());
        }
        display.status = DisplayState::Active(simulation.status.clone());
        display.legislation = simulation.legislation();
        display.seed = simulation.scenario().config().seed;
        display.error = None;
        display.cues.extend(cue);
    });
    Ok(())
}

struct ObservationUpdate {
    report: CompanyReport,
    identities: Vec<Identity>,
}

impl ObservationUpdate {
    fn new(simulation: &Simulation, view: &mut FirmView) -> Result<Self> {
        let report = CompanyReport::new(view.read(simulation)?)?;
        let mut open = report.firms.iter().peekable();
        let identities = simulation
            .actors()
            .iter()
            .filter(|actor| {
                actor.kind.is_household()
                    || open
                        .next_if(|firm| firm.identity == actor.identity)
                        .is_some()
            })
            .map(|actor| actor.identity)
            .collect();
        Ok(Self { report, identities })
    }
}
