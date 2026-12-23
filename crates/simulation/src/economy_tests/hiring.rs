#[cfg(test)]
mod tests {
    use crate::{Simulation, Trace};
    use anyhow::Result;
    use bad_econ_compute::testing::device;
    use bad_econ_domain::{Experiment, Field, Market, Phase, Scenario, State, ledger::Decision};
    use bad_econ_economy::{
        configuration::HouseholdMembers,
        parameters::EconomyParameters,
        settlement::labor::{self, Recruitment},
    };

    const WORKERS: usize = 150;
    const FIRMS: usize = 2;
    const WAGE: u64 = 17;
    const TIME: u64 = 1_000_000;

    #[derive(Clone, Copy, Debug)]
    struct Vacancies {
        slots: u64,
        shifts_funded: u64,
    }

    struct Workplace {
        minutes: u64,
        commute_speed: u64,
        members: HouseholdMembers,
    }

    impl Workplace {
        fn team(&self, worker: usize) -> u64 {
            match self.members {
                HouseholdMembers::Single => 1,
                HouseholdMembers::Multiple => (worker as u64 % 4).max(1),
            }
        }

        fn pay(&self) -> u64 {
            WAGE * self.minutes
        }

        fn opened(&self, opening: &State, vacancies: Vacancies) -> State {
            let mut state = opening.clone();
            (WORKERS..WORKERS + FIRMS).for_each(|firm| {
                state.set(Field::Slots, firm, vacancies.slots);
                state.set(Field::Wage, firm, WAGE);
                state.set(Field::Cash, firm, vacancies.shifts_funded * self.pay() + 5);
            });
            (0..WORKERS).for_each(|worker| {
                state.set(Field::Job, worker, (WORKERS + worker % FIRMS) as u64 + 1);
                state.set(Field::JobDaysRemaining, worker, 5);
                state.set(Field::EligibleWorkers, worker, worker as u64 % 4);
                state.set(Field::Time, worker, TIME);
            });
            state
        }

        fn hire(&self, state: &mut State, start: usize) -> Vec<Decision> {
            let mut decisions = vec![Decision::Rejected; WORKERS];
            (start..WORKERS).chain(0..start).for_each(|worker| {
                let firm = WORKERS + worker % FIRMS;
                let cash = state.get(Field::Cash, firm);
                let slots = state.get(Field::Slots, firm);
                let shifts = self.team(worker).min(slots).min(cash / self.pay());
                if shifts > 0 {
                    let wage = shifts * self.pay();
                    let work = shifts * self.minutes;
                    let [home, plant] = [worker, firm].map(|row| state.actors.at(row).position);
                    let trip = u64::from(home.x.abs_diff(plant.x) + home.y.abs_diff(plant.y));
                    let commute = 2 * trip.div_ceil(self.commute_speed);
                    decisions[worker] = Decision::Accepted;
                    state.set(Field::Cash, firm, cash - wage);
                    state.set(Field::Slots, firm, slots - shifts);
                    state.set(Field::Escrow, firm, state.get(Field::Escrow, firm) + wage);
                    state.set(
                        Field::BatchWork,
                        firm,
                        state.get(Field::BatchWork, firm) + work,
                    );
                    state.set(Field::Time, worker, TIME - work - shifts * commute);
                    state.set(Field::Employer, worker, firm as u64 + 1);
                    state.set(Field::Due, worker, wage);
                    state.set(Field::Employed, worker, shifts);
                    state.set(Field::Hours, worker, work);
                }
            });
            decisions
        }
    }

    fn hired(simulation: &mut Simulation, state: &State, start: usize) -> Result<Vec<Decision>> {
        simulation.world.write_state(&state.values);
        let parameters = simulation
            .markets_ref()
            .context()
            .first_round_parameters(Phase::Commitment, Market::Labor)?;
        let decisions = labor::hire(
            &simulation.world,
            Recruitment::Retained,
            EconomyParameters {
                settlement_rotation: start as u32,
                ..parameters
            },
            Trace::Record,
        )?;
        Ok(decisions.into_values().collect())
    }

    #[test]
    fn firms_take_workers_in_turn_while_slots_and_cash_last_on_gpu() -> Result<()> {
        for members in [HouseholdMembers::Single, HouseholdMembers::Multiple] {
            let scenario = Scenario::baseline(WORKERS as u32, 42, Experiment::Baseline)?;
            let mut simulation = Simulation::new(scenario, device(64)?)?;
            simulation.world.configure(|config| {
                config.household_members = members;
                config.search_radius = u32::MAX;
            });
            let commute_speed = u64::from(simulation.world.config().commute_speed);
            let opening = simulation.download()?;
            let trial = Workplace {
                minutes: 1_000,
                commute_speed,
                members,
            };
            let staffed = trial.opened(
                &opening,
                Vacancies {
                    slots: 500,
                    shifts_funded: 500,
                },
            );
            hired(&mut simulation, &staffed, 0)?;
            let trained = simulation.download()?;
            let workplace = Workplace {
                minutes: trained.get(Field::Hours, 0) / trained.get(Field::Employed, 0),
                ..trial
            };
            for vacancies in [
                Vacancies {
                    slots: 500,
                    shifts_funded: 500,
                },
                Vacancies {
                    slots: 20,
                    shifts_funded: 500,
                },
                Vacancies {
                    slots: 500,
                    shifts_funded: 31,
                },
                Vacancies {
                    slots: 0,
                    shifts_funded: 500,
                },
            ] {
                for start in [0, 63, WORKERS - 1] {
                    let mut expected = workplace.opened(&opening, vacancies);
                    let decisions = hired(&mut simulation, &expected, start)?;
                    let agreed = workplace.hire(&mut expected, start);
                    match vacancies.slots {
                        0 => assert_eq!(decisions, []),
                        _ => assert_eq!(decisions, agreed, "{vacancies:?} from {start}"),
                    }
                    let actual = simulation.download()?;
                    let actors = actual.actors.len();
                    let difference = actual
                        .values
                        .iter()
                        .zip(expected.values.iter())
                        .enumerate()
                        .find(|(_, (actual, expected))| actual != expected)
                        .map(|(cell, values)| (cell / actors, cell % actors, values));
                    assert_eq!(difference, None, "{vacancies:?} from {start}");
                }
            }
        }
        Ok(())
    }
}
