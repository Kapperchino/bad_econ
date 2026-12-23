mod tests {
    use crate::{Simulation, Trace, economy_tests::phases::tests::hold_large_values};
    use anyhow::Result;
    use bad_econ_compute::{
        storage::flags::{COMPLETED_WORD, PROGRESS_WORD},
        testing::device,
    };
    use bad_econ_domain::{Experiment, Field, Scenario, State, ledger::Decision};
    use bad_econ_economy::{configuration::PayrollTax, settlement::payroll};

    const WORKERS: usize = 257;
    const TAX: u64 = 100;
    const CHARGE: u64 = 50;
    const SCALE: u64 = 1000;

    struct PayrollCase {
        employers: usize,
        escrow: u64,
        amounts: Vec<u64>,
    }

    #[derive(Clone, Copy, Default)]
    struct Accrual {
        net: u64,
        tax: u64,
        charge: u64,
        reserve: u64,
    }

    impl Accrual {
        fn of(payroll: PayrollTax, gross: u64) -> Self {
            match payroll {
                PayrollTax::Untaxed => Self {
                    net: gross,
                    ..Self::default()
                },
                PayrollTax::Withheld => {
                    let [tax, charge] =
                        [TAX, CHARGE].map(|rate| u128::from(gross) * u128::from(rate));
                    let scale = u128::from(SCALE);
                    let reserve = ((tax % scale + charge % scale).div_ceil(scale)) as u64;
                    let [tax, charge] = [tax, charge].map(|amount| (amount / scale) as u64);
                    Self {
                        net: gross - tax - charge - reserve,
                        tax,
                        charge,
                        reserve,
                    }
                }
            }
        }
    }

    impl PayrollCase {
        fn employer(&self, worker: usize) -> usize {
            WORKERS + worker % self.employers
        }

        fn owed(&self, opening: &State) -> State {
            let mut state = opening.clone();
            (0..self.employers)
                .for_each(|firm| state.set(Field::Escrow, WORKERS + firm, self.escrow));
            self.amounts.iter().enumerate().for_each(|(worker, &due)| {
                state.set(Field::Due, worker, due);
                state.set(Field::Employer, worker, self.employer(worker) as u64 + 1);
                state.set(Field::Cash, worker, 100);
                state.set(Field::GrossIncome, worker, 0);
                state.set(Field::PayrollReserve, worker, 0);
            });
            state
        }

        fn pay(&self, state: &mut State, payroll: PayrollTax, start: usize) -> Vec<Decision> {
            let workers = self.amounts.len();
            let first = start.min(workers);
            let mut decisions = vec![None; workers];
            (first..workers)
                .chain(0..first)
                .filter(|&worker| self.amounts[worker] > 0)
                .for_each(|worker| {
                    let due = self.amounts[worker];
                    let employer = self.employer(worker);
                    let escrow = state.get(Field::Escrow, employer);
                    let accrual = Accrual::of(payroll, due);
                    decisions[worker] = Some(match due <= escrow {
                        true => {
                            state.set(Field::Escrow, employer, escrow - due);
                            state.set(Field::Due, worker, 0);
                            state.set(Field::Cash, worker, 100 + accrual.net);
                            state.set(Field::GrossIncome, worker, due);
                            state.set(Field::PayrollReserve, worker, accrual.reserve);
                            state.set(Field::TaxTreasury, worker, accrual.tax);
                            state.set(Field::ChargeTreasury, worker, accrual.charge);
                            Decision::Accepted
                        }
                        false => Decision::Rejected,
                    });
                });
            decisions.into_iter().flatten().collect()
        }

        fn longest_line(&self) -> usize {
            (0..self.employers)
                .map(|firm| {
                    (firm..self.amounts.len())
                        .step_by(self.employers)
                        .filter(|&worker| self.amounts[worker] > 0)
                        .count()
                })
                .max()
                .unwrap_or_default()
        }
    }

    fn simulation(payroll: PayrollTax) -> Result<Simulation> {
        let scenario = Scenario::baseline(WORKERS as u32, 42, Experiment::Baseline)?;
        let mut simulation = Simulation::new(scenario, device(64)?)?;
        simulation.world.configure(|config| {
            config.payroll = payroll;
            config.tax_base_rate = TAX as u32;
            config.employee_charge = CHARGE as u32;
        });
        hold_large_values(&mut simulation.world);
        Ok(simulation)
    }

    #[test]
    fn wages_are_paid_in_turn_to_everyone_the_escrow_can_still_cover_on_gpu() -> Result<()> {
        let cases = [
            PayrollCase {
                employers: 1,
                escrow: 1_000_000,
                amounts: (0..257).map(|index| (index % 13 + 1) * 17).collect(),
            },
            PayrollCase {
                employers: 1,
                escrow: 23,
                amounts: vec![29, 11, 17, 5, 9, 3, 4, 0, 1],
            },
            PayrollCase {
                employers: 1,
                escrow: u64::MAX,
                amounts: vec![u64::MAX - 131, 132, 17, 14, 1],
            },
            PayrollCase {
                employers: 1,
                escrow: u64::from(u32::MAX) * 65,
                amounts: vec![u64::from(u32::MAX); 66],
            },
            PayrollCase {
                employers: 3,
                escrow: 700,
                amounts: (0..200).map(|index| index * 7 % 43).collect(),
            },
        ];
        for payroll in [PayrollTax::Untaxed, PayrollTax::Withheld] {
            let mut simulation = simulation(payroll)?;
            simulation.world.make_room()?;
            let opening = simulation.download()?;
            for (index, case) in cases.iter().enumerate() {
                for start in [0, 4, WORKERS] {
                    let mut expected = case.owed(&opening);
                    simulation.world.write_state(&expected.values);
                    simulation.world.clear_faults();
                    let decisions =
                        payroll::pay_wages(&simulation.world, start as u32, Trace::Record)?;
                    let accepted = case.pay(&mut expected, payroll, start);
                    assert_eq!(
                        decisions.into_values().collect::<Vec<_>>(),
                        accepted,
                        "case {index} from {start}"
                    );
                    let actual = simulation.download()?;
                    let actors = actual.actors.len();
                    let difference = actual
                        .values
                        .iter()
                        .zip(expected.values.iter())
                        .position(|(actual, expected)| actual != expected)
                        .map(|cell| (cell / actors, cell % actors));
                    assert_eq!(difference, None, "case {index} from {start}");
                    let world = &simulation.world;
                    let control = world.device.read(&world.faults)?;
                    assert_eq!(control[COMPLETED_WORD] as usize, accepted.len());
                    assert_eq!(control[PROGRESS_WORD] as usize, case.longest_line());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn wages_that_overflow_a_balance_raise_a_fault_on_gpu() -> Result<()> {
        for payroll in [PayrollTax::Untaxed, PayrollTax::Withheld] {
            for field in [Field::Cash, Field::GrossIncome] {
                let mut simulation = simulation(payroll)?;
                let case = PayrollCase {
                    employers: 1,
                    escrow: 17,
                    amounts: vec![29, 11, 7, 5, 3, 1],
                };
                let mut state = case.owed(&simulation.download()?);
                state.set(field, 1, u64::MAX - 5);
                simulation.world.write_state(&state.values);
                let paid = payroll::pay_wages(&simulation.world, 0, Trace::Record);
                assert!(paid.is_err(), "{field:?}");
            }
        }
        Ok(())
    }
}
