use bad_econ_economy::prelude::*;
use bad_econ_economy::stage::EconomyStage;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::Simulation;
    use anyhow::{Context, Result};
    use bad_econ_compute::testing::device;
    use bad_econ_domain::{Checkpoint, Experiment, Market, Scenario};

    #[derive(Clone, Copy, Debug)]
    enum WageDecision {
        Hiring,
        Review { days_late: u32 },
    }

    #[derive(Clone, Copy, Debug)]
    struct WageCase {
        decision: WageDecision,
        good: Good,
        changes: &'static [(Field, u64)],
        wage: u32,
    }

    #[test]
    fn industrial_wage_recovers_from_a_temporary_cash_shortfall_on_gpu() -> Result<()> {
        let scenario = Scenario::industrial(24, 42, Experiment::Concentrated)?;
        let device = device(64)?;
        let mut initial = scenario.initial()?;
        let mill = initial
            .actors
            .iter()
            .position(|actor| actor.kind == bad_econ_domain::ActorKind::Firm(Good::Steel))
            .context("generated steel mill is missing")?;
        let minutes = initial.get(Field::LaborMinutes, mill);
        let initial_cash = initial.get(Field::Cash, mill);
        let arrears = 30;
        let cash = minutes * 5
            + u64::from(scenario.config().rent.map_or(0, |rent| rent.firm_daily))
            + arrears;
        let transferred = initial_cash - cash;
        initial.set(Field::Wage, mill, 17);
        initial.set(Field::Cash, mill, cash);
        initial.set(Field::Cash, 0, initial.get(Field::Cash, 0) + transferred);
        initial.set(Field::RentArrears, mill, arrears);
        let mut sim =
            Simulation::from_checkpoint(Checkpoint::new(&scenario, &initial)?, device.clone())?;
        let posting = sim.markets_ref().context().first_round_parameters(
            Phase::Proposal,
            Market::Labor,
            initial.actors.len(),
        )?;
        sim.markets_ref().context().run_stage(
            EconomyStage::Local,
            initial.actors.len(),
            &posting,
            &sim.subsystems.economy.market.work.proposals,
        );
        sim.world.faults().check()?;
        let mut stressed = sim.download()?;
        assert_eq!(stressed.get(Field::Wage, mill), 5);
        assert_eq!(stressed.get(Field::UncappedWage, mill), 17);
        stressed.set(Field::Cash, mill, initial_cash);
        stressed.set(Field::Cash, 0, stressed.get(Field::Cash, 0) - transferred);
        stressed.set(Field::Slots, mill, 0);
        let saved = serde_json::to_vec(&Checkpoint::new(&scenario, &stressed)?)?;
        let mut restored = Simulation::from_checkpoint(serde_json::from_slice(&saved)?, device)?;
        restored.markets_ref().context().run_stage(
            EconomyStage::Local,
            initial.actors.len(),
            &posting,
            &restored.subsystems.economy.market.work.proposals,
        );
        restored.world.faults().check()?;
        let recovered = restored.download()?;
        assert_eq!(recovered.get(Field::Wage, mill), 17);
        assert_eq!(recovered.get(Field::UncappedWage, mill), 0);
        Ok(())
    }

    #[test]
    fn industrial_wage_reviews_respect_orders_seasons_and_saved_increments_on_gpu() -> Result<()> {
        let generated = Scenario::industrial(24, 42, Experiment::Concentrated)?;
        assert_eq!(generated.config().behavior.wage_increment, 1);
        let device = device(64)?;
        for increment in [1, 0, 3] {
            let mut config = generated.config().clone();
            config.behavior.wage_increment = increment;
            config.forecast_weight = bad_econ_domain::PerMille::ZERO;
            let scenario = Scenario::new(config)?;
            let opening = scenario.initial()?;
            let sim =
                Simulation::from_checkpoint(Checkpoint::new(&scenario, &opening)?, device.clone())?;
            let funded = WageCase {
                decision: WageDecision::Hiring,
                good: Good::Steel,
                changes: &[],
                wage: 12 + increment,
            };
            let cut = WageCase {
                decision: WageDecision::Review { days_late: 0 },
                wage: 12 - increment,
                ..funded
            };
            let shortfall = WageCase {
                changes: &[
                    (Field::Plan, 0),
                    (Field::Cash, 140),
                    (Field::RentArrears, 30),
                ],
                wage: if increment == 0 { 12 } else { 5 },
                ..cut
            };
            let hiring_hold = WageCase { wage: 12, ..funded };
            let review_hold = WageCase { wage: 12, ..cut };
            let mut cases = vec![funded, cut];
            match increment {
                1 => cases.extend([
                    shortfall,
                    WageCase {
                        changes: &[(Field::Slots, 0)],
                        ..hiring_hold
                    },
                    WageCase {
                        changes: &[(Field::Steel, 10_000)],
                        ..hiring_hold
                    },
                    WageCase {
                        changes: &[(Field::Plan, 1000)],
                        ..hiring_hold
                    },
                    WageCase {
                        changes: &[(Field::OperatingReserve, 1_000_000)],
                        ..hiring_hold
                    },
                    WageCase {
                        decision: WageDecision::Review { days_late: 1 },
                        ..review_hold
                    },
                    WageCase {
                        changes: &[(Field::Slots, 1)],
                        ..review_hold
                    },
                    WageCase {
                        changes: &[(Field::Sales, 10)],
                        ..review_hold
                    },
                    WageCase {
                        changes: &[(Field::Demand, 10)],
                        ..review_hold
                    },
                    WageCase {
                        changes: &[(Field::Unfilled, 1)],
                        ..review_hold
                    },
                    WageCase {
                        changes: &[(Field::Steel, 0)],
                        ..review_hold
                    },
                    WageCase {
                        good: Good::Flax,
                        changes: &[(Field::Plan, 0)],
                        ..review_hold
                    },
                    WageCase {
                        changes: &[
                            (Field::Slots, 1),
                            (Field::Cash, 300),
                            (Field::RentArrears, 90),
                        ],
                        wage: 10,
                        ..review_hold
                    },
                ]),
                0 => cases.push(shortfall),
                _ => (),
            }
            for case in cases {
                let mut initial = opening.clone();
                let firm = initial
                    .actors
                    .iter()
                    .position(|actor| actor.kind == bad_econ_domain::ActorKind::Firm(case.good))
                    .context("generated wage-test firm is missing")?;
                let defaults: &[(Field, u64)] = match case.decision {
                    WageDecision::Hiring => &[
                        (Field::Slots, 1),
                        (Field::Plan, 1),
                        (Field::Cash, 1_000_000),
                        (Field::OperatingReserve, 0),
                        (Field::Steel, 0),
                        (Field::Demand, 10),
                        (Field::Iron, 1000),
                        (Field::Coal, 1000),
                    ],
                    WageDecision::Review { .. } => &[
                        (Field::Cash, 100_000),
                        (Field::Plan, 2),
                        (Field::Slots, 0),
                        (Field::Demand, 0),
                        (Field::OutputTicks, 10),
                        (Field::LaborMinutes, 20),
                        (Field::inventory(case.good), 10_000),
                    ],
                };
                initial.set(Field::Wage, firm, 12);
                for &(field, value) in defaults.iter().chain(case.changes) {
                    initial.set(field, firm, value);
                }
                let rows = initial.actors.len();
                let stride = sim.world.economy.config.state_stride as usize;
                let values =
                    bad_econ_compute::gpu::tensor::state_values(&initial.values, rows, stride);
                sim.world
                    .device
                    .write(&sim.world.economy.state, bytemuck::cast_slice(&values));
                let params = match case.decision {
                    WageDecision::Hiring => sim.markets_ref().context().first_round_parameters(
                        Phase::Proposal,
                        Market::Labor,
                        rows,
                    )?,
                    WageDecision::Review { days_late } => {
                        let mut params = sim.markets_ref().context().first_round_parameters(
                            Phase::AccountsDecisions,
                            Market::Labor,
                            rows,
                        )?;
                        params.day = 330 - firm as u32 % 30 + days_late;
                        params
                    }
                };
                sim.markets_ref().context().run_stage(
                    EconomyStage::Local,
                    rows,
                    &params,
                    &sim.subsystems.economy.market.work.proposals,
                );
                sim.world.faults().check()?;
                let word = (Field::Wage as usize * stride + firm) * TICK_WORDS + LOW_WORD;
                assert_eq!(
                    sim.world
                        .device
                        .read_range(&sim.world.economy.state, word, 1)?[0],
                    case.wage,
                    "{case:?}, increment {increment}"
                );
            }
        }
        Ok(())
    }
}
