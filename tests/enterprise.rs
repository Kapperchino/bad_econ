use super::fixtures::*;
use anyhow::{Context, Result};
use bad_econ_domain::{
    enterprise::{HouseholdProduction, Ownership, OwnershipShare},
    *,
};

#[test]
fn household_surplus_finances_construction_and_subsequent_paid_work() -> Result<()> {
    let mut config = ScenarioFixture::baseline(252, 73, Experiment::Concentrated)?
        .stable_population()
        .retained_profits()
        .fixed_forecasts()
        .fixed_prices()
        .config();
    config.firms = 6;
    config.entrepreneurship.interested_per_mille = PerMille::WHOLE;
    config.household_production = HouseholdProduction::industrial();
    config.land_access = farmland(1, [1]);
    config.prices = [10, 15, 45];
    config.population = Some(Population {
        households: (1..=252)
            .map(|identity| HouseholdSeed {
                identity: Identity(identity),
                position: Position { x: 500, y: 500 },
                cash: if identity == 1 { 100_000 } else { 5000 },
                inventories: if identity == 1 {
                    Good::food([0, 1000, 4])
                } else {
                    Good::food([0, 0, 4])
                },
                fatigue: 0,
            })
            .collect(),
        firms: [
            Good::Tools,
            Good::Wood,
            Good::Bread,
            Good::Flour,
            Good::Bread,
            Good::Construction,
        ]
        .into_iter()
        .enumerate()
        .map(|(index, good)| {
            let mut inventories = PerGood::default();
            match good {
                Good::Construction => {
                    inventories[Good::Wood] = 100;
                    inventories[Good::Tools] = 100;
                }
                Good::Flour => inventories[good] = 20_000,
                _ => inventories[good] = 2000,
            }
            Ok(FirmSeed {
                identity: Identity(1000 + index as u64),
                position: Position { x: 500, y: 500 },
                owner: Identity(2),
                good,
                cash: match good {
                    Good::Tools | Good::Wood => 60,
                    Good::Construction => 10_000,
                    _ => 0,
                },
                inventories,
                capacity: 1,
                technique: Technique::new(
                    60,
                    match good {
                        Good::Construction => 1,
                        _ => 10 * u32::from(good.inputs()[0].is_some()),
                    },
                    10,
                )?,
                wage: 1,
                price: match good {
                    Good::Bread => 60,
                    Good::Construction => 100,
                    _ => 10,
                },
            })
        })
        .collect::<Result<_>>()?,
    });
    let scenario = Scenario::new(config)?;
    let mut initial = scenario.initial()?;
    initial.day = 120;
    initial.set(
        Field::Demand,
        scenario.row_of(Identity(1002)).unwrap().0,
        20,
    );
    let mut simulation = resume_state(&scenario, &initial)?;
    let producing = |state: &State| {
        state
            .actors
            .iter()
            .enumerate()
            .skip(scenario.actors())
            .filter(|(_, actor)| actor.kind.is_firm() && actor.owner == Row(0))
            .any(|(firm, _)| {
                state.get(Field::ConstructionRemaining, firm) == 0
                    && state.get(Field::Produced, firm) > 0
            })
    };
    let mut saved = 0;
    let state = (0..150)
        .map(|_| -> Result<Option<State>> {
            let state = next_day(&mut simulation)?;
            saved = saved.max(state.get(Field::Cash, 0));
            Ok(producing(&state).then_some(state))
        })
        .find_map(Result::transpose)
        .context("the household's firm never produced")??;
    assert!(saved >= 10_000);
    assert!(simulation.snapshot.firm_entries > 0);
    assert_eq!(simulation.snapshot.cash, initial.initial_cash);
    assert_audited(&simulation, &state)?;
    simulation.checkpoint()?.restore()?;
    Ok(())
}

#[test]
fn restored_runs_reproduce_firms_waiting_on_construction_on_gpu() -> Result<()> {
    let mut config = Scenario::industrial(257, 42, Experiment::Baseline)?
        .config()
        .clone();
    config.entrepreneurship.interested_per_mille = PerMille::WHOLE;
    config.household_liquidity = HouseholdLiquidity::Uniform;
    config.household_cash = 1_000_000;
    let scenario = Scenario::new(config)?;
    let mut simulation = simulate(&scenario)?;
    let waiting = |state: &State| {
        state
            .actors
            .firm_indices()
            .any(|firm| state.get(Field::ConstructionRemaining, firm) > 0)
    };
    let found = (0..30)
        .map(|_| -> Result<bool> { Ok(waiting(&next_day(&mut simulation)?)) })
        .find(|outcome| !matches!(outcome, Ok(false)));
    assert!(matches!(found, Some(Ok(true))));
    let mut resumed = replica(&mut simulation)?;
    for _ in 0..6 {
        assert_same_day(&mut simulation, &mut resumed)?;
    }
    Ok(())
}

#[test]
fn only_a_builder_puts_up_its_own_premises_on_gpu() -> Result<()> {
    use bad_econ_domain::enterprise::EnterpriseState;
    const WORK: u64 = 200;
    let fixture = || {
        ScenarioFixture::baseline(3, 7, Experiment::Concentrated)
            .map(ScenarioFixture::stable_population)
    };
    for mut config in [
        fixture()?.config(),
        fixture()?.without_home_production().config(),
    ] {
        let position = Position { x: 500, y: 500 };
        let technique = Technique::new(60, 1, 1)?;
        config.firms = 3;
        config.population = Some(Population {
            households: Households {
                position,
                cash: 10_000,
                inventories: Good::food([0, 0, 500]),
            }
            .seeds(1..=3),
            firms: [Good::Construction, Good::Bread, Good::Flour]
                .into_iter()
                .zip(1..)
                .map(|(good, owner)| FirmSeed {
                    identity: Identity(1000 + owner),
                    position,
                    owner: Identity(owner),
                    good,
                    cash: 1_000_000,
                    inventories: PerGood::default(),
                    capacity: 1,
                    technique,
                    wage: 1,
                    price: 100,
                })
                .collect(),
        });
        let scenario = Scenario::new(config)?;
        let mut initial = scenario.initial()?;
        let [builder, baker, miller] = [3, 4, 5];
        for site in [builder, baker, miller] {
            for (field, value) in [
                (Field::EnterpriseStatus, EnterpriseState::Forming as u64),
                (
                    Field::ProjectStatus,
                    property::ProjectStatus::Building as u64,
                ),
                (Field::ConstructionRemaining, WORK),
                (Field::ConstructionDaysRemaining, 1),
                (Field::InstalledCapital, 0),
            ] {
                initial.set(field, site, value);
            }
        }
        let mut simulation = resume_state(&scenario, &initial)?;
        let state = run_days(&mut simulation, 30)?;
        assert_eq!(state.get(Field::ConstructionRemaining, builder), 0);
        assert_eq!(state.get(Field::InstalledCapital, builder), WORK);
        assert_eq!(
            state.get(Field::EnterpriseStatus, builder),
            EnterpriseState::Operating as u64
        );
        for waiting in [baker, miller] {
            assert_eq!(state.get(Field::ConstructionRemaining, waiting), WORK);
            assert_eq!(
                state.get(Field::EnterpriseStatus, waiting),
                EnterpriseState::Forming as u64
            );
        }
    }
    Ok(())
}

#[test]
fn explicit_partnership_shares_pay_exact_distributions_on_gpu() -> Result<()> {
    let mut config = ScenarioFixture::baseline(3, 7, Experiment::Concentrated)?
        .without_home_production()
        .config();
    config.distribution_rate = PerMille::WHOLE;
    config.reserve = config.firm_cash - 1000;
    config.ownership = vec![Ownership::new(Ownership {
        firm: Identity(6),
        shares: vec![
            OwnershipShare {
                household: Identity(2),
                units: 750_000,
            },
            OwnershipShare {
                household: Identity(3),
                units: 250_000,
            },
        ],
    })?];
    let scenario = Scenario::new(config)?;
    let mut initial = scenario.initial()?;
    let bread = initial.get(Field::Bread, 0);
    initial.set(Field::Bread, 0, 0);
    initial.set(Field::Bread, 5, initial.get(Field::Bread, 5) + bread);
    let mut simulation = resume_state(&scenario, &initial)?;
    let state = next_day(&mut simulation)?;
    let profit = |row| {
        state
            .get(Field::BusinessClosingCash, row)
            .saturating_sub(state.get(Field::BusinessOpeningCash, row))
    };
    let bakery = profit(5);
    assert!(bakery > 0);
    assert_eq!(state.get(Field::Cash, 1), 5000 + bakery * 3 / 4 + profit(4));
    assert_eq!(state.get(Field::Cash, 2), 5000 + bakery / 4);
    assert_eq!(
        state.get(Field::Cash, 5),
        state.get(Field::BusinessClosingCash, 5) - bakery
    );
    Ok(())
}

fn transition_economy() -> Result<Scenario> {
    let mut config = ScenarioFixture::baseline(3, 91, Experiment::Baseline)?
        .stable_population()
        .without_famine()
        .retained_profits()
        .config();
    config.search_radius = 200;
    config.shipment_speed = 100;
    config.household_production = HouseholdProduction::industrial();
    let technique = Technique::new(60, 1, 1)?;
    config.population = Some(Population {
        households: Households {
            position: Position { x: 0, y: 0 },
            cash: 5000,
            inventories: PerGood::default(),
        }
        .seeds(1..=3),
        firms: [400, 700, 900]
            .into_iter()
            .enumerate()
            .map(|(index, x)| FirmSeed {
                identity: Identity(4 + index as u64),
                position: Position { x, y: 0 },
                owner: Identity(1),
                good: Good::Bread,
                cash: 0,
                inventories: Good::food([0, 0, if index == 0 { 200 } else { 0 }]),
                capacity: 1,
                technique,
                wage: 1,
                price: 10,
            })
            .collect(),
    });
    Scenario::new(config)
}

#[test]
fn repeated_migration_preserves_accounts_and_rebuilds_market_access() -> Result<()> {
    use bad_econ_simulation::runtime::SimulationCommand;
    let scenario = transition_economy()?;
    let mut simulation = simulate(&scenario)?;
    let mut state = run_days(&mut simulation, 7)?;
    assert_eq!(state.actors.at(0).position.x, 400);
    let bread = state.get(Field::Bread, 3);
    state.set(Field::Bread, 3, 0);
    state.set(Field::Bread, 5, bread);
    let cash = state.initial_cash;
    simulation.command(SimulationCommand::Restore(Box::new(Checkpoint::new(
        &scenario, &state,
    )?)))?;
    let mut observed_second_move = false;
    for _ in 0..25 {
        let state = next_day(&mut simulation)?;
        observed_second_move |= state.actors.at(0).position.x == 400
            && state.get(Field::MoveDue, 0) > 0
            && state.get(Field::MoveX, 0) == 900;
        if state.get(Field::MoveDue, 0) > 0 && state.get(Field::PreviousX, 0) == 400 {
            assert_eq!(state.get(Field::Hours, 0), 0);
        }
    }
    assert!(observed_second_move);
    assert_eq!(simulation.download()?.actors.at(0).position.x, 900);
    assert_eq!(simulation.snapshot.cash, cash);
    simulation.checkpoint()?.restore()?;
    Ok(())
}

#[test]
fn liquidation_distributes_assets_and_deliveries_by_shares_without_reusing_identity() -> Result<()>
{
    use bad_econ_domain::enterprise::EnterpriseState;
    use bad_econ_simulation::runtime::SimulationCommand;
    let mut config = transition_economy()?.config().clone();
    config.shipment_speed = 10;
    config.ownership = vec![Ownership::new(Ownership {
        firm: Identity(4),
        shares: vec![
            OwnershipShare {
                household: Identity(1),
                units: 500_000,
            },
            OwnershipShare {
                household: Identity(2),
                units: 500_000,
            },
        ],
    })?];
    let population = config.population.as_mut().unwrap();
    for household in &mut population.households {
        household.cash = 0;
    }
    for (index, firm) in population.firms.iter_mut().enumerate() {
        firm.owner = Identity(index as u64 + 1);
    }
    population.firms[0].inventories = PerGood::default();
    population.firms[0].inventories[Good::Tools] = 5;
    population.firms[0].inventories[Good::Bread] = 7;
    let scenario = Scenario::new(config)?;
    let mut state = scenario.initial()?;
    state.day = 26;
    state.set(Field::Bread, 3, 0);
    let slot = 28 % scenario.ring();
    let delivery = scenario.layout().column(LayoutColumn::Shipment {
        good: Good::Bread,
        slot,
    });
    state.set(delivery, 3, 7);
    state.set(StateColumn::Transit(Good::Bread), 3, 7);
    state.set(Field::Transit, 3, 7);
    state.set(Field::EnterpriseStatus, 3, EnterpriseState::Dormant as u64);
    state.set(Field::IdleDays, 3, 89);
    let next_identity = state.next_identity;
    let mut simulation = simulate(&scenario)?;
    simulation.command(SimulationCommand::Restore(Box::new(Checkpoint::new(
        &scenario, &state,
    )?)))?;
    let closed = next_day(&mut simulation)?;
    assert_eq!(
        closed.get(Field::EnterpriseStatus, 3),
        EnterpriseState::Closed as u64
    );
    assert_eq!(closed.get(Field::Tools, 0), 2);
    assert_eq!(closed.get(Field::Tools, 1), 3);
    assert_eq!(closed.get(Field::Transit, 0), 3);
    assert_eq!(closed.get(Field::Transit, 1), 4);
    assert_eq!(closed.get(Field::Transit, 3), 0);
    assert_eq!(closed.next_identity, next_identity);
    simulation.checkpoint()?.restore()?;
    let state = next_day(&mut simulation)?;
    assert_eq!(state.get(Field::InvestmentFirm, 0), 0);
    let state = next_day(&mut simulation)?;
    assert_eq!(state.get(Field::Transit, 0), 0);
    Ok(())
}
