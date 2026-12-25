use super::fixtures::*;
use anyhow::{Context, Result};
use bad_econ_domain::landlords::RentalRegistry;
use bad_econ_domain::*;

fn unit_upkeep(homes: u32) -> Technique {
    Technique {
        labor_minutes: 0,
        input_ticks: InputTicks::each(1),
        output_ticks: homes,
        crew: Technique::SINGLE,
    }
}

fn rentals() -> Result<ScenarioConfig> {
    let mut config = ScenarioFixture::baseline(8, 42, Experiment::Concentrated)?
        .stable_population()
        .retained_profits()
        .fixed_forecasts()
        .without_entrepreneurs()
        .fixed_prices()
        .config();
    config.economy = Economy::Industrial;
    config.firms = 3;
    config.expansion = enterprise::ExpansionPolicy {
        small_business_per_mille: PerMille::WHOLE,
        industrial_per_mille: PerMille::WHOLE,
    };
    config.prices = [1; 3];
    config.coverage = 2;
    config.rent = Some(RentPolicy {
        household_daily: 10,
        firm_daily: 10,
    });
    let mut materials = PerGood::default();
    materials[Good::Wood] = 100;
    materials[Good::Tools] = 100;
    config.population = Some(Population {
        households: (1..=8)
            .map(|identity| HouseholdSeed {
                identity: Identity(identity),
                position: Position { x: 250, y: 250 },
                cash: match identity {
                    1 => 3000,
                    _ => 1000,
                },
                inventories: Good::food([0, 0, 100]),
                fatigue: 0,
            })
            .collect(),
        firms: vec![
            FirmSeed {
                identity: Identity(101),
                position: Position { x: 250, y: 250 },
                owner: Identity(2),
                good: Good::Construction,
                cash: 1000,
                inventories: materials,
                capacity: 1,
                technique: Technique::new(60, 1, 20)?,
                wage: 1,
                price: Good::Construction.initial_price(),
            },
            FirmSeed {
                identity: Identity(102),
                position: Position { x: 250, y: 250 },
                owner: Identity(2),
                good: Good::Grain,
                cash: 1000,
                inventories: PerGood::default(),
                capacity: 1,
                technique: Technique::new(60, 0, 1)?,
                wage: 1,
                price: 1,
            },
            FirmSeed {
                identity: Identity(103),
                position: Position { x: 250, y: 250 },
                owner: Identity(1),
                good: Good::Housing,
                cash: 30_000,
                inventories: PerGood::default(),
                capacity: 0,
                technique: Technique::housing(8)?,
                wage: 1,
                price: 10,
            },
        ],
    });
    Ok(config)
}

#[test]
fn homes_beyond_an_hour_stay_empty_while_near_landlords_build_for_turned_away_tenants_on_gpu()
-> Result<()> {
    let mut config = two_landlords(16, 1)?;
    config.population.as_mut().context("population")?.firms[2].cash = 1_000_000;
    let scenario = Scenario::new(config)?;
    let Row(near) = scenario.row_of(Identity(103)).context("near landlord")?;
    let Row(far) = scenario.row_of(Identity(104)).context("far landlord")?;
    let mut initial = scenario.initial()?;
    for landlord in [near, far] {
        initial.set(Field::OccupiedPlots, landlord, 1);
    }
    let mut simulation = resume_state(&scenario, &initial)?;
    let state = next_day(&mut simulation)?;
    let turned_away = state.get(Field::Demand, near) - state.get(Field::Sales, near);
    let plots = turned_away.div_ceil(state.get(Field::OutputTicks, near));
    assert!(plots > 0);
    assert_eq!(
        state.get(Field::ConstructionRemaining, near) + state.get(Field::RequestedWork, near),
        plots * u64::from(property::CONSTRUCTION_WORK_PER_PLOT)
    );
    assert_eq!(state.get(Field::ConstructionRemaining, far), 0);
    assert!(
        (0..scenario.population_rows())
            .all(|household| state.get(Field::Landlord, household) != far as u64 + 1)
    );
    assert_eq!(state.get(Field::Sales, far), 0);
    Ok(())
}

fn two_landlords(households: u64, commute_speed: u32) -> Result<ScenarioConfig> {
    let mut config = rentals()?;
    config.commute_speed = commute_speed;
    config.households = households as u32;
    config.firms = 4;
    let population = config.population.as_mut().context("population")?;
    population.households = Households {
        position: Position { x: 250, y: 250 },
        cash: 3000,
        inventories: Good::food([0, 0, 100]),
    }
    .seeds(1..=households);
    let mut far = population.firms[2].clone();
    far.identity = Identity(104);
    far.position = Position { x: 700, y: 700 };
    population.firms.push(far);
    Ok(config)
}

#[test]
fn households_rent_spare_homes_within_an_hour_of_work_on_gpu() -> Result<()> {
    let scenario = Scenario::new(two_landlords(16, 50)?)?;
    let Row(near) = scenario.row_of(Identity(103)).context("near landlord")?;
    let Row(far) = scenario.row_of(Identity(104)).context("far landlord")?;
    let mut initial = scenario.initial()?;
    for landlord in [near, far] {
        initial.set(Field::OccupiedPlots, landlord, 1);
    }
    let mut simulation = resume_state(&scenario, &initial)?;
    let state = next_day(&mut simulation)?;
    let households = 0..scenario.population_rows();
    let tenants = |landlord: usize| {
        households
            .clone()
            .filter(|&household| state.get(Field::Landlord, household) == landlord as u64 + 1)
            .count()
    };
    assert!(
        households
            .clone()
            .all(|household| state.get(Field::HousingAvailable, household)
                == state.get(Field::LivingMembers, household))
    );
    assert_eq!(tenants(near) + tenants(far), 16);
    assert!(tenants(far) > 0);
    assert!(state.get(Field::RentalIncome, near) > 0);
    assert!(state.get(Field::RentalIncome, far) > 0);
    Ok(())
}

#[test]
fn household_rent_funds_contractor_upkeep_from_empty_cash_on_gpu() -> Result<()> {
    let mut config = rentals()?;
    config.expansion = NO_EXPANSION;
    config.distribution_rate = PerMille::WHOLE;
    config.demography.mortality.cold_daily_ppm_at_seven_days = 0;
    config.rent = Some(RentPolicy {
        household_daily: 1,
        firm_daily: 0,
    });
    let population = config.population.as_mut().unwrap();
    population.firms[0].price = 1200;
    population.firms[0].cash = 10_000;
    population.firms[2].cash = 0;
    population.firms[2].technique = unit_upkeep(8);
    for household in &mut population.households {
        household.inventories[Good::Bread] = 500;
    }
    let scenario = Scenario::new(config)?;
    let Row(landlord) = scenario.row_of(Identity(103)).unwrap();
    let Row(contractor) = scenario.row_of(Identity(101)).unwrap();
    let good = Good::Construction;
    for starting_days in [0, 20] {
        let mut initial = scenario.initial()?;
        initial.set(Field::OccupiedPlots, landlord, 3);
        initial.set(Field::MaintenanceDays, landlord, starting_days);
        let mut simulation = resume_state(&scenario, &initial)?;
        let quoted = run_days(&mut simulation, 2)?;
        assert_eq!(quoted.get(Field::Sales, landlord), 8);
        assert_eq!(quoted.get(Field::OperatingReserve, landlord), 1200);
        assert_eq!(
            quoted.get(Field::RentalIncome, landlord),
            quoted.get(Field::Cash, landlord)
        );
        let maintained = run_days(&mut simulation, 33)?;
        assert!(
            maintained.get(Field::MaintenanceDays, landlord) > 0,
            "starting days {starting_days}, rent {}, landlord cash {}, contractor cash {}",
            maintained.get(Field::RentalIncome, landlord),
            maintained.get(Field::Cash, landlord),
            maintained.get(Field::Cash, contractor)
        );
        assert_eq!(maintained.get(Field::MaintenanceWork, landlord), 0);
        assert_eq!(maintained.get(Field::Sales, landlord), 8);
        assert!(maintained.get(Field::RentalIncome, landlord) >= 1200);
        assert_eq!(maintained.get(StateColumn::Used(good), landlord), 1);
        assert_eq!(simulation.snapshot.inventories[good], 0);
        assert_eq!(simulation.snapshot.transit[good], 0);
        assert_eq!(simulation.snapshot.cash, initial.initial_cash);
    }
    Ok(())
}

#[test]
fn idle_builders_cut_their_price_by_the_unsold_share_on_gpu() -> Result<()> {
    let mut config = rentals()?;
    config.expansion = NO_EXPANSION;
    config.behavior.price_response = PerMille::WHOLE;
    config.population.as_mut().unwrap().firms[0].price = 1200;
    let scenario = Scenario::new(config)?;
    let Row(contractor) = scenario.row_of(Identity(101)).unwrap();
    let mut simulation = simulate(&scenario)?;
    let state = next_day(&mut simulation)?;
    assert_eq!(state.get(Field::Sales, contractor), 0);
    assert!(state.get(Field::FinishedToday, contractor) > 0);
    assert_eq!(state.get(Field::Price, contractor), 1141);
    Ok(())
}

#[test]
fn paid_maintenance_work_can_span_days_without_storing_construction_on_gpu() -> Result<()> {
    let mut config = rentals()?;
    config.expansion = NO_EXPANSION;
    let firms = &mut config.population.as_mut().unwrap().firms;
    firms[0].technique = Technique::new(60, 1, 1)?;
    firms[2].technique = unit_upkeep(2);
    let scenario = Scenario::new(config)?;
    let Row(landlord) = scenario.row_of(Identity(103)).unwrap();
    let mut initial = scenario.initial()?;
    initial.set(Field::OccupiedPlots, landlord, 3);
    initial.set(Field::MaintenanceDays, landlord, 0);
    let mut simulation = resume_state(&scenario, &initial)?;
    for completed in 1..=3 {
        let state = next_day(&mut simulation)?;
        let good = Good::Construction;
        assert_eq!(simulation.snapshot.used[good], completed);
        assert_eq!(simulation.snapshot.inventories[good], 0);
        assert_eq!(simulation.snapshot.transit[good], 0);
        match completed {
            3 => {
                assert_eq!(state.get(Field::MaintenanceWork, landlord), 0);
                assert_eq!(
                    state.get(Field::MaintenanceDays, landlord),
                    u64::from(property::REPAIR_CYCLE_DAYS)
                );
            }
            _ => {
                assert_eq!(state.get(Field::MaintenanceWork, landlord), completed);
                assert_eq!(state.get(Field::MaintenanceDays, landlord), 0);
            }
        }
    }
    Ok(())
}

fn assert_same_rentals(revised: &RentalRegistry, rebuilt: &RentalRegistry) {
    assert!(revised.landlords().eq(rebuilt.landlords()));
    assert!(revised.tenancies().eq(rebuilt.tenancies()));
}

#[test]
fn revised_rentals_match_rebuilt_ones_as_firms_enter_and_move() -> Result<()> {
    for scenario in [
        Scenario::industrial(128, 42, Experiment::Baseline)?,
        Scenario::baseline(31, 42, Experiment::Concentrated)?,
    ] {
        let mut state = scenario.initial()?;
        let mut cached = RentalRegistry::new(&scenario, &state.actors);
        for step in 0..4u32 {
            let previous = state.actors.clone();
            let mut changes = (1..8).collect::<Vec<_>>();
            for tenant in 1..8 {
                let mut actor = state.actors.at(tenant);
                actor.position = Position {
                    x: 71 * tenant as u32 + 11 * step,
                    y: 97 * tenant as u32 + 17 * step,
                };
                state.actors.set(tenant, actor);
            }
            let bread = state
                .actors
                .firm_indices()
                .find(|&index| state.actors.kind(index) == ActorKind::Firm(Good::Bread));
            if let Some(firm) = bread {
                let mut actor = state.actors.at(firm);
                actor.owner = Row(2 + step as usize);
                state.actors.set(firm, actor);
                changes.push(firm);
            }
            if step == 3 {
                let building = state
                    .actors
                    .firm_indices()
                    .find(|&index| state.actors.kind(index) == ActorKind::Firm(Good::Housing));
                if let Some(housing) = building {
                    let mut actor = state.actors.at(housing);
                    actor.position = Position { x: 999, y: 999 };
                    state.actors.set(housing, actor);
                    changes.push(housing);
                }
            }
            for offset in 0..12u32 {
                let kind = match (step, offset) {
                    (2, 0) => ActorKind::Firm(Good::Housing),
                    (_, 1) => ActorKind::Household,
                    _ => ActorKind::Firm(Good::Bread),
                };
                state.actors.extend([Actor {
                    identity: state.next_identity.actor(),
                    position: Position {
                        x: 50 + offset * 71,
                        y: 100 + step * 97,
                    },
                    kind,
                    owner: Row(2 + offset as usize),
                    capacity: 1,
                    establishments: Establishments::ONE,
                }]);
                state.next_identity = state
                    .next_identity
                    .advanced(1)
                    .context("rental identity capacity exhausted")?;
            }
            let compared = previous.rental_changes(&state.actors);
            let rebuilt = RentalRegistry::new(&scenario, &state.actors);
            for changes in [compared, changes] {
                let revised = cached
                    .revised(&scenario, &state.actors, changes)
                    .context("entries change the rentals")?;
                assert_same_rentals(&revised, &rebuilt);
            }
            cached = rebuilt;
        }
    }
    Ok(())
}

#[test]
fn moved_firms_rent_from_the_landlords_a_rebuilt_registry_names() -> Result<()> {
    let scenario = Scenario::industrial(1024, 42, Experiment::Baseline)?;
    let mut initial = scenario.initial()?;
    let (housing, firms) = initial
        .actors
        .firm_indices()
        .partition::<Vec<_>, _>(|&index| {
            initial.actors.kind(index) == ActorKind::Firm(Good::Housing)
        });
    assert!(housing.len() >= 2);
    let place = |actors: &mut ActorRows, index, position| {
        let actor = actors.at(index);
        actors.set(index, Actor { position, ..actor });
    };
    let near = Position { x: 0, y: 0 };
    let far = Position { x: 999, y: 999 };
    for (ordinal, &index) in housing.iter().enumerate() {
        place(
            &mut initial.actors,
            index,
            match ordinal {
                0 => near,
                _ => far,
            },
        );
    }
    for &index in &firms {
        place(&mut initial.actors, index, near);
    }
    let original = RentalRegistry::new(&scenario, &initial.actors);
    for count in [1, 3, firms.len()] {
        let mut actors = initial.actors.clone();
        for &index in &firms[..count] {
            place(&mut actors, index, far);
        }
        let changes = || firms[..count].iter().copied();
        let revised = original
            .revised(&scenario, &actors, changes().rev().chain(changes()))
            .context("firms moved")?;
        assert_same_rentals(&revised, &RentalRegistry::new(&scenario, &actors));
        assert_eq!(
            original
                .tenancies()
                .zip(revised.tenancies())
                .filter(|(before, after)| before != after)
                .count(),
            count
        );
    }
    let households = 0..initial.actors.first_firm();
    assert!(
        original
            .revised(&scenario, &initial.actors, households)
            .is_none()
    );
    Ok(())
}
