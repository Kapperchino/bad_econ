use super::fixtures::{ScenarioFixture, resume_state};
use anyhow::{Context, Result};
use bad_econ_compute::testing as support;
use bad_econ_domain::ActorKind;
use bad_econ_domain::PerMille;
use bad_econ_domain::landlords::{RentalChanges, RentalRefresh, RentalRegistry};
use bad_econ_domain::{
    property::{ProjectStatus, PropertyConfig, PropertyRegion, PropertySnapshot},
    *,
};
use bad_econ_simulation::Simulation;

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
fn willing_landlords_build_for_the_tenants_they_turn_away_on_gpu() -> Result<()> {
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
    simulation.advance()?;
    let state = simulation.download()?;
    let turned_away = state.get(Field::Demand, near) - state.get(Field::Sales, near);
    let plots = turned_away.div_ceil(state.get(Field::OutputTicks, near));
    assert!(plots > 0);
    assert_eq!(
        state.get(Field::ConstructionRemaining, near) + state.get(Field::RequestedWork, near),
        plots * u64::from(property::CONSTRUCTION_WORK_PER_PLOT)
    );
    assert_eq!(state.get(Field::ConstructionRemaining, far), 0);
    Ok(())
}

fn two_landlords(households: u64, commute_speed: u32) -> Result<ScenarioConfig> {
    let mut config = rentals()?;
    config.commute_speed = commute_speed;
    config.households = households as u32;
    config.firms = 4;
    let population = config.population.as_mut().context("population")?;
    population.households = (1..=households)
        .map(|identity| HouseholdSeed {
            identity: Identity(identity),
            position: Position { x: 250, y: 250 },
            cash: 3000,
            inventories: Good::food([0, 0, 100]),
            fatigue: 0,
        })
        .collect();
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
    simulation.advance()?;
    let state = simulation.download()?;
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
fn homes_beyond_an_hour_from_work_stay_empty_on_gpu() -> Result<()> {
    let scenario = Scenario::new(two_landlords(16, 1)?)?;
    let Row(near) = scenario.row_of(Identity(103)).context("near landlord")?;
    let Row(far) = scenario.row_of(Identity(104)).context("far landlord")?;
    let mut initial = scenario.initial()?;
    for landlord in [near, far] {
        initial.set(Field::OccupiedPlots, landlord, 1);
    }
    let mut simulation = resume_state(&scenario, &initial)?;
    simulation.advance()?;
    let state = simulation.download()?;
    assert!(
        (0..scenario.population_rows())
            .all(|household| state.get(Field::Landlord, household) != far as u64 + 1)
    );
    assert_eq!(state.get(Field::Sales, far), 0);
    assert!(
        state.get(Field::Demand, near) > state.get(Field::Sales, near),
        "{:?} {:?}",
        [
            Field::Sales,
            Field::Unfilled,
            Field::Demand,
            Field::Housing,
            Field::OccupiedPlots,
            Field::Price
        ]
        .map(|field| state.get(field, near)),
        (0..scenario.population_rows())
            .map(|household| (
                state.get(Field::LivingMembers, household),
                state.get(Field::HousingAvailable, household),
                state.get(Field::Landlord, household)
            ))
            .collect::<Vec<_>>()
    );
    Ok(())
}

fn region(plots: u32) -> PropertyConfig {
    PropertyConfig {
        regions: vec![PropertyRegion {
            lower: Position { x: 0, y: 0 },
            upper: Position { x: 1000, y: 1000 },
            plots,
            landowner: Identity(1),
        }],
        buildings: vec![],
        orders: vec![],
    }
}

#[test]
fn household_rent_funds_contractor_upkeep_from_empty_cash_on_gpu() -> Result<()> {
    let mut config = rentals()?;
    config.expansion = enterprise::ExpansionPolicy {
        small_business_per_mille: PerMille::ZERO,
        industrial_per_mille: PerMille::ZERO,
    };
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
    for household in &mut population.households {
        household.inventories[Good::Bread] = 500;
    }
    let scenario = Scenario::new(config)?;
    let Row(landlord) = scenario.row_of(Identity(103)).unwrap();
    let Row(contractor) = scenario.row_of(Identity(101)).unwrap();
    let good = Good::Construction;
    for starting_days in [0, u64::from(property::REPAIR_CYCLE_DAYS)] {
        let mut initial = scenario.initial()?;
        initial.set(Field::OccupiedPlots, landlord, 3);
        initial.set(Field::MaintenanceDays, landlord, starting_days);
        let mut simulation = resume_state(&scenario, &initial)?;
        for _ in 0..2 {
            simulation.advance()?;
        }
        let quoted = simulation.download()?;
        assert_eq!(quoted.get(Field::Price, landlord), 5);
        assert_eq!(quoted.get(Field::Sales, landlord), 8);
        assert_eq!(quoted.get(Field::OperatingReserve, landlord), 1200);
        assert_eq!(
            quoted.get(Field::RentalIncome, landlord),
            quoted.get(Field::Cash, landlord)
        );
        for _ in 0..33 {
            simulation.advance()?;
        }
        let maintained = simulation.download()?;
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
        assert_eq!(simulation.snapshot.used[good], 1);
        assert_eq!(simulation.snapshot.inventories[good], 0);
        assert_eq!(simulation.snapshot.transit[good], 0);
        assert_eq!(simulation.snapshot.cash, initial.initial_cash);
    }
    Ok(())
}

#[test]
fn landlords_value_upkeep_at_the_order_weighted_going_price_on_gpu() -> Result<()> {
    let mut config = rentals()?;
    config.expansion = enterprise::ExpansionPolicy {
        small_business_per_mille: PerMille::ZERO,
        industrial_per_mille: PerMille::ZERO,
    };
    config.rent = Some(RentPolicy {
        household_daily: 1,
        firm_daily: 0,
    });
    config.firms = 4;
    let population = config.population.as_mut().unwrap();
    population.firms[0].price = 1200;
    population.firms[2].cash = 0;
    let dearer = FirmSeed {
        identity: Identity(104),
        price: 3600,
        ..population.firms[0].clone()
    };
    population.firms.push(dearer);
    let scenario = Scenario::new(config)?;
    let Row(landlord) = scenario.row_of(Identity(103)).unwrap();
    let Row(cheaper) = scenario.row_of(Identity(101)).unwrap();
    let Row(dearer) = scenario.row_of(Identity(104)).unwrap();
    for (orders, rent) in [([0, 0], 5), ([30, 10], 8)] {
        let mut initial = scenario.initial()?;
        initial.set(Field::OccupiedPlots, landlord, 3);
        initial.set(Field::Demand, cheaper, orders[0]);
        initial.set(Field::Demand, dearer, orders[1]);
        let mut simulation = resume_state(&scenario, &initial)?;
        simulation.advance()?;
        assert_eq!(simulation.download()?.get(Field::Price, landlord), rent);
    }
    Ok(())
}

#[test]
fn idle_builders_cut_their_price_by_the_unsold_share_on_gpu() -> Result<()> {
    let mut config = rentals()?;
    config.expansion = enterprise::ExpansionPolicy {
        small_business_per_mille: PerMille::ZERO,
        industrial_per_mille: PerMille::ZERO,
    };
    config.behavior.price_response = PerMille::WHOLE;
    config.population.as_mut().unwrap().firms[0].price = 1200;
    let scenario = Scenario::new(config)?;
    let Row(contractor) = scenario.row_of(Identity(101)).unwrap();
    let mut simulation = resume_state(&scenario, &scenario.initial()?)?;
    simulation.advance()?;
    let state = simulation.download()?;
    assert_eq!(state.get(Field::Sales, contractor), 0);
    assert!(state.get(Field::FinishedToday, contractor) > 0);
    assert_eq!(state.get(Field::Price, contractor), 1141);
    Ok(())
}

#[test]
fn paid_maintenance_work_can_span_days_without_storing_construction_on_gpu() -> Result<()> {
    let mut config = rentals()?;
    config.expansion = enterprise::ExpansionPolicy {
        small_business_per_mille: PerMille::ZERO,
        industrial_per_mille: PerMille::ZERO,
    };
    let firms = &mut config.population.as_mut().unwrap().firms;
    firms[0].technique = Technique::new(60, 1, 1)?;
    firms[2].technique = Technique::housing(2)?;
    let scenario = Scenario::new(config)?;
    let Row(landlord) = scenario.row_of(Identity(103)).unwrap();
    let mut initial = scenario.initial()?;
    initial.set(Field::OccupiedPlots, landlord, 3);
    initial.set(Field::MaintenanceDays, landlord, 0);
    let mut simulation = resume_state(&scenario, &initial)?;
    for completed in 1..=3 {
        simulation.advance()?;
        let state = simulation.download()?;
        let good = Good::Construction;
        assert_eq!(simulation.snapshot.used[good], completed);
        assert_eq!(simulation.snapshot.inventories[good], 0);
        assert_eq!(simulation.snapshot.transit[good], 0);
        match completed {
            3 => {
                assert_eq!(state.get(Field::MaintenanceWork, landlord), 0);
                assert_eq!(state.get(Field::MaintenanceDays, landlord), 30);
            }
            _ => {
                assert_eq!(state.get(Field::MaintenanceWork, landlord), completed);
                assert_eq!(state.get(Field::MaintenanceDays, landlord), 0);
            }
        }
    }
    Ok(())
}

#[test]
fn indexed_rentals_preserve_nearest_buildings_and_cyclic_ties_on_gpu() -> Result<()> {
    let mut config = rentals()?;
    let population = config.population.as_mut().unwrap();
    let building = population.firms.pop().unwrap();
    population.firms.extend((0..17).map(|index| FirmSeed {
        identity: Identity(103 + index),
        position: match index % 4 {
            0 => Position { x: 200, y: 250 },
            1 => Position { x: 300, y: 250 },
            2 => Position { x: 250, y: 200 },
            _ => Position { x: 250, y: 300 },
        },
        ..building.clone()
    }));
    for household in population.households.iter_mut().skip(4) {
        household.position = Position {
            x: household.identity.0 as u32 * 71,
            y: 150 + household.identity.0 as u32 * 21,
        };
    }
    config.firms = population.firms.len() as u32;
    let scenario = Scenario::new(config)?;
    let initial = scenario.initial()?;
    let buildings = initial
        .actors
        .iter()
        .enumerate()
        .filter(|(_, actor)| actor.kind == ActorKind::Firm(Good::Housing))
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    let mut simulation = Simulation::new(scenario, support::device(64)?)?;
    simulation.advance()?;
    let state = simulation.download()?;
    for (index, actor) in initial
        .actors
        .iter()
        .enumerate()
        .filter(|(_, actor)| actor.kind != ActorKind::Firm(Good::Housing))
    {
        let household = match actor.kind {
            ActorKind::Household => index,
            ActorKind::Firm(_) => actor.owner.0,
        };
        let expected = buildings
            .iter()
            .copied()
            .cycle()
            .skip(household % buildings.len())
            .take(buildings.len())
            .min_by_key(|&building| {
                actor
                    .position
                    .distance(initial.actors.at(building).position)
            })
            .unwrap();
        assert_eq!(
            state.get(Field::Landlord, index),
            expected as u64 + 1,
            "tenant {index}"
        );
    }
    Ok(())
}

#[test]
fn rental_income_funds_paid_housing_and_replays_on_gpu() -> Result<()> {
    for property in [None, Some(region(14))] {
        let mut config = rentals()?;
        config.property = property;
        let scenario = Scenario::new(config)?;
        let initial = scenario.initial()?;
        let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
        simulation.advance()?;
        let ordered = simulation.download()?;
        assert_eq!(
            ordered.get(Field::RentalIncome, 10),
            100,
            "property {:?}, housing {}, plots {}, supply {}, household cash {}, bread {}, need {}, rent paid {}, arrears {}",
            scenario.config().property.is_some(),
            ordered.get(Field::Housing, 10),
            ordered.get(Field::OccupiedPlots, 10),
            ordered.get(Field::HousingAvailable, 0),
            ordered.get(Field::Cash, 0),
            ordered.get(Field::Bread, 0),
            ordered.get(Field::FoodNeed, 0),
            ordered.get(Field::RentTreasury, 0),
            ordered.get(Field::RentArrears, 0)
        );
        assert_eq!(
            ordered.get(Field::Cash, 10),
            initial.get(Field::Cash, 10) + 100
        );
        assert_eq!(
            ordered.get(Field::ConstructionRemaining, 10) + ordered.get(Field::RequestedWork, 10),
            20
        );
        assert_eq!(ordered.get(Field::OutputTicks, 10), 8);
        assert_eq!(ordered.get(Field::RentalIncome, 1), 0);
        for actor in 0..ordered.actors.len() {
            assert_eq!(ordered.get(Field::RentPending, actor), 0);
            assert_eq!(
                ordered.get(Field::Landlord, actor),
                match actor {
                    10 => 0,
                    _ => 11,
                }
            );
        }
        let encoded = serde_json::to_string(&simulation.checkpoint()?)?;
        let mut resumed =
            Simulation::from_checkpoint(serde_json::from_str(&encoded)?, support::device(64)?)?;
        for _ in 0..21 {
            simulation.advance()?;
            resumed.advance()?;
            assert_eq!(simulation.download()?, resumed.download()?);
            assert_eq!(simulation.snapshot.cash, initial.initial_cash);
            let good = Good::Construction;
            assert_eq!(simulation.snapshot.inventories[good], 0);
            assert_eq!(simulation.snapshot.transit[good], 0);
        }
        let completed = simulation.download()?;
        assert_eq!(
            completed.get(Field::ProjectStatus, 10),
            ProjectStatus::Completed as u64,
            "property {:?}, project {:?}, builder {:?}",
            scenario.config().property.is_some(),
            [
                Field::ConstructionRemaining,
                Field::Construction,
                Field::Transit,
                Field::Cash,
                Field::Purchased
            ]
            .map(|field| completed.get(field, 10)),
            [Field::Construction, Field::Price, Field::Sales].map(|field| completed.get(field, 8))
        );
        assert_eq!(completed.get(Field::ConstructionRemaining, 10), 0);
        assert_eq!(completed.get(Field::OccupiedPlots, 10), 2);
        assert_eq!(simulation.snapshot.used[Good::Construction], 20);
        assert!(completed.get(Field::Cash, 8) > initial.get(Field::Cash, 8));
        assert_eq!(
            simulation.snapshot,
            ObservationSnapshot::from_state(&scenario, &completed)?
        );
        let inspection = InspectionRequest::new(Identity(103), &scenario)?;
        let inspected = simulation.inspect(inspection.clone())?;
        assert_eq!(
            inspected,
            Inspection::from_state(&scenario, &completed, &inspection)?
        );
        assert_eq!(inspected.rental_business.unwrap().homes, 16);
        if let Some(property) = PropertySnapshot::from_state(&scenario, &completed)? {
            assert_eq!(property.regions[0].housing, 2);
            assert_eq!(property.regions[0].reserved, 0);
        }
    }
    Ok(())
}

#[test]
fn rental_growth_preserves_assignments_and_sorted_tenants_after_gpu_days() -> Result<()> {
    let device = support::device(64)?;
    for scenario in [
        Scenario::industrial(128, 42, Experiment::Baseline)?,
        Scenario::baseline(31, 42, Experiment::Concentrated)?,
    ] {
        let mut simulation = Simulation::new(scenario.clone(), device.clone())?;
        simulation.advance()?;
        let mut state = simulation.download()?;
        let mut cached = RentalRegistry::new(&scenario, &state);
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
                }]);
                state.next_identity = state
                    .next_identity
                    .advanced(1)
                    .context("rental identity capacity exhausted")?;
            }
            let selected = cached.updated(
                &scenario,
                &previous,
                &state,
                RentalChanges::Selected(&changes),
            );
            cached = cached.updated(&scenario, &previous, &state, RentalChanges::Compared);
            assert_eq!(selected.assignments, cached.assignments, "step {step}");
            assert_eq!(selected.words(), cached.words(), "step {step}");
            let rebuilt = RentalRegistry::new(&scenario, &state);
            assert_eq!(cached.assignments, rebuilt.assignments, "step {step}");
            assert_eq!(cached.words(), rebuilt.words(), "step {step}");
            assert!(
                cached
                    .accounts
                    .iter()
                    .all(|account| account.tenants.is_sorted())
            );
        }
    }
    Ok(())
}

#[test]
fn sparse_and_dense_rental_moves_match_rebuilt_assignments_after_gpu_days() -> Result<()> {
    let scenario = Scenario::industrial(1024, 42, Experiment::Baseline)?;
    let device = support::device(64)?;
    let mut simulation = Simulation::new(scenario.clone(), device)?;
    simulation.advance()?;
    let mut initial = simulation.download()?;
    let housing = initial
        .actors
        .firm_indices()
        .filter(|&index| initial.actors.kind(index) == ActorKind::Firm(Good::Housing))
        .collect::<Vec<_>>();
    assert!(housing.len() >= 2);
    for (ordinal, &index) in housing.iter().enumerate() {
        let mut actor = initial.actors.at(index);
        actor.position = match ordinal {
            0 => Position { x: 0, y: 0 },
            _ => Position { x: 999, y: 999 },
        };
        initial.actors.set(index, actor);
    }
    for index in 0..scenario.config().households as usize {
        let mut actor = initial.actors.at(index);
        actor.position = Position { x: 0, y: 0 };
        initial.actors.set(index, actor);
    }
    let original = RentalRegistry::new(&scenario, &initial);
    for count in [0usize, 3, 255, 256, 513] {
        let mut state = initial.clone();
        for index in 0..count {
            let mut actor = state.actors.at(index);
            actor.position = Position { x: 999, y: 999 };
            state.actors.set(index, actor);
        }
        let rebuilt = RentalRegistry::new(&scenario, &state);
        let changes = (0..count).rev().chain(0..count).collect::<Vec<_>>();
        let selected = original.updated(
            &scenario,
            &initial.actors,
            &state,
            RentalChanges::Selected(&changes),
        );
        let compared =
            original.updated(&scenario, &initial.actors, &state, RentalChanges::Compared);
        assert_eq!(selected.assignments, compared.assignments, "moves {count}");
        assert_eq!(selected.words(), compared.words(), "moves {count}");
        assert_eq!(
            original
                .assignments
                .iter()
                .zip(&rebuilt.assignments)
                .filter(|(before, after)| before != after)
                .count(),
            count
        );
        let mut cached = original.clone();
        let refresh = cached.refresh(&scenario, &state, (0..count).rev().chain(0..count));
        match (count, refresh) {
            (0, RentalRefresh::Current) | (1.., RentalRefresh::Changed) => (),
            _ => panic!("rental refresh classification changed"),
        }
        assert_eq!(cached.assignments, rebuilt.assignments, "moves {count}");
        assert_eq!(cached.words(), rebuilt.words(), "moves {count}");
        assert!(
            cached
                .accounts
                .iter()
                .all(|account| account.tenants.is_sorted())
        );
    }
    Ok(())
}
