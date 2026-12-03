use super::support;
use anyhow::Result;
use bad_econ::domain::ActorKind;
use bad_econ::domain::PerMille;
use bad_econ::{
    domain::{
        property::{ProjectStatus, PropertyConfig, PropertyRegion, PropertySnapshot},
        *,
    },
    simulation::Simulation,
};

fn rentals() -> Result<ScenarioConfig> {
    let mut config = Scenario::baseline(8, 42, Experiment::Concentrated)?
        .config()
        .clone();
    config.economy = Economy::Industrial;
    config.firms = 3;
    config.expansion = enterprise::ExpansionPolicy {
        small_business_per_mille: PerMille::WHOLE,
        industrial_per_mille: PerMille::WHOLE,
    };
    config.prices = [1; 3];
    config.coverage = 2;
    config.forecast_weight = 0;
    config.distribution_rate = 0;
    config.behavior.price_response = PerMille::ZERO;
    config.entrepreneurship.interested_per_mille = PerMille::ZERO;
    config.rent = Some(RentPolicy {
        household_daily: 10,
        firm_daily: 10,
    });
    config.demography.annual_births_per_million_fertile_women = 0;
    config.demography.mortality.background_annual_ppm = [0; 5];
    config.demography.mortality.occupational_annual_ppm = [0; Good::COUNT];
    let mut materials = [0; Good::COUNT];
    materials[Good::Wood as usize - 1] = 100;
    materials[Good::Tools as usize - 1] = 100;
    config.population = Some(Population {
        households: (1..=8)
            .map(|identity| HouseholdSeed {
                identity,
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
                identity: 101,
                position: Position { x: 250, y: 250 },
                owner: 2,
                good: Good::Construction,
                cash: 1000,
                inventories: materials,
                capacity: 1,
                technique: Technique::new(60, 1, 20)?,
                wage: 1,
                price: Good::Construction.initial_price(),
            },
            FirmSeed {
                identity: 102,
                position: Position { x: 250, y: 250 },
                owner: 2,
                good: Good::Grain,
                cash: 1000,
                inventories: [0; Good::COUNT],
                capacity: 1,
                technique: Technique::new(60, 0, 1)?,
                wage: 1,
                price: 1,
            },
            FirmSeed {
                identity: 103,
                position: Position { x: 250, y: 250 },
                owner: 1,
                good: Good::Housing,
                cash: 30_000,
                inventories: [0; Good::COUNT],
                capacity: 0,
                technique: Technique::housing(8)?,
                wage: 1,
                price: 10,
            },
        ],
    });
    Ok(config)
}

fn region(plots: u32) -> PropertyConfig {
    PropertyConfig {
        regions: vec![PropertyRegion {
            lower: Position { x: 0, y: 0 },
            upper: Position { x: 1000, y: 1000 },
            plots,
            landowner: 1,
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
    config.distribution_rate = 1000;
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
        household.inventories[Good::Bread as usize - 1] = 500;
    }
    let scenario = Scenario::new(config)?;
    let landlord = scenario.index_of(103).unwrap();
    let contractor = scenario.index_of(101).unwrap();
    let good = Good::Construction as usize - 1;
    for starting_days in [0, u64::from(landlords::MAINTENANCE_DAYS)] {
        let mut initial = scenario.initial()?;
        initial.set(Field::OccupiedPlots, landlord, 3);
        initial.set(Field::MaintenanceDays, landlord, starting_days);
        let mut simulation = Simulation::from_checkpoint(
            Checkpoint::new(&scenario, &initial)?,
            support::device(64)?,
        )?;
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
    let landlord = scenario.index_of(103).unwrap();
    let mut initial = scenario.initial()?;
    initial.set(Field::OccupiedPlots, landlord, 3);
    initial.set(Field::MaintenanceDays, landlord, 0);
    let mut simulation =
        Simulation::from_checkpoint(Checkpoint::new(&scenario, &initial)?, support::device(64)?)?;
    for completed in 1..=3 {
        simulation.advance()?;
        let state = simulation.download()?;
        let good = Good::Construction as usize - 1;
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
        identity: 103 + index,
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
            x: household.identity as u32 * 71,
            y: 150 + household.identity as u32 * 21,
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
            ActorKind::Firm(_) => actor.owner as usize,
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
        assert_eq!(ordered.get(Field::ConstructionRemaining, 10), 20);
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
            let good = Good::Construction as usize - 1;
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
        assert_eq!(
            simulation.snapshot.used[Good::Construction as usize - 1],
            20
        );
        assert!(completed.get(Field::Cash, 8) > initial.get(Field::Cash, 8));
        assert_eq!(
            simulation.snapshot,
            ObservationSnapshot::from_state(&scenario, &completed)?
        );
        let inspection = InspectionRequest::new(103, &scenario)?;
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
