use super::fixtures::*;
use anyhow::Result;
use bad_econ_domain::{research::*, shifts::MAXIMUM_WORKDAY, *};
use bad_econ_simulation::runtime::SimulationCommand;

fn steelworks(coal: u64) -> Result<ScenarioConfig> {
    let mut config = ScenarioFixture::baseline(6, 42, Experiment::Concentrated)?
        .without_home_production()
        .inert_behavior()
        .retained_profits()
        .fixed_forecasts()
        .config();
    config.coverage = 30;
    config.resources = ResourceMap::Explicit { regions: vec![] };
    let position = Position { x: 0, y: 0 };
    let mut inventory = PerGood::default();
    inventory[Good::Iron] = 20;
    inventory[Good::Coal] = coal;
    config.population = Some(Population {
        households: Households {
            position,
            cash: 0,
            inventories: Good::food([0, 0, 30]),
        }
        .seeds(1..=6),
        firms: [Good::Steel, Good::Iron, Good::Coal]
            .into_iter()
            .enumerate()
            .map(|(index, good)| FirmSeed {
                identity: Identity(100 + index as u64),
                position,
                owner: Identity(index as u64 + 1),
                good,
                cash: match index {
                    0 => 100_000,
                    _ => 0,
                },
                inventories: match index {
                    0 => inventory,
                    _ => PerGood::default(),
                },
                capacity: 2,
                technique: Technique::new(60, u32::from(index == 0) * 2, 3).unwrap(),
                wage: 1,
                price: 350,
            })
            .collect(),
    });
    Ok(config)
}

#[test]
fn steel_requires_both_inputs_and_conserves_each_good_on_gpu() -> Result<()> {
    for coal in [0, 2, 20] {
        let scenario = Scenario::new(steelworks(coal)?)?;
        let mut simulation = simulate(&scenario)?;
        let state = next_day(&mut simulation)?;
        let packets = (coal / 2).min(2);
        assert_eq!(simulation.snapshot.produced[Good::Steel], packets * 3);
        assert_eq!(simulation.snapshot.used[Good::Iron], packets * 2);
        assert_eq!(simulation.snapshot.used[Good::Coal], packets * 2);
        assert_audited(&simulation, &state)?;
    }
    Ok(())
}

#[test]
fn a_steelworks_crew_produces_whole_batches_on_gpu() -> Result<()> {
    for (capacity, batches) in [(1, 0), (2, 1), (3, 1), (4, 2)] {
        let mut config = steelworks(20)?;
        let steelworks = &mut config.population.as_mut().unwrap().firms[0];
        steelworks.capacity = capacity;
        steelworks.technique = Technique::batch(60, 2, InputTicks::slots(3, 5), 4)?;
        let scenario = Scenario::new(config)?;
        let mut simulation = simulate(&scenario)?;
        let state = next_day(&mut simulation)?;
        assert_eq!(simulation.snapshot.produced[Good::Steel], batches * 4);
        assert_eq!(simulation.snapshot.used[Good::Iron], batches * 3);
        assert_eq!(simulation.snapshot.used[Good::Coal], batches * 5);
        assert_eq!(state.get(Field::BatchWork, 6), 0);
        assert_audited(&simulation, &state)?;
    }
    Ok(())
}

fn short_days(good: Good, limit: u32, capacity: u32, technique: Technique) -> Result<Scenario> {
    let mut config = steelworks(20)?;
    config.work_cap = 1_200;
    config.reserved_minutes = 240;
    config.legislation = config.legislation.enact(Statute::WorkdayLimit, limit)?;
    let works = &mut config.population.as_mut().unwrap().firms[0];
    works.good = good;
    works.capacity = capacity;
    works.technique = technique;
    good.inputs()
        .into_iter()
        .flatten()
        .for_each(|input| works.inventories[input] = 20);
    Scenario::new(config)
}

fn expect_shifts(scenario: Scenario, good: Good, days: &[ShiftDay]) -> Result<()> {
    let mut simulation = simulate(&scenario)?;
    for (index, &expected) in days.iter().enumerate() {
        let state = next_day(&mut simulation)?;
        let worked = ShiftDay {
            shift: state.shift_minutes(6),
            planned: state.get(Field::Plan, 6),
            vacant: state.get(Field::Slots, 6),
            produced: simulation.snapshot.produced[good],
            banked: state.get(Field::BatchWork, 6),
        };
        assert_eq!(worked, expected, "day {}", index + 1);
        assert_audited(&simulation, &state)?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ShiftDay {
    shift: u64,
    planned: u64,
    vacant: u64,
    produced: u64,
    banked: u64,
}

#[test]
fn ironworks_run_day_and_night_so_the_next_shift_finishes_the_batch_on_gpu() -> Result<()> {
    let technique = Technique::batch(720, 2, InputTicks::slots(3, 5), 4)?;
    expect_shifts(
        short_days(Good::Steel, 360, 2, technique)?,
        Good::Steel,
        &[4, 8].map(|produced| ShiftDay {
            shift: 360,
            planned: 4,
            vacant: 0,
            produced,
            banked: 0,
        }),
    )
}

#[test]
fn a_workshop_that_shuts_at_night_leaves_its_batch_for_the_morning_on_gpu() -> Result<()> {
    let technique = Technique::batch(600, 1, InputTicks::slots(1, 1), 4)?;
    let day = |produced, banked| ShiftDay {
        shift: 480,
        planned: 1,
        vacant: 0,
        produced,
        banked,
    };
    expect_shifts(
        short_days(Good::Tools, 480, 1, technique)?,
        Good::Tools,
        &[
            day(0, 480),
            day(4, 360),
            day(8, 240),
            day(12, 120),
            day(16, 0),
        ],
    )
}

#[test]
fn a_batch_longer_than_fourteen_hours_takes_more_than_one_shift_on_gpu() -> Result<()> {
    let technique = Technique::batch(1_000, 1, InputTicks::slots(1, 1), 4)?;
    let day = |produced, banked| ShiftDay {
        shift: 840,
        planned: 1,
        vacant: 0,
        produced,
        banked,
    };
    expect_shifts(
        short_days(Good::Tools, MAXIMUM_WORKDAY, 1, technique)?,
        Good::Tools,
        &[day(0, 840), day(4, 680), day(8, 520)],
    )
}

#[test]
fn a_batch_waits_for_the_next_shift_that_can_be_staffed_on_gpu() -> Result<()> {
    let technique = Technique::batch(720, 4, InputTicks::slots(3, 5), 4)?;
    expect_shifts(
        short_days(Good::Steel, 360, 4, technique)?,
        Good::Steel,
        &[
            ShiftDay {
                shift: 360,
                planned: 8,
                vacant: 2,
                produced: 0,
                banked: 2160,
            },
            ShiftDay {
                shift: 360,
                planned: 2,
                vacant: 0,
                produced: 4,
                banked: 0,
            },
        ],
    )
}

#[test]
fn machines_wear_by_the_batch_however_short_the_shifts_on_gpu() -> Result<()> {
    let mut config = steelworks(20)?;
    config.legislation = config.legislation.enact(Statute::WorkdayLimit, 360)?;
    config.population.as_mut().unwrap().firms[0].technique = Technique::new(480, 2, 3)?;
    config.research = Some(ResearchConfig {
        equipment: vec![Equipment {
            wear_per_packet: 10,
            maintenance_ticks: 1,
            ..equipment(Identity(100))
        }],
        ..Default::default()
    });
    let scenario = Scenario::new(config)?;
    let mut simulation = simulate(&scenario)?;
    for (batches, workers, banked) in [(1, 2, 240), (2, 1, 120), (3, 1, 0)] {
        let state = next_day(&mut simulation)?;
        assert_eq!(state.get(Field::Plan, 6), workers);
        assert_eq!(state.get(Field::BatchWork, 6), banked);
        assert_eq!(simulation.snapshot.produced[Good::Steel], batches * 3);
        assert_eq!(simulation.snapshot.research.remaining_service, 10 - batches);
    }
    Ok(())
}

#[test]
fn method_changes_preserve_old_shipments_and_count_equipment_packets_on_gpu() -> Result<()> {
    let mut config = steelworks(0)?;
    let firms = &mut config.population.as_mut().unwrap().firms;
    firms[0].good = Good::Tools;
    firms[0].inventories = PerGood::default();
    firms[0].inventories[Good::Wood] = 20;
    firms[1].inventories[Good::Iron] = 20;
    firms[2].good = Good::Steel;
    firms[2].technique = Technique::new(60, 2, 3)?;
    firms[2].inventories[Good::Steel] = 20;
    config.research = Some(ResearchConfig {
        labs: vec![ResearchLab {
            methods: vec![ProductionMethod::MachineTools],
            ..research_lab(Identity(100), Technology::Steelmaking)
        }],
        equipment: vec![equipment(Identity(100))],
        ..Default::default()
    });
    let scenario = Scenario::new(config)?;
    let mut simulation = simulate(&scenario)?;
    simulation.advance()?;
    assert_eq!(simulation.snapshot.transit[Good::Iron], 20);
    let checkpoint = simulation.checkpoint()?;
    let state = next_day(&mut simulation)?;
    assert_eq!(state.get(Field::Iron, 6), 20);
    assert_eq!(state.get(Field::Steel, 6), 0);
    assert_eq!(simulation.snapshot.transit[Good::Steel], 20);
    let expected = next_day(&mut simulation)?;
    assert_eq!(expected.get(Field::Produced, 6), 6);
    assert_eq!(expected.get(Field::Iron, 6), 20);
    assert_eq!(simulation.snapshot.used[Good::Iron], 0);
    assert_eq!(simulation.snapshot.used[Good::Steel], 2);
    assert_eq!(simulation.snapshot.research.remaining_service, 9);
    let mut restored = simulate(&scenario)?;
    restored.command(SimulationCommand::Restore(Box::new(checkpoint)))?;
    assert_eq!(run_days(&mut restored, 2)?, expected);
    Ok(())
}

#[test]
fn historical_mills_deliver_their_weekly_site_ratings_on_gpu() -> Result<()> {
    use bad_econ_domain::food::{FoodPolicy, MillCalibration};
    let mut config = ScenarioFixture::baseline(80, 42, Experiment::Concentrated)?
        .retained_profits()
        .fixed_forecasts()
        .without_entrepreneurs()
        .fixed_prices()
        .fixed_wages()
        .config();
    config.economy = Economy::Industrial;
    config.food = Some(FoodPolicy {
        milling: MillCalibration::Historical,
        ..FoodPolicy::industrial()
    });
    config.packet_minutes = 20;
    config.firms = 8;
    let position = Position { x: 500, y: 500 };
    let technique = Technique::new(20, 25, 20)?;
    let capacities = [1, 3, 4, 9, 4, 9, 4];
    let mut inventory = Good::food([200_000, 0, 0]);
    inventory[Good::Coal] = 100_000;
    inventory[Good::Tools] = 50;
    config.population = Some(Population {
        households: Households {
            position,
            cash: 10_000,
            inventories: Good::food([0, 0, 300]),
        }
        .seeds(1..=80),
        firms: capacities
            .into_iter()
            .enumerate()
            .map(|(i, capacity)| FirmSeed {
                identity: Identity(101 + i as u64),
                owner: Identity(i as u64 + 1),
                position,
                good: Good::Flour,
                cash: 10_000_000,
                inventories: match i {
                    6 => {
                        let mut unfueled = inventory;
                        unfueled[Good::Coal] = 0;
                        unfueled
                    }
                    _ => inventory,
                },
                capacity,
                technique,
                wage: 10,
                price: 300,
            })
            .chain(std::iter::once(FirmSeed {
                identity: Identity(108),
                owner: Identity(8),
                position,
                good: Good::Coal,
                cash: 0,
                inventories: {
                    let mut stock = PerGood::default();
                    stock[Good::Coal] = 100_000;
                    stock
                },
                capacity: enterprise::EnterpriseModel::DIRECT_SALE_CAPACITY,
                technique: Technique::new(20, 0, 1)?,
                wage: 1,
                price: 1,
            }))
            .collect(),
    });
    config.research = Some(ResearchConfig {
        labs: [1u64, 4, 5, 6]
            .into_iter()
            .map(|i| {
                adopted_lab(
                    Identity(101 + i),
                    Identity(i + 1),
                    ProductionMethod::SteamMilling,
                )
            })
            .collect(),
        ..Default::default()
    });
    let scenario = Scenario::new(config)?;
    let mut initial = simulate(&scenario)?.download()?;
    for i in 80..87 {
        initial.set(Field::Demand, i, 100_000);
    }
    let mut sim = resume_state(&scenario, &initial)?;
    let opening_week = next_day(&mut sim)?;
    assert_eq!(opening_week.get(Field::ActiveMethod, 86), 0);
    (1..3).try_for_each(|_| sim.advance())?;
    let mut sim = replica(&mut sim)?;
    let state = run_days(&mut sim, 4)?;
    let used = |good, firm| state.get(StateColumn::Used(good), firm);
    assert!(
        state.get(Field::Coal, 86) > 0,
        "the unfueled mill must buy coal for steam"
    );
    let rated = [2_000, 2_000, 10_000, 24_000, 22_400, 32_000];
    for (i, kg) in rated.into_iter().enumerate() {
        let firm = 80 + i;
        assert_eq!(state.get(Field::Produced, firm), kg, "mill {i}");
        assert_eq!(used(Good::Grain, firm), kg * 5 / 4);
        let expected = match i {
            4 | 5 => ProductionMethod::SteamMilling as u64,
            _ => 0,
        };
        assert_eq!(state.get(Field::ActiveMethod, firm), expected);
        assert_eq!(
            used(Good::Coal, firm),
            if expected > 0 { kg * 5 / 4 } else { 0 }
        );
    }
    Ok(())
}
