use super::support;
use bad_econ::domain::PerMille;

use anyhow::Result;
use bad_econ::{
    domain::{research::*, *},
    runtime::SimulationCommand,
    simulation::Simulation,
};

fn steelworks(coal: u64) -> Result<ScenarioConfig> {
    let mut config = Scenario::baseline(6, 42, Experiment::Concentrated)?
        .config()
        .clone();
    config.coverage = 30;
    config.resources = ResourceMap::Explicit { regions: vec![] };
    config.forecast_weight = 0;
    config.distribution_rate = 0;
    config.behavior = BehaviorPolicy {
        work_fatigue: PerMille::ZERO,
        rest_recovery: PerMille::ZERO,
        wage_increment: 0,
        price_response: PerMille::ZERO,
    };
    let position = Position { x: 0, y: 0 };
    let mut inventory = [0; Good::COUNT];
    inventory[Good::Iron as usize - 1] = 20;
    inventory[Good::Coal as usize - 1] = coal;
    config.population = Some(Population {
        households: (1..=6)
            .map(|identity| HouseholdSeed {
                identity,
                position,
                cash: 0,
                inventories: Good::food([0, 0, 30]),
                fatigue: 0,
            })
            .collect(),
        firms: [Good::Steel, Good::Iron, Good::Coal]
            .into_iter()
            .enumerate()
            .map(|(index, good)| FirmSeed {
                identity: 100 + index as u64,
                position,
                owner: index as u64 + 1,
                good,
                cash: match index {
                    0 => 100_000,
                    _ => 0,
                },
                inventories: match index {
                    0 => inventory,
                    _ => [0; Good::COUNT],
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

fn research_lab() -> ResearchLab {
    ResearchLab {
        owner: 100,
        researcher: 1,
        discovered: 0,
        mastered: 0,
        permitted: Technology::Steelmaking as u32,
        adopted: 0,
        consent: ResearchConsent::Granted,
        production_requirements: 0,
        adoption: AdoptionPolicy::MasterAndAdoptPermitted,
        methods: vec![ProductionMethod::BessemerProcess],
        projects: vec![ResearchProject {
            identity: 900,
            prerequisites: 0,
            outcomes: Technology::Steelmaking as u32,
            inputs: [0; Good::COUNT],
            labor_minutes: 30,
            minimum_effort: 1,
            pioneer_effort: 1,
            capacity: 1000,
            relatedness: 1000,
            shape: 1,
            exposure: 0,
            exposure_signal: 1000,
        }],
    }
}

#[test]
fn steel_requires_both_inputs_and_conserves_each_good_on_gpu() -> Result<()> {
    for coal in [0, 2, 20] {
        let scenario = Scenario::new(steelworks(coal)?)?;
        let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
        simulation.advance()?;
        let packets = (coal / 2).min(2);
        assert_eq!(
            simulation.snapshot.produced[Good::Steel as usize - 1],
            packets * 3
        );
        assert_eq!(
            simulation.snapshot.used[Good::Iron as usize - 1],
            packets * 2
        );
        assert_eq!(
            simulation.snapshot.used[Good::Coal as usize - 1],
            packets * 2
        );
        let state = simulation.download()?;
        assert_eq!(
            simulation.snapshot,
            ObservationSnapshot::from_state(&scenario, &state)?
        );
    }
    Ok(())
}

#[test]
fn method_changes_preserve_old_shipments_and_count_equipment_packets_on_gpu() -> Result<()> {
    let mut config = steelworks(0)?;
    let firms = &mut config.population.as_mut().unwrap().firms;
    firms[0].good = Good::Tools;
    firms[0].inventories = [0; Good::COUNT];
    firms[0].inventories[Good::Wood as usize - 1] = 20;
    firms[1].inventories[Good::Iron as usize - 1] = 20;
    firms[2].good = Good::Steel;
    firms[2].technique = Technique::new(60, 2, 3)?;
    firms[2].inventories[Good::Steel as usize - 1] = 20;
    let mut lab = research_lab();
    lab.methods = vec![ProductionMethod::MachineTools];
    config.research = Some(ResearchConfig {
        labs: vec![lab],
        equipment: vec![Equipment {
            firm: 100,
            remaining_service: 10,
            condition: 1000,
            nameplate: 2,
            downtime: 0,
            wear_per_packet: 0,
            maintenance_good: Good::Tools,
            maintenance_ticks: 0,
            restoration_per_tick: 0,
        }],
        ..Default::default()
    });
    let scenario = Scenario::new(config)?;
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    simulation.advance()?;
    assert_eq!(simulation.snapshot.transit[Good::Iron as usize - 1], 20);
    let checkpoint = simulation.checkpoint()?;
    simulation.advance()?;
    let state = simulation.download()?;
    assert_eq!(state.get(Field::Iron, 6), 20);
    assert_eq!(state.get(Field::Steel, 6), 0);
    assert_eq!(simulation.snapshot.transit[Good::Steel as usize - 1], 20);
    simulation.advance()?;
    let expected = simulation.download()?;
    assert_eq!(expected.get(Field::Produced, 6), 12);
    assert_eq!(expected.get(Field::Iron, 6), 20);
    assert_eq!(simulation.snapshot.used[Good::Iron as usize - 1], 0);
    assert_eq!(simulation.snapshot.used[Good::Steel as usize - 1], 4);
    assert_eq!(simulation.snapshot.research.remaining_service, 8);
    let mut restored = Simulation::new(scenario, support::device(64)?)?;
    restored.command(SimulationCommand::Restore(Box::new(checkpoint)))?;
    restored.advance()?;
    restored.advance()?;
    assert_eq!(restored.download()?, expected);
    Ok(())
}

#[test]
fn historical_mills_deliver_their_weekly_site_ratings_on_gpu() -> Result<()> {
    use bad_econ::domain::food::{FoodPolicy, MillCalibration};
    let mut config = Scenario::baseline(80, 42, Experiment::Concentrated)?
        .config()
        .clone();
    config.economy = Economy::Industrial;
    config.food = Some(FoodPolicy {
        milling: MillCalibration::Historical,
        ..FoodPolicy::industrial()
    });
    config.packet_minutes = 20;
    config.firms = 8;
    config.forecast_weight = 0;
    config.distribution_rate = 0;
    config.entrepreneurship.interested_per_mille = PerMille::ZERO;
    config.behavior.wage_increment = 0;
    config.behavior.price_response = PerMille::ZERO;
    let position = Position { x: 500, y: 500 };
    let capacities = [1, 19, 20, 50, 20, 50, 20];
    let mut inventory = Good::food([200_000, 0, 0]);
    inventory[Good::Coal as usize - 1] = 100_000;
    inventory[Good::Tools as usize - 1] = 50;
    config.population = Some(Population {
        households: (1..=80)
            .map(|identity| HouseholdSeed {
                identity,
                position,
                cash: 10_000,
                inventories: Good::food([0, 0, 300]),
                fatigue: 0,
            })
            .collect(),
        firms: capacities
            .into_iter()
            .enumerate()
            .map(|(i, capacity)| FirmSeed {
                identity: 101 + i as u64,
                owner: i as u64 + 1,
                position,
                good: Good::Flour,
                cash: 10_000_000,
                inventories: match i {
                    6 => {
                        let mut unfueled = inventory;
                        unfueled[Good::Coal as usize - 1] = 0;
                        unfueled
                    }
                    _ => inventory,
                },
                capacity,
                technique: Technique {
                    labor_minutes: 20,
                    input_ticks: 25,
                    output_ticks: 20,
                },
                wage: 10,
                price: 300,
            })
            .chain(std::iter::once(FirmSeed {
                identity: 108,
                owner: 8,
                position,
                good: Good::Coal,
                cash: 0,
                inventories: {
                    let mut stock = [0; Good::COUNT];
                    stock[Good::Coal as usize - 1] = 100_000;
                    stock
                },
                capacity: 1,
                technique: Technique::new(20, 0, 1)?,
                wage: 1,
                price: 1,
            }))
            .collect(),
    });
    let steam = Technology::SteamPower as u32;
    config.research = Some(ResearchConfig {
        labs: [1u64, 4, 5, 6]
            .into_iter()
            .map(|i| ResearchLab {
                owner: 101 + i,
                researcher: i + 1,
                discovered: steam,
                mastered: steam,
                permitted: steam,
                adopted: steam,
                methods: vec![ProductionMethod::SteamMilling],
                projects: Vec::new(),
                adoption: AdoptionPolicy::Manual,
                production_requirements: 0,
                consent: ResearchConsent::Granted,
            })
            .collect(),
        ..Default::default()
    });
    let scenario = Scenario::new(config)?;
    let device = support::device(64)?;
    let mut initial = Simulation::new(scenario.clone(), device.clone())?.download()?;
    for i in 80..87 {
        initial.set(Field::Demand, i, 100_000);
    }
    let mut sim =
        Simulation::from_checkpoint(Checkpoint::new(&scenario, &initial)?, device.clone())?;
    sim.advance()?;
    let opening_week = sim.download()?;
    assert_eq!(opening_week.get(Field::ActiveMethod, 86), 0);
    for _ in 1..3 {
        sim.advance()?;
    }
    let mut sim = Simulation::from_checkpoint(sim.checkpoint()?, device)?;
    for _ in 3..7 {
        sim.advance()?;
    }
    let state = sim.download()?;
    let count = state.actors.len();
    let fuel_used = |firm| state.values[(USED_FIELDS + Good::Coal as usize - 1) * count + firm];
    assert!(
        fuel_used(86) > 0,
        "the unfueled mill must purchase coal and run on steam"
    );
    let rated = [2_000, 2_000, 10_000, 24_000, 32_000, 32_000];
    for (i, kg) in rated.into_iter().enumerate() {
        let firm = 80 + i;
        assert_eq!(state.get(Field::Produced, firm), kg, "mill {i}");
        assert_eq!(
            state.values[USED_FIELDS * state.actors.len() + firm],
            kg * 5 / 4
        );
        let expected = match i {
            4 | 5 => ProductionMethod::SteamMilling as u64,
            _ => 0,
        };
        assert_eq!(state.get(Field::ActiveMethod, firm), expected);
        assert_eq!(fuel_used(firm), if expected > 0 { kg * 5 / 4 } else { 0 });
    }
    Ok(())
}
