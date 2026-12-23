use super::fixtures::{ScenarioFixture, resume_state};
use anyhow::Result;
use bad_econ_compute::testing as support;
use bad_econ_domain::{
    enterprise::{EnterpriseState, ExpansionPolicy, HouseholdProduction, LandAccess, LandGrant},
    property::{
        ConstructionOrder, Development, ProjectStatus, PropertyConfig, PropertyRegion,
        PropertySnapshot,
    },
    research::{AdoptionPolicy, Consent, ResearchConfig, ResearchLab},
    *,
};
use bad_econ_simulation::Simulation;

fn development() -> Result<ScenarioConfig> {
    let mut config = ScenarioFixture::baseline(8, 42, Experiment::Concentrated)?
        .inert_behavior()
        .stable_population()
        .retained_profits()
        .fixed_forecasts()
        .without_entrepreneurs()
        .config();
    config.economy = Economy::Industrial;
    config.firms = 4;
    config.household_production = HouseholdProduction::industrial();
    config.coverage = 2;
    config.resources = ResourceMap::Explicit {
        regions: [Good::Grain, Good::Wood]
            .into_iter()
            .map(|good| {
                ResourceRegion::new(
                    good,
                    Position { x: 0, y: 0 },
                    Position { x: 1000, y: 1000 },
                    1000,
                )
            })
            .collect::<Result<_>>()?,
    };
    config.population = Some(Population {
        households: (1..=8)
            .map(|identity| HouseholdSeed {
                identity: Identity(identity),
                position: Position {
                    x: match identity {
                        7..=8 => 750,
                        _ => 250,
                    },
                    y: 250,
                },
                cash: 100_000,
                inventories: Good::food([100, 0, 100]),
                fatigue: 0,
            })
            .collect(),
        firms: [Good::Construction, Good::Grain, Good::Furniture, Good::Wood]
            .into_iter()
            .enumerate()
            .map(|(index, good)| {
                let mut inventories = PerGood::default();
                inventories[Good::Tools] = 40;
                inventories[Good::Wood] = 40;
                FirmSeed {
                    identity: Identity(101 + index as u64),
                    position: Position { x: 250, y: 250 },
                    owner: Identity(match index {
                        0 => 5,
                        _ => 1,
                    }),
                    good,
                    cash: 100_000,
                    inventories,
                    capacity: 2,
                    technique: Technique {
                        labor_minutes: 60,
                        input_ticks: bad_econ_domain::InputTicks::each(u32::from(
                            good.inputs()[0].is_some(),
                        )),
                        output_ticks: 2,
                        crew: bad_econ_domain::Technique::SINGLE,
                    },
                    wage: 1,
                    price: 100,
                }
            })
            .collect(),
    });
    config.land_access = Some(LandAccess {
        total_plots: 9,
        allocations: [2, 3, 4, 7]
            .into_iter()
            .map(|household| LandGrant {
                household: Identity(household),
                plots: match household {
                    7 => 3,
                    _ => 2,
                },
            })
            .collect(),
    });
    config.property = Some(PropertyConfig {
        regions: vec![
            PropertyRegion {
                lower: Position { x: 0, y: 0 },
                upper: Position { x: 500, y: 1000 },
                plots: 14,
                landowner: Identity(1),
            },
            PropertyRegion {
                lower: Position { x: 500, y: 0 },
                upper: Position { x: 1000, y: 1000 },
                plots: 5,
                landowner: Identity(7),
            },
        ],
        buildings: vec![],
        orders: [1, 102, 103]
            .into_iter()
            .map(|site| ConstructionOrder {
                landowner: Identity(1),
                site: Identity(site),
                plots: match site {
                    1 => 1,
                    _ => 2,
                },
                work: 6,
                development: match site {
                    1 => Development::Extension,
                    _ => Development::NewBuilding,
                },
            })
            .collect(),
    });
    Ok(config)
}

#[test]
fn unused_contractor_capacity_expires_without_using_wood_or_tools_on_gpu() -> Result<()> {
    let mut config = development()?;
    config.property.as_mut().unwrap().orders.clear();
    let scenario = Scenario::new(config)?;
    let Row(contractor) = scenario.row_of(Identity(101)).unwrap();
    let mut initial = scenario.initial()?;
    initial.set(Field::SafetyProvision, contractor, 750);
    let mut simulation = resume_state(&scenario, &initial)?;
    simulation.advance()?;
    let state = simulation.download()?;
    let good = Good::Construction;
    assert!(simulation.snapshot.produced[good] > 0);
    assert_eq!(
        simulation.snapshot.consumption[good],
        simulation.snapshot.produced[good]
    );
    assert_eq!(simulation.snapshot.inventories[good], 0);
    assert_eq!(simulation.snapshot.transit[good], 0);
    assert_eq!(state.get(Field::Used, contractor), 0);
    Ok(())
}

#[test]
fn contractors_build_housing_farms_and_factories_and_displace_only_local_farmers() -> Result<()> {
    let scenario = Scenario::new(development()?)?;
    let mut initial = scenario.initial()?;
    initial.day = 254;
    let mut simulation = resume_state(&scenario, &initial)?;
    simulation.advance()?;
    let first = simulation.download()?;
    for farmer in [1, 2, 3] {
        assert_eq!(first.get(Field::LandPlots, farmer), 0);
        assert_eq!(first.get(Field::DisplacedPlots, farmer), 2);
        assert_eq!(first.get(Field::CropWork, farmer), 0);
        assert_eq!(first.get(Field::Grain, farmer), 0);
        assert_eq!(
            first
                .values
                .at((USED_FIELDS + Good::Grain as usize - 1) * first.actors.len() + farmer),
            initial.get(Field::Grain, farmer)
        );
    }
    assert_eq!(first.get(Field::LandPlots, 6), 3);
    for household in [0, 4, 5, 6, 7] {
        assert_eq!(
            first.get(Field::Grain, household),
            initial.get(Field::Grain, household)
        );
    }
    assert!(simulation.snapshot.produced[Good::Construction] > 0);
    assert_eq!(simulation.snapshot.inventories[Good::Construction], 0);
    assert_eq!(simulation.snapshot.transit[Good::Construction], 0);
    assert!(simulation.snapshot.used[Good::Wood] > 0);
    assert!(simulation.snapshot.used[Good::Tools] > 0);
    assert_eq!(first.get(Field::Produced, 9), 0);
    assert_eq!(first.get(Field::Produced, 10), 0);
    assert_eq!(first.get(Field::OccupiedPlots, 9), 0);
    let mut replay = Simulation::from_checkpoint(simulation.checkpoint()?, support::device(64)?)?;
    for _ in 1..56 {
        simulation.advance()?;
        replay.advance()?;
        assert_eq!(simulation.snapshot.inventories[Good::Construction], 0);
        assert_eq!(simulation.snapshot.transit[Good::Construction], 0);
    }
    let completed = simulation.download()?;
    for site in [0, 9, 10] {
        assert_eq!(
            completed.get(Field::ProjectStatus, site),
            ProjectStatus::Completed as u64
        );
        assert_eq!(completed.get(Field::ConstructionRemaining, site), 0);
        assert_eq!(completed.get(Field::OccupiedPlots, site), 2);
    }
    assert_eq!(
        completed.get(Field::EnterpriseStatus, 9),
        EnterpriseState::Operating as u64
    );
    assert!(completed.get(Field::Produced, 9) > 0);
    simulation.advance()?;
    replay.advance()?;
    let harvested = simulation.download()?;
    assert_eq!(harvested, replay.download()?);
    assert!(harvested.get(Field::Produced, 10) > 0);
    let land = PropertySnapshot::from_state(&scenario, &harvested)?.unwrap();
    assert_eq!(land.displaced_plots, 6);
    assert_eq!(land.regions[0].housing, 7);
    assert_eq!(land.regions[0].farms, 3);
    assert_eq!(land.regions[0].factories, 3);
    assert_eq!(land.regions[0].free, 1);
    assert_eq!(land.regions[1].subsistence, 3);
    assert_eq!(simulation.snapshot.cash, initial.initial_cash);
    assert_eq!(
        simulation.snapshot,
        ObservationSnapshot::from_state(&scenario, &harvested)?
    );
    simulation.checkpoint()?.restore()?;
    Ok(())
}

#[test]
fn land_requests_join_a_project_under_way_and_wait_only_for_free_plots_on_gpu() -> Result<()> {
    let mut config = development()?;
    config.expansion = ExpansionPolicy {
        small_business_per_mille: PerMille::ZERO,
        industrial_per_mille: PerMille::ZERO,
    };
    let scenario = Scenario::new(config)?;
    let Row(site) = scenario.row_of(Identity(102)).unwrap();
    let mut initial = scenario.initial()?;
    initial.day = 254;
    let mut simulation = resume_state(&scenario, &initial)?;
    simulation.advance()?;
    let building = simulation.download()?;
    assert_eq!(
        building.get(Field::ProjectStatus, site),
        ProjectStatus::Building as u64
    );
    assert_eq!(building.get(Field::ReservedPlots, site), 2);
    for (extra, waiting) in [(1, 0), (2, 2)] {
        let mut extended = building.clone();
        extended.set(Field::RequestedPlots, site, extra);
        extended.set(Field::RequestedWork, site, extra * 6);
        let mut simulation = resume_state(&scenario, &extended)?;
        simulation.advance()?;
        let next = simulation.download()?;
        assert_eq!(
            next.get(Field::ProjectStatus, site),
            ProjectStatus::Building as u64
        );
        assert_eq!(next.get(Field::ReservedPlots, site), 2 + extra - waiting);
        assert_eq!(next.get(Field::RequestedPlots, site), waiting);
        assert_eq!(next.get(Field::RequestedWork, site), waiting * 6);
        for _ in 0..20 {
            simulation.advance()?;
        }
        let built = simulation.download()?;
        assert_eq!(built.get(Field::OccupiedPlots, site), 2 + extra - waiting);
        assert_eq!(built.get(Field::ConstructionRemaining, site), 0);
        assert_eq!(built.get(Field::RequestedPlots, site), waiting);
        assert_eq!(built.get(Field::RequestedWork, site), waiting * 6);
        assert_eq!(
            built.get(Field::ProjectStatus, site),
            match waiting {
                0 => ProjectStatus::Completed,
                _ => ProjectStatus::Requested,
            } as u64
        );
    }
    Ok(())
}

#[test]
fn a_firm_runs_its_method_only_once_the_machines_are_installed_on_gpu() -> Result<()> {
    let mut config = development()?;
    config.expansion = ExpansionPolicy {
        small_business_per_mille: PerMille::ZERO,
        industrial_per_mille: PerMille::ZERO,
    };
    config.research = Some(ResearchConfig {
        labs: vec![ResearchLab {
            owner: Identity(104),
            researcher: Identity(1),
            discovered: 1,
            mastered: 1,
            permitted: 1,
            adopted: 1,
            consent: Consent::Granted,
            production_requirements: 0,
            adoption: AdoptionPolicy::Manual,
            methods: vec![ProductionMethod::Sawmills],
            projects: Vec::new(),
        }],
        ..Default::default()
    });
    let scenario = Scenario::new(config)?;
    let Row(sawmill) = scenario.row_of(Identity(104)).unwrap();
    let mut initial = scenario.initial()?;
    let machines = ProductionMethod::Sawmills.plant().tools * 2;
    assert_eq!(
        initial.get(Field::PlantMethod, sawmill),
        ProductionMethod::Sawmills as u64
    );
    assert_eq!(
        initial.get(Field::InstalledTools, sawmill),
        u64::from(machines)
    );
    initial.set(Field::InstalledTools, sawmill, 2);
    let mut simulation = resume_state(&scenario, &initial)?;
    simulation.advance()?;
    let retooled = simulation.download()?;
    assert_eq!(retooled.get(Field::ActiveMethod, sawmill), 0);
    assert_eq!(
        retooled.get(Field::InstalledTools, sawmill),
        u64::from(machines)
    );
    simulation.advance()?;
    assert_eq!(
        simulation.download()?.get(Field::ActiveMethod, sawmill),
        ProductionMethod::Sawmills as u64
    );
    Ok(())
}

#[test]
fn new_buildings_open_only_with_their_machines_on_gpu() -> Result<()> {
    let mut config = development()?;
    config.expansion = ExpansionPolicy {
        small_business_per_mille: PerMille::ZERO,
        industrial_per_mille: PerMille::ZERO,
    };
    config.population.as_mut().unwrap().firms[1].inventories[Good::Tools] = 0;
    let scenario = Scenario::new(config)?;
    let Row(farm) = scenario.row_of(Identity(102)).unwrap();
    let Row(donor) = scenario.row_of(Identity(103)).unwrap();
    let mut initial = scenario.initial()?;
    initial.day = 254;
    let mut simulation = resume_state(&scenario, &initial)?;
    for _ in 0..20 {
        simulation.advance()?;
    }
    let mut waiting = simulation.download()?;
    assert_eq!(
        waiting.get(Field::ProjectStatus, farm),
        ProjectStatus::Building as u64
    );
    assert_eq!(waiting.get(Field::ConstructionRemaining, farm), 0);
    assert_eq!(waiting.get(Field::OccupiedPlots, farm), 0);
    let missing = 6 - waiting.get(Field::InstalledTools, farm);
    assert!(missing > 0);
    let spare = waiting.get(Field::Tools, donor);
    assert!(spare >= missing);
    waiting.set(Field::Tools, donor, spare - missing);
    waiting.set(Field::Tools, farm, missing);
    let mut simulation = resume_state(&scenario, &waiting)?;
    simulation.advance()?;
    let opened = simulation.download()?;
    assert_eq!(
        opened.get(Field::ProjectStatus, farm),
        ProjectStatus::Completed as u64
    );
    assert_eq!(opened.get(Field::InstalledTools, farm), 6);
    assert_eq!(opened.get(Field::OccupiedPlots, farm), 2);
    Ok(())
}
