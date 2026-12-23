use super::fixtures::{ScenarioFixture, resume_state};
use anyhow::Result;
use bad_econ_compute::testing as support;
use bad_econ_domain::ActorKind;
use bad_econ_domain::PerMille;
use bad_econ_domain::ScenarioVersion;
use bad_econ_domain::{
    enterprise::{HouseholdProduction, LandAccess},
    food::FoodPolicy,
    research::{AdoptionPolicy, Consent, ResearchConfig, ResearchLab},
    *,
};
use bad_econ_simulation::Simulation;

const CROPS: [Good; 4] = [Good::Grain, Good::Flax, Good::Cotton, Good::Dye];

#[test]
fn generated_industrial_wheat_budget_matches_its_land_and_opening_prices_on_gpu() -> Result<()> {
    let scenario = Scenario::industrial(100, 42, Experiment::Baseline)?;
    let state = Simulation::new(scenario.clone(), support::device(64)?)?.download()?;
    let farm = 100;
    assert_eq!(state.actors.kind(farm), ActorKind::Firm(Good::Grain));
    assert_eq!(state.get(Field::LaborMinutes, farm), 630);
    assert_eq!(state.get(Field::OutputTicks, farm), 20);
    let annual = u64::from(state.actors.at(farm).capacity) * 20 * 365;
    assert_eq!(
        state.get(Field::FarmHectares, farm),
        (annual * 32).div_ceil(1601 * 7)
    );
    assert_eq!(scenario.config().prices, [309, 510, 279]);
    assert!(
        scenario
            .config()
            .distributors
            .iter()
            .any(|store| store.good == Good::Grain)
    );
    let grain_sites = state
        .actors
        .iter()
        .filter(|site| site.kind == ActorKind::Firm(Good::Grain))
        .map(|site| site.position)
        .collect::<Vec<_>>();
    for mill in state
        .actors
        .iter()
        .filter(|site| site.kind == ActorKind::Firm(Good::Flour))
    {
        assert!(grain_sites.contains(&mill.position));
        assert!(scenario.has_resource(Good::Grain, mill.position));
    }
    Ok(())
}

#[test]
fn generated_grain_markets_preserve_legacy_sites_and_reject_invalid_dealers_on_gpu() -> Result<()> {
    let scenario = Scenario::industrial(100, 42, Experiment::Baseline)?;
    let device = support::device(64)?;
    let opening = scenario.initial()?;
    let mut config = scenario.config().clone();
    config.version = ScenarioVersion::try_from(4)?;
    let legacy = Scenario::new(config)?;
    let mut simulation = Simulation::new(legacy, device.clone())?;
    let prior = simulation.download()?;
    assert!(
        prior
            .actors
            .iter()
            .zip(opening.actors.iter())
            .any(|(a, b)| a.position != b.position)
    );
    let mut restored = Simulation::from_checkpoint(simulation.checkpoint()?, device.clone())?;
    assert_eq!(restored.download()?, prior);
    for identity in [0, 1, u64::MAX].map(Identity) {
        let mut config = scenario.config().clone();
        let dealer = config
            .distributors
            .iter_mut()
            .find(|s| s.good == Good::Grain)
            .unwrap();
        dealer.firm = identity;
        let result =
            Scenario::new(config).and_then(|scenario| Simulation::new(scenario, device.clone()));
        assert!(result.is_err());
    }
    Ok(())
}

fn farming_scenario(home: HouseholdProduction) -> Result<Scenario> {
    let mut config = ScenarioFixture::baseline(12, 42, Experiment::Concentrated)?
        .stable_population()
        .retained_profits()
        .fixed_forecasts()
        .without_entrepreneurs()
        .fixed_prices()
        .config();
    config.firms = 5;
    config.household_production = home;
    config.resources = ResourceMap::Explicit {
        regions: CROPS
            .into_iter()
            .chain([Good::Wood])
            .map(|good| {
                ResourceRegion::new(
                    good,
                    Position { x: 0, y: 0 },
                    Position { x: 1000, y: 1000 },
                    1000,
                )
            })
            .collect::<Result<Vec<_>>>()?,
    };
    config.population = Some(Population {
        households: (1..=12)
            .map(|identity| {
                let mut inventories = Good::food([0, 0, 100_000]);
                inventories[Good::Wood] = 100_000;
                inventories[Good::Tools] = 1;
                HouseholdSeed {
                    identity: Identity(identity),
                    position: Position { x: 500, y: 500 },
                    cash: 10_000,
                    inventories,
                    fatigue: 0,
                }
            })
            .collect(),
        firms: CROPS
            .into_iter()
            .chain([Good::Wood])
            .enumerate()
            .map(|(index, good)| FirmSeed {
                identity: Identity(13 + index as u64),
                position: Position { x: 500, y: 500 },
                owner: Identity(1),
                good,
                cash: 1_000_000,
                inventories: PerGood::default(),
                capacity: 1,
                technique: Technique {
                    labor_minutes: 60,
                    input_ticks: bad_econ_domain::InputTicks::each(0),
                    output_ticks: 10,
                    crew: bad_econ_domain::Technique::SINGLE,
                },
                wage: 1,
                price: 10,
            })
            .collect(),
    });
    Scenario::new(config)
}

#[test]
fn a_farm_servant_can_work_elsewhere_until_planting_resumes_on_gpu() -> Result<()> {
    let mut config = ScenarioFixture::of(&farming_scenario(HouseholdProduction::Unavailable)?)
        .fixed_wages()
        .config();
    config.search_radius = 50;
    let population = config.population.as_mut().unwrap();
    for household in &mut population.households[1..] {
        household.position.x = 100;
    }
    let scenario = Scenario::new(config)?;
    let mut initial = scenario.initial()?;
    initial.day = 58;
    let Row(farm) = scenario.row_of(Identity(13)).unwrap();
    let Row(timber) = scenario.row_of(Identity(17)).unwrap();
    initial.set(Field::Job, 0, farm as u64 + 1);
    initial.set(Field::JobDaysRemaining, 0, 180);
    initial.set(Field::Demand, farm, 100);
    initial.set(Field::Demand, timber, 100);
    let device = support::device(64)?;
    let mut simulation = resume_state(&scenario, &initial)?;
    simulation.advance()?;
    let idle = simulation.download()?;
    assert_eq!(idle.get(Field::Plan, farm), 0);
    assert_eq!(idle.get(Field::Employer, 0), timber as u64 + 1);
    assert!(idle.get(Field::GrossIncome, 0) > 0);
    assert_eq!(idle.get(Field::Job, 0), farm as u64 + 1);
    assert_eq!(idle.get(Field::JobDaysRemaining, 0), 179);
    let request = InspectionRequest::new(Identity(1), &scenario)?;
    let worker = simulation.inspect(request.clone())?;
    assert_eq!(worker, Inspection::from_state(&scenario, &idle, &request)?);
    assert_eq!(worker.employer, Identity(17));
    assert_eq!(worker.contract_employer, Some(Identity(13)));
    let mut restored = Simulation::from_checkpoint(simulation.checkpoint()?, device)?;
    restored.advance()?;
    let planting = restored.download()?;
    assert_eq!(planting.get(Field::Employer, 0), farm as u64 + 1);
    assert_eq!(planting.get(Field::JobDaysRemaining, 0), 178);
    Ok(())
}

#[test]
fn crop_firms_accumulate_growing_work_and_release_only_at_harvest_on_gpu() -> Result<()> {
    let scenario = farming_scenario(HouseholdProduction::Unavailable)?;
    let mut initial = scenario.initial()?;
    initial.day = 269;
    for farm in 12..16 {
        initial.set(Field::CropWork, farm, 2110);
        initial.set(Field::Demand, farm, 100);
    }
    let checkpoint = Checkpoint::new(&scenario, &initial)?;
    let mut simulation = Simulation::from_checkpoint(checkpoint, support::device(64)?)?;
    simulation.advance()?;
    let growing = simulation.download()?;
    for farm in 12..16 {
        assert_eq!(growing.get(Field::Produced, farm), 0);
        assert_eq!(growing.get(Field::CropWork, farm), 2120);
    }
    assert_eq!(growing.get(Field::Produced, 16), 10);
    simulation.advance()?;
    let harvested = simulation.download()?;
    for (index, good) in CROPS.into_iter().enumerate() {
        let farm = 12 + index;
        let expected = growing.get(Field::CropWork, farm) * 365 / 211;
        assert_eq!(harvested.get(Field::Produced, farm), expected);
        assert_eq!(harvested.get(Field::inventory(good), farm), expected);
        assert_eq!(harvested.get(Field::CropWork, farm), 0);
    }
    simulation.advance()?;
    let following = simulation.download()?;
    for farm in 12..16 {
        assert_eq!(
            following.get(Field::Produced, farm),
            harvested.get(Field::Produced, farm)
        );
    }
    simulation.checkpoint()?.restore()?;
    Ok(())
}

#[test]
fn wrapped_household_harvest_runs_once_across_new_year_on_gpu() -> Result<()> {
    let scenario = farming_scenario(HouseholdProduction::Available {
        milling_minutes: 30,
        baking_minutes: 30,
        cultivation_minutes: 10,
        harvest_start: 350,
        harvest_days: 30,
        annual_yield_per_plot: 730,
    })?;
    let mut initial = scenario.initial()?;
    initial.day = 364;
    initial.set(Field::LandPlots, 0, 1);
    initial.set(Field::CropWork, 0, 100);
    let mut simulation = resume_state(&scenario, &initial)?;
    simulation.advance()?;
    let mut harvested = simulation.download()?;
    assert_eq!(harvested.get(Field::Grain, 0), 10);
    harvested.set(Field::CropWork, 0, 100);
    let mut simulation = resume_state(&scenario, &harvested)?;
    simulation.advance()?;
    let mut january = simulation.download()?;
    assert_eq!(january.get(Field::Grain, 0), 10);
    assert_eq!(january.get(Field::CropWork, 0), 100);
    january.day = 715;
    let mut simulation = resume_state(&scenario, &january)?;
    simulation.advance()?;
    let following = simulation.download()?;
    assert_eq!(following.get(Field::Grain, 0), 20);
    assert_eq!(following.get(Field::CropWork, 0), 0);
    Ok(())
}

#[test]
fn wheat_farms_keep_enough_payroll_to_reap_what_they_plant_on_gpu() -> Result<()> {
    let mut config = ScenarioFixture::of(&farming_scenario(HouseholdProduction::Unavailable)?)
        .fixed_wages()
        .config();
    config.food = Some(FoodPolicy::industrial());
    let firms = &mut config.population.as_mut().unwrap().firms;
    firms[0].cash = 60;
    firms[1].good = Good::Grain;
    firms[1].cash = 120;
    let scenario = Scenario::new(config)?;
    let mut initial = scenario.initial()?;
    initial.day = 269;
    for farm in [12, 13] {
        initial.set(Field::CropWork, farm, 20);
        initial.set(Field::Demand, farm, 100);
    }
    let mut simulation = resume_state(&scenario, &initial)?;
    simulation.advance()?;
    let growing = simulation.download()?;
    assert_eq!(growing.get(Field::Plan, 12), 0);
    assert_eq!(growing.get(Field::CropWork, 12), 20);
    assert_eq!(growing.get(Field::CropWork, 13), 30);
    simulation.advance()?;
    let harvest = simulation.download()?;
    for (farm, planted) in [(12, 20), (13, 30)] {
        assert_eq!(harvest.get(Field::Produced, farm), planted * 365 / 211);
        assert_eq!(harvest.get(Field::CropWork, farm), 0);
    }
    simulation.checkpoint()?.restore()?;
    Ok(())
}

#[test]
fn commercial_wheat_needs_harvest_workers_before_the_crop_spoils_on_gpu() -> Result<()> {
    let mut config = farming_scenario(HouseholdProduction::Unavailable)?
        .config()
        .clone();
    config.food = Some(FoodPolicy::industrial());
    let firms = &mut config.population.as_mut().unwrap().firms;
    firms[1].good = Good::Grain;
    firms[1].cash = 0;
    let scenario = Scenario::new(config)?;
    let mut initial = scenario.initial()?;
    initial.day = 298;
    for farm in [12, 13] {
        initial.set(Field::CropWork, farm, 200);
    }
    let mut simulation = resume_state(&scenario, &initial)?;
    simulation.advance()?;
    let first = simulation.download()?;
    assert_eq!(first.get(Field::CropWork, 12), 120);
    assert_eq!(
        first.get(Field::Produced, 12),
        (200 * 365 / 211) - (120 * 365 / 211)
    );
    assert_eq!(first.get(Field::CropWork, 13), 200);
    assert_eq!(first.get(Field::Produced, 13), 0);
    let mut resumed = Simulation::from_checkpoint(simulation.checkpoint()?, support::device(64)?)?;
    resumed.advance()?;
    simulation.advance()?;
    let closed = resumed.download()?;
    assert_eq!(closed, simulation.download()?);
    assert_eq!(
        closed.get(Field::Produced, 12),
        (200 * 365 / 211) - (40 * 365 / 211)
    );
    assert_eq!(closed.get(Field::Produced, 13), 0);
    assert_eq!(closed.get(Field::CropWork, 12), 0);
    assert_eq!(closed.get(Field::CropWork, 13), 0);
    Ok(())
}

#[test]
fn threshing_and_consolidation_respect_rotation_and_seed_corn_on_gpu() -> Result<()> {
    let mut config = farming_scenario(HouseholdProduction::Unavailable)?
        .config()
        .clone();
    config.food = Some(FoodPolicy {
        wheat_kg_per_hectare: 320,
        ..FoodPolicy::industrial()
    });
    config.land_access = Some(LandAccess {
        total_plots: 4,
        allocations: Vec::new(),
    });
    config.population.as_mut().unwrap().firms[0].inventories[Good::Tools] = 10;
    config.research = Some(ResearchConfig {
        labs: vec![ResearchLab {
            owner: Identity(13),
            researcher: Identity(1),
            discovered: 1,
            mastered: 1,
            permitted: 1,
            adopted: 1,
            consent: Consent::Granted,
            production_requirements: 0,
            adoption: AdoptionPolicy::Manual,
            methods: vec![ProductionMethod::MechanicalHarvesting],
            projects: Vec::new(),
        }],
        ..Default::default()
    });
    let scenario = Scenario::new(config)?;
    let device = support::device(64)?;
    let mut initial = Simulation::new(scenario.clone(), device.clone())?.download()?;
    assert_eq!(initial.get(Field::FarmHectares, 12), 4);
    initial.set(Field::FarmHectares, 12, 2);
    initial.set(Field::OccupiedPlots, 12, 2);
    initial.set(Field::CropWork, 12, 400);
    initial.day = 270;
    let mut simulation = resume_state(&scenario, &initial)?;
    simulation.advance()?;
    let harvest = simulation.download()?;
    assert_eq!(
        harvest.get(Field::ActiveMethod, 12),
        ProductionMethod::MechanicalHarvesting as u64
    );
    assert_eq!(harvest.get(Field::UnscaledProduced, 12), 276);
    assert_eq!(harvest.get(Field::Produced, 12), 280);
    assert_eq!(harvest.get(Field::HarvestedThisYear, 12), 280);
    assert_eq!(harvest.get(Field::CropWork, 12), 0);
    simulation.advance()?;
    assert_eq!(simulation.download()?.get(Field::Produced, 12), 280);
    simulation.checkpoint()?.restore()?;
    Ok(())
}

#[test]
fn continuous_commercial_wheat_reopens_its_land_budget_once_per_year_on_gpu() -> Result<()> {
    let mut config = farming_scenario(HouseholdProduction::Available {
        milling_minutes: 30,
        baking_minutes: 30,
        cultivation_minutes: 10,
        harvest_start: 0,
        harvest_days: 365,
        annual_yield_per_plot: 730,
    })?
    .config()
    .clone();
    config.food = Some(FoodPolicy {
        wheat_kg_per_hectare: 32,
        ..FoodPolicy::industrial()
    });
    config.land_access = Some(LandAccess {
        total_plots: 1,
        allocations: Vec::new(),
    });
    let scenario = Scenario::new(config)?;
    let mut initial = scenario.initial()?;
    initial.day = 364;
    initial.set(Field::Demand, 12, 100);
    let mut simulation = resume_state(&scenario, &initial)?;
    for total in [7, 14, 14] {
        simulation.advance()?;
        let state = simulation.download()?;
        assert_eq!(state.get(Field::Produced, 12), total);
        assert_eq!(state.get(Field::HarvestedThisYear, 12), 7);
    }
    assert_eq!(simulation.download()?.get(Field::Plan, 12), 0);
    Ok(())
}

fn household_wheat_market(grain: u64, bread: u64, timber_wage: u32) -> Result<Scenario> {
    let mut config = farming_scenario(HouseholdProduction::Available {
        milling_minutes: 30,
        baking_minutes: 30,
        cultivation_minutes: 10,
        harvest_start: 270,
        harvest_days: 30,
        annual_yield_per_plot: 80,
    })?
    .config()
    .clone();
    config.search_radius = 100;
    let population = config.population.as_mut().unwrap();
    for household in &mut population.households[1..] {
        household.position.x = 0;
    }
    population.households[0].inventories[Good::Grain] = grain;
    population.households[0].inventories[Good::Bread] = bread;
    let mill = &mut population.firms[0];
    mill.good = Good::Flour;
    mill.technique = Technique::new(60, 10, 10)?;
    for firm in &mut population.firms[1..4] {
        firm.position.x = 0;
    }
    population.firms[4].wage = timber_wage;
    Scenario::new(config)
}

fn grain_dealer_scenario(grain: u64, bread: u64) -> Result<Scenario> {
    let mut config = household_wheat_market(grain, bread, 1)?.config().clone();
    let population = config.population.as_mut().unwrap();
    let dealer = &mut population.firms[1];
    dealer.good = Good::Grain;
    dealer.position.x = 500;
    dealer.wage = 2;
    dealer.price = 200;
    population.households[1].position.x = 500;
    config.distributors.push(enterprise::Distributor {
        firm: dealer.identity,
        good: Good::Grain,
        handling_minutes: 5,
        units_per_shift: 24,
        reserve_days: 3,
        margin_per_mille: PerMille::literal(250),
    });
    Scenario::new(config)
}

#[test]
fn grain_dealer_orders_against_the_harvest_at_delivery_on_gpu() -> Result<()> {
    let mut config = grain_dealer_scenario(100, 100_000)?.config().clone();
    config.shipment_speed = 10;
    if let HouseholdProduction::Available { harvest_start, .. } = &mut config.household_production {
        *harvest_start = 360;
    }
    config.distributors[0].reserve_days = 365;
    config.distributors[0].units_per_shift = 1;
    for (day, target) in [
        (349, 41),
        (359, 153),
        (360, 164),
        (365, 220),
        (379, 376),
        (380, 375),
    ] {
        for gap in [0, 1] {
            let mut opening = config.clone();
            let firms = &mut opening.population.as_mut().unwrap().firms;
            firms[0].cash = 0;
            firms[1].inventories[Good::Grain] = target - gap;
            let scenario = Scenario::new(opening)?;
            let mut state = scenario.initial()?;
            state.day = day;
            state.set(Field::LandPlots, 0, 1);
            state.set(Field::Demand, scenario.row_of(Identity(14)).unwrap().0, 1);
            let mut simulation = resume_state(&scenario, &state)?;
            simulation.advance()?;
            assert_eq!(
                simulation.download()?.get(Field::GrainSales, 0),
                gap,
                "order day {day}, stock gap {gap}"
            );
        }
    }
    Ok(())
}

#[test]
fn warehouse_applies_the_crop_calendar_to_each_good_it_orders_on_gpu() -> Result<()> {
    let mut config = farming_scenario(HouseholdProduction::industrial())?
        .config()
        .clone();
    config.economy = Economy::Industrial;
    config.search_radius = 100;
    config.shipment_speed = 10;
    let firms = &mut config.population.as_mut().unwrap().firms;
    let warehouse = &mut firms[0];
    warehouse.good = Good::Cotton;
    config.distributors.push(enterprise::Distributor {
        firm: warehouse.identity,
        good: Good::Cotton,
        handling_minutes: 5,
        units_per_shift: 1,
        reserve_days: 365,
        margin_per_mille: PerMille::literal(250),
    });
    for good in [Good::Cotton, Good::Dye, Good::Flax, Good::Wood] {
        warehouse.inventories[good] = 150;
    }
    for producer in &mut firms[1..] {
        producer.inventories[producer.good] = 100;
    }
    let scenario = Scenario::new(config)?;
    let Row(dealer) = scenario.row_of(Identity(13)).unwrap();
    let mut state = scenario.initial()?;
    state.day = 269;
    state.set(Field::Demand, dealer, 1);
    let demand =
        scenario.fields() - RetailAccount::FIELDS + RetailAccount::Demand as usize * Good::COUNT;
    let position =
        scenario.fields() - RetailAccount::FIELDS + RetailAccount::Position as usize * Good::COUNT;
    for good in [Good::Dye, Good::Flax, Good::Wood] {
        state
            .values
            .set((demand + good as usize - 1) * scenario.actors() + dealer, 1);
        state.values.set(
            (position + good as usize - 1) * scenario.actors() + dealer,
            position::PositionState::Trading.opening_word(),
        );
    }
    let mut simulation = resume_state(&scenario, &state)?;
    simulation.advance()?;
    let state = simulation.download()?;
    for (good, bought) in [
        (Good::Cotton, 3),
        (Good::Dye, 3),
        (Good::Flax, 3),
        (Good::Wood, 0),
    ] {
        let inbound = (TRANSIT_FIELDS + good as usize - 1) * scenario.actors() + dealer;
        assert_eq!(state.values.at(inbound), bought, "{good}");
    }
    Ok(())
}

#[test]
fn farmer_offers_surplus_to_the_nearest_funded_distributor_on_gpu() -> Result<()> {
    let mut config = grain_dealer_scenario(11, 100_000)?.config().clone();
    let original = config.distributors[0].clone();
    let population = config.population.as_mut().unwrap();
    population.firms[1].position.x = 550;
    population.firms[2].good = Good::Grain;
    population.firms[2].price = population.firms[1].price;
    population.firms[2].wage = population.firms[1].wage;
    let nearer = population.firms[2].identity;
    config.distributors.push(enterprise::Distributor {
        firm: nearer,
        ..original
    });
    population.firms[2].position.y = 512;
    for identity in (18..36).map(Identity) {
        let mut dealer = population.firms[1].clone();
        dealer.identity = identity;
        dealer.position = Position { x: 650, y: 500 };
        population.firms.push(dealer);
        config.distributors.push(enterprise::Distributor {
            firm: identity,
            ..original
        });
    }
    config.firms = population.firms.len() as u32;
    for (near_x, near_cash, far_cash, buyer) in [
        (510, 100_000, 100_000, Some(nearer)),
        (510, 0, 100_000, Some(original.firm)),
        (601, 100_000, 100_000, Some(original.firm)),
        (510, 0, 0, None),
    ] {
        let mut run = config.clone();
        let firms = &mut run.population.as_mut().unwrap().firms;
        firms[1].cash = far_cash;
        firms[2].position.x = near_x;
        firms[2].cash = near_cash;
        let scenario = Scenario::new(run)?;
        let mut state = scenario.initial()?;
        state.set(Field::LandPlots, 0, 1);
        let mut sim = resume_state(&scenario, &state)?;
        sim.advance()?;
        let settled = sim.download()?;
        assert_eq!(
            settled.get(Field::GrainSales, 0),
            u64::from(buyer.is_some())
        );
        for dealer in [original.firm, nearer] {
            let Row(row) = scenario.row_of(dealer).unwrap();
            assert_eq!(
                settled
                    .values
                    .at(TRANSIT_FIELDS * settled.actors.len() + row),
                u64::from(buyer == Some(dealer))
            );
        }
    }
    Ok(())
}

#[test]
fn farmers_short_of_food_money_can_sell_when_distributor_orders_are_scarce_on_gpu() -> Result<()> {
    let mut config = grain_dealer_scenario(100, 0)?.config().clone();
    config.food = Some(FoodPolicy::industrial());
    config.distributors[0].units_per_shift = 1;
    let population = config.population.as_mut().unwrap();
    population.households[1].inventories[Good::Grain] = 100;
    for household in &mut population.households[..2] {
        household.inventories[Good::Bread] = 0;
    }
    for producer in &mut population.firms {
        if producer.identity != Identity(14) {
            producer.cash = 0;
        }
    }
    for (seller, cash, bread) in [(0, 100_000, 0), (0, 0, 100), (1, 0, 100)] {
        let mut run = config.clone();
        let households = &mut run.population.as_mut().unwrap().households;
        households[seller].cash = 0;
        households[1 - seller].cash = cash;
        households[1 - seller].inventories[Good::Bread] = bread;
        let scenario = Scenario::new(run)?;
        let mut state = scenario.initial()?;
        for farmer in [0, 1] {
            state.set(Field::LandPlots, farmer, 1);
        }
        let mut simulation = resume_state(&scenario, &state)?;
        simulation.advance()?;
        let settled = simulation.download()?;
        assert_eq!(settled.get(Field::GrainSales, seller), 1);
        assert_eq!(settled.get(Field::GrainSales, 1 - seller), 0);
    }
    Ok(())
}

#[test]
fn grain_distributor_buys_household_surplus_and_resells_it_to_a_mill_on_gpu() -> Result<()> {
    let device = support::device(64)?;
    for bread in [100_000, 0] {
        let scenario = grain_dealer_scenario(11, bread)?;
        let mut state = scenario.initial()?;
        let Row(mill) = scenario.row_of(Identity(13)).unwrap();
        let Row(dealer) = scenario.row_of(Identity(14)).unwrap();
        state.set(Field::IdleDays, dealer, 29);
        state.set(Field::Job, 1, dealer as u64 + 1);
        state.set(Field::JobDaysRemaining, 1, 5);
        state.set(Field::LandPlots, 0, 1);
        state.set(Field::Demand, mill, 100);
        let mut simulation = resume_state(&scenario, &state)?;
        for phase in &Phase::ALL[..5] {
            simulation.phase(*phase, bad_econ_simulation::Trace::Discard)?;
        }
        let opening = simulation.download()?;
        simulation.phase(Phase::ProvisionPurchase, bad_econ_simulation::Trace::Record)?;
        let cleared = simulation.download()?;
        let sold = cleared.get(Field::GrainSales, 0);
        assert_eq!(sold, 1);
        assert_eq!(
            cleared.get(Field::Grain, 0) + sold,
            opening.get(Field::Grain, 0)
        );
        assert_eq!(cleared.get(Field::Transit, dealer), sold);
        assert_eq!(cleared.get(Field::Transit, mill), 0);
        assert_eq!(cleared.get(Field::GrainReserve, 0), 10);
        assert_eq!(cleared.get(Field::Grain, 0), 10);
        if bread > 0 {
            assert_eq!(
                cleared.get(Field::Cash, 0) - opening.get(Field::Cash, 0),
                sold * u64::from(scenario.config().prices[0])
            );
        }
        assert_eq!(
            cleared.get(Field::ReplacementCost, dealer),
            u64::from(scenario.config().prices[0])
        );
        for phase in &Phase::ALL[6..] {
            simulation.phase(*phase, bad_econ_simulation::Trace::Discard)?;
        }
        let forecast = simulation.download()?.get(Field::ExpectedGrainSales, 0);
        assert_eq!(forecast, sold * 365 / 30);
        let mut restored = Simulation::from_checkpoint(simulation.checkpoint()?, device.clone())?;
        simulation.advance()?;
        restored.advance()?;
        let resale = simulation.download()?;
        assert_eq!(restored.download()?, resale);
        assert_eq!(resale.get(Field::Sales, dealer), sold);
        assert_eq!(resale.get(Field::Transit, mill), sold);
        assert_eq!(resale.get(Field::FirstInputCost, mill), 200);
    }
    Ok(())
}

#[test]
fn a_mill_rebuilds_its_grain_buffer_and_reserves_for_installed_capacity_on_gpu() -> Result<()> {
    let mut config = grain_dealer_scenario(0, 100_000)?.config().clone();
    config.economy = Economy::Industrial;
    config.behavior.price_response = PerMille::ZERO;
    config.expansion.small_business_per_mille = PerMille::ZERO;
    config.expansion.industrial_per_mille = PerMille::ZERO;
    config.population.as_mut().unwrap().firms[1].inventories[Good::Grain] = 100;
    let coverage = u64::from(config.coverage);
    let scenario = Scenario::new(config)?;
    let Row(mill) = scenario.row_of(Identity(13)).unwrap();
    let Row(dealer) = scenario.row_of(Identity(14)).unwrap();
    let mut initial = scenario.initial()?;
    initial.set(Field::Job, 1, dealer as u64 + 1);
    initial.set(Field::JobDaysRemaining, 1, 5);
    initial.set(Field::Demand, dealer, 24);
    initial.set(Field::Demand, mill, 100);
    let capacity = u64::from(initial.actors.at(mill).capacity);
    let daily_grain = capacity * initial.get(Field::FirstInputTicks, mill);
    let reserve_days = coverage + scenario.ring() as u64;
    let mut simulation = resume_state(&scenario, &initial)?;
    simulation.advance()?;
    let settled = simulation.download()?;
    let grain_transit = TRANSIT_FIELDS * settled.actors.len() + mill;
    assert_eq!(settled.values.at(grain_transit), 2 * daily_grain);
    assert!(settled.get(Field::Demand, mill) > capacity * settled.get(Field::OutputTicks, mill));
    let labor = settled.get(Field::LaborMinutes, mill) * settled.get(Field::Wage, mill);
    let inputs =
        settled.get(Field::FirstInputTicks, mill) * settled.get(Field::FirstInputCost, mill);
    assert_eq!(
        settled.get(Field::OperatingReserve, mill),
        (labor + inputs) * reserve_days * capacity
    );
    Ok(())
}

#[test]
fn a_cashless_farmer_sells_wheat_to_buy_flour_and_bake_on_gpu() -> Result<()> {
    let mut config = grain_dealer_scenario(100, 0)?.config().clone();
    config.land_access = Some(LandAccess {
        total_plots: 1,
        allocations: vec![enterprise::LandGrant {
            household: Identity(1),
            plots: 1,
        }],
    });
    let store = config.distributors[0].clone();
    config.stores.push(enterprise::Distributor {
        firm: Identity(13),
        good: Good::Flour,
        reserve_days: 3,
        ..store
    });
    let population = config.population.as_mut().unwrap();
    population.households[2].position = population.firms[0].position;
    population.households[0].cash = 0;
    for household in &mut population.households {
        household.inventories[Good::Bread] = 0;
    }
    for firm in &mut population.firms {
        if firm.identity != Identity(14) && firm.identity != Identity(13) {
            firm.cash = 0;
        }
    }
    population.firms[0].inventories[Good::Flour] = 100;
    let scenario = Scenario::new(config)?;
    let mut state = scenario.initial()?;
    let Row(dealer) = scenario.row_of(Identity(14)).unwrap();
    let Row(store) = scenario.row_of(Identity(13)).unwrap();
    state.set(Field::Job, 2, store as u64 + 1);
    state.set(Field::JobDaysRemaining, 2, 7);
    state.set(Field::Job, 1, dealer as u64 + 1);
    state.set(Field::JobDaysRemaining, 1, 7);
    state.set(Field::Demand, dealer, 24);
    let count = state.actors.len();
    let flour = Good::Flour as usize - 1;
    let bread = Good::Bread as usize - 1;
    let mut simulation = resume_state(&scenario, &state)?;
    simulation.advance()?;
    let sale = simulation.download()?;
    let grain_sold = sale.get(Field::GrainSales, 0);
    let flour_bought = sale.get(Field::Flour, 0) + sale.values.at((USED_FIELDS + flour) * count);
    assert_eq!(sale.values.at((TRANSIT_FIELDS + flour) * count), 0);
    assert!(grain_sold > 0 && flour_bought > 0);
    assert_eq!(sale.get(Field::GrossIncome, 0), 0);
    assert_eq!(sale.get(Field::Sales, store), flour_bought);
    assert_eq!(
        sale.get(Field::Cash, 0) + flour_bought * state.get(Field::Price, store),
        grain_sold * sale.get(Field::GrainQuote, 0)
    );
    assert!(sale.get(Field::Grain, 0) >= sale.get(Field::GrainReserve, 0));
    simulation.advance()?;
    let baked = simulation.download()?;
    assert!(baked.values.at((PRODUCTION_FIELDS + bread) * count) > 0);
    assert_eq!(baked.values.at((PRODUCTION_FIELDS + flour) * count), 0);
    assert!(baked.get(Field::Consumed, 0) > 0);
    Ok(())
}

#[test]
fn farm_households_in_every_row_sell_fodder_on_gpu() -> Result<()> {
    let mut config = grain_dealer_scenario(0, 100_000)?.config().clone();
    config.economy = Economy::Industrial;
    config.households = 312;
    let population = config.population.as_mut().unwrap();
    let neighbor = population.households[2].clone();
    population
        .households
        .extend((1001..=1300).map(|identity| HouseholdSeed {
            identity: Identity(identity),
            ..neighbor.clone()
        }));
    for farmer in [0, 311] {
        population.households[farmer].position.x = 500;
        population.households[farmer].inventories[Good::Fodder] = 50;
    }
    let scenario = Scenario::new(config)?;
    let farmers = [0, 311];
    let Row(dealer) = scenario.row_of(Identity(14)).unwrap();
    let dealing = |account| {
        scenario.layout().column(LayoutColumn::Retail {
            account,
            good: Good::Fodder,
        })
    };
    let mut state = scenario.initial()?;
    for farmer in farmers {
        state.set(Field::LandPlots, farmer, 1);
    }
    state.set(Field::Job, 1, dealer as u64 + 1);
    state.set(Field::JobDaysRemaining, 1, 7);
    state.set(dealing(RetailAccount::Demand), dealer, 24);
    state.set(dealing(RetailAccount::Quote), dealer, 10_000);
    let mut simulation = resume_state(&scenario, &state)?;
    simulation.advance()?;
    let traded = simulation.download()?;
    let sold = farmers.map(|farmer| 50 - traded.get(Field::Fodder, farmer));
    assert!(sold.iter().all(|&units| units > 0));
    assert_eq!(
        state.get(Field::Cash, dealer) - traded.get(Field::Cash, dealer),
        sold.iter().sum::<u64>() * traded.get(Field::GrainQuote, 0) * 2 / 3
    );
    assert_eq!(
        farmers.map(|farmer| traded.get(Field::Sales, farmer)),
        [0; 2]
    );
    Ok(())
}

#[test]
fn a_wheat_farm_books_fodder_apart_from_its_wheat_on_gpu() -> Result<()> {
    let mut config = grain_dealer_scenario(0, 100_000)?.config().clone();
    config.economy = Economy::Industrial;
    let seed = &mut config.population.as_mut().unwrap().firms[2];
    seed.good = Good::Grain;
    seed.position.x = 500;
    seed.inventories = PerGood::default();
    seed.inventories[Good::Fodder] = 50;
    let scenario = Scenario::new(config)?;
    let Row(dealer) = scenario.row_of(Identity(14)).unwrap();
    let Row(farm) = scenario.row_of(Identity(15)).unwrap();
    let dealing = |account| {
        scenario.layout().column(LayoutColumn::Retail {
            account,
            good: Good::Fodder,
        })
    };
    let mut state = scenario.initial()?;
    state.set(Field::Job, 1, dealer as u64 + 1);
    state.set(Field::JobDaysRemaining, 1, 7);
    state.set(dealing(RetailAccount::Demand), dealer, 100);
    state.set(dealing(RetailAccount::Quote), dealer, 10_000);
    let mut simulation = resume_state(&scenario, &state)?;
    for phase in &Phase::ALL[..5] {
        simulation.phase(*phase, bad_econ_simulation::Trace::Discard)?;
    }
    let opening = simulation.download()?;
    simulation.phase(
        Phase::ProvisionPurchase,
        bad_econ_simulation::Trace::Discard,
    )?;
    let traded = simulation.download()?;
    for phase in &Phase::ALL[6..] {
        simulation.phase(*phase, bad_econ_simulation::Trace::Discard)?;
    }
    let closed = simulation.download()?;
    let sold = opening.get(Field::Fodder, farm) - traded.get(Field::Fodder, farm);
    let proceeds = traded.get(Field::Cash, farm) - opening.get(Field::Cash, farm);
    assert!(sold > 0);
    assert_eq!(traded.get(dealing(RetailAccount::Sold), farm), sold);
    assert_eq!(closed.get(Field::BusinessRevenue, farm), proceeds);
    assert_eq!(closed.get(Field::Sales, farm), 0);
    assert_eq!(closed.get(Field::Unfilled, farm), 0);
    assert!(closed.get(Field::Demand, farm) <= opening.get(Field::Demand, farm));
    Ok(())
}

#[test]
fn grain_distributor_orders_only_what_its_staff_can_handle_on_gpu() -> Result<()> {
    let mut config = grain_dealer_scenario(100_000, 100_000)?.config().clone();
    for household in config
        .population
        .as_mut()
        .unwrap()
        .households
        .iter_mut()
        .take(6)
    {
        household.position.x = 500;
        household.inventories[Good::Grain] = 100_000;
    }
    let scenario = Scenario::new(config)?;
    let mut state = scenario.initial()?;
    for farmer in 0..6 {
        state.set(Field::LandPlots, farmer, 1);
    }
    let Row(dealer) = scenario.row_of(Identity(14)).unwrap();
    state.set(Field::Demand, dealer, 100_000);
    let daily = u64::from(state.actors.at(dealer).capacity) * state.get(Field::OutputTicks, dealer);
    let mut simulation = resume_state(&scenario, &state)?;
    for phase in &Phase::ALL[..5] {
        simulation.phase(*phase, bad_econ_simulation::Trace::Discard)?;
    }
    let opening = simulation.download()?;
    simulation.phase(Phase::ProvisionPurchase, bad_econ_simulation::Trace::Record)?;
    let cleared = simulation.download()?;
    let sales: Vec<_> = (0..6)
        .map(|farmer| cleared.get(Field::GrainSales, farmer))
        .collect();
    assert!(sales.iter().filter(|&&sold| sold > 0).count() > 1);
    assert_eq!(sales.iter().sum::<u64>(), daily);
    assert_eq!(cleared.get(Field::Transit, dealer), daily);
    for (farmer, sold) in sales.into_iter().enumerate() {
        assert_eq!(cleared.get(Field::GrainReserve, farmer), 10);
        assert_eq!(
            cleared.get(Field::Grain, farmer) + sold,
            opening.get(Field::Grain, farmer)
        );
        assert_eq!(
            cleared.get(Field::Cash, farmer),
            opening.get(Field::Cash, farmer) + sold * opening.get(Field::GrainQuote, farmer)
        );
    }
    Ok(())
}

#[test]
fn grain_collection_reaches_small_farms_within_the_dealers_stock_window_on_gpu() -> Result<()> {
    let mut config = grain_dealer_scenario(12, 100_000)?.config().clone();
    config.economy = Economy::Industrial;
    config.distributors[0].reserve_days = 1;
    config.land_access = Some(LandAccess {
        total_plots: 12,
        allocations: (1..=12)
            .map(|household| enterprise::LandGrant {
                household: Identity(household),
                plots: 1,
            })
            .collect(),
    });
    for household in &mut config.population.as_mut().unwrap().households {
        household.position.x = 500;
        household.inventories[Good::Grain] = 12;
    }
    let scenario = Scenario::new(config)?;
    let Row(dealer) = scenario.row_of(Identity(14)).unwrap();
    let mut state = scenario.initial()?;
    state.set(Field::Demand, dealer, 24);
    let mut simulation = resume_state(&scenario, &state)?;
    simulation.advance()?;
    let settled = simulation.download()?;
    for farmer in 0..12 {
        assert_eq!(settled.get(Field::GrainSales, farmer), 2);
        assert_eq!(settled.get(Field::Grain, farmer), 10);
    }
    assert_eq!(settled.get(Field::Transit, dealer), 24);
    assert_eq!(simulation.snapshot.cash, state.initial_cash);
    Ok(())
}

#[test]
fn grain_distributor_keeps_enough_cash_to_handle_its_stock_on_gpu() -> Result<()> {
    let mut config = grain_dealer_scenario(1000, 100_000)?.config().clone();
    config.prices[0] = 10;
    let dealer = &mut config.population.as_mut().unwrap().firms[1];
    dealer.cash = 500;
    dealer.wage = 10;
    let scenario = Scenario::new(config)?;
    let Row(dealer) = scenario.row_of(Identity(14)).unwrap();
    let mut state = scenario.initial()?;
    state.set(Field::LandPlots, 0, 1);
    state.set(Field::Demand, dealer, 24);
    let mut simulation = resume_state(&scenario, &state)?;
    simulation.advance()?;
    let cleared = simulation.download()?;
    let stock = cleared.get(Field::Transit, dealer);
    let wage_bill = cleared.get(Field::Wage, dealer) * cleared.get(Field::LaborMinutes, dealer);
    assert!(stock > 0);
    assert_eq!(cleared.get(Field::GrainSales, 0), stock);
    assert!(cleared.get(Field::Cash, dealer) >= stock.div_ceil(24) * wage_bill);
    Ok(())
}

#[test]
fn planted_wheat_responds_to_carryover_sales_and_paid_work_on_gpu() -> Result<()> {
    for (stock, demand, wage, planting) in [
        (40, 0, 1, 0),
        (40, 365, 1, 4),
        (900, 365, 1, 0),
        (40, 365, 100, 0),
    ] {
        let scenario = household_wheat_market(stock, 100_000, wage)?;
        let mut state = scenario.initial()?;
        state.day = 100;
        let Row(timber) = scenario.row_of(Identity(17)).unwrap();
        state.set(Field::Job, 0, timber as u64 + 1);
        state.set(Field::JobDaysRemaining, 0, 10);
        state.set(Field::LandPlots, 0, 1);
        state.set(Field::ExpectedGrainSales, 0, demand);
        state.set(Field::Demand, timber, 100);
        let mut simulation = resume_state(&scenario, &state)?;
        for phase in &Phase::ALL[..5] {
            simulation.phase(*phase, bad_econ_simulation::Trace::Discard)?;
        }
        let planted = simulation.download()?;
        assert_eq!(planted.get(Field::Employer, 0), timber as u64 + 1);
        assert_eq!(planted.get(Field::CropWork, 0), planting);
        assert_eq!(planted.get(Field::Grain, 0), stock - planting.div_ceil(80));
    }
    Ok(())
}

#[test]
fn mill_buys_wheat_directly_at_one_hundred_hectares_but_never_from_households_on_gpu() -> Result<()>
{
    let mut config = household_wheat_market(1000, 100_000, 1)?.config().clone();
    config.land_access = Some(LandAccess {
        total_plots: 101,
        allocations: vec![],
    });
    let farm = &mut config.population.as_mut().unwrap().firms[1];
    farm.good = Good::Grain;
    farm.position.x = 500;
    farm.inventories[Good::Grain] = 100;
    let scenario = Scenario::new(config)?;
    let Row(mill) = scenario.row_of(Identity(13)).unwrap();
    let Row(farm) = scenario.row_of(Identity(14)).unwrap();
    for (owned, leased, direct) in [(99, 0, false), (99, 1, true), (100, 0, true)] {
        let mut state = scenario.initial()?;
        state.set(Field::FarmHectares, farm, owned);
        state.set(Field::OccupiedPlots, farm, leased);
        state.set(Field::LandPlots, 0, 1);
        state.set(Field::Demand, mill, 100);
        let mut simulation = resume_state(&scenario, &state)?;
        simulation.advance()?;
        let state = simulation.download()?;
        assert_eq!(state.get(Field::Sales, farm) > 0, direct);
        assert_eq!(state.get(Field::Transit, mill) > 0, direct);
        assert!(state.get(Field::Grain, 0) > state.get(Field::GrainReserve, 0));
        assert_eq!(state.get(Field::GrainSales, 0), 0);
    }
    Ok(())
}

#[test]
fn distributor_with_a_bread_business_restocks_grain_for_a_mill_on_gpu() -> Result<()> {
    let mut config = grain_dealer_scenario(1000, 100_000)?.config().clone();
    config.distributors[0].good = Good::Bread;
    let store = config.distributors[0].clone();
    config.stores.push(enterprise::Distributor {
        firm: Identity(15),
        ..store
    });
    let shop = &mut config.population.as_mut().unwrap().firms[2];
    shop.good = Good::Bread;
    shop.technique = Technique::new(60, 1, 1)?;
    shop.position.x = 500;
    shop.price = 600;
    shop.inventories = PerGood::default();
    shop.cash = 100_000;
    let customer = &mut config.population.as_mut().unwrap().households[2];
    customer.position.x = 500;
    customer.inventories[Good::Bread] = 0;
    let dealer = &mut config.population.as_mut().unwrap().firms[1];
    dealer.good = Good::Bread;
    dealer.technique = Technique::new(60, 1, 1)?;
    dealer.inventories[Good::Bread] = 20;
    let scenario = Scenario::new(config)?;
    let mut state = scenario.initial()?;
    let Row(mill) = scenario.row_of(Identity(13)).unwrap();
    let Row(dealer) = scenario.row_of(Identity(14)).unwrap();
    state.set(Field::Job, 1, dealer as u64 + 1);
    state.set(Field::JobDaysRemaining, 1, 10);
    state.set(Field::LandPlots, 0, 1);
    state.set(Field::Demand, mill, 100);
    let device = support::device(64)?;
    let mut simulation = resume_state(&scenario, &state)?;
    simulation.advance()?;
    let first = simulation.download()?;
    assert!(first.get(Field::Bread, dealer) < 20);
    assert!(first.get(Field::Sales, dealer) > 0);
    let mut replay = Simulation::from_checkpoint(simulation.checkpoint()?, device)?;
    for _ in 0..2 {
        simulation.advance()?;
        replay.advance()?;
    }
    let state = simulation.download()?;
    assert_eq!(state, replay.download()?);
    assert!(state.get(Field::Transit, mill) > 0);
    assert!(state.get(Field::Sales, dealer) > 0);
    assert_eq!(state.get(Field::Produced, dealer), 0);
    assert!(state.get(Field::Sales, dealer) <= state.get(Field::RetailOpen, dealer));
    Ok(())
}

fn grain_review_market(wage: u32) -> Result<Scenario> {
    let mut config = ScenarioFixture::of(&household_wheat_market(1000, 0, wage)?)
        .fixed_wages()
        .config();
    config.wage = 100;
    config.behavior.price_response = PerMille::WHOLE;
    config.population.as_mut().unwrap().households[0].cash = 0;
    Scenario::new(config)
}

#[test]
fn household_grain_markdowns_use_paid_work_and_sales_over_the_review_period_on_gpu() -> Result<()> {
    for (job_demand, wage, previous_rate, previous_sales, expected) in [
        (0, 100, 0, 0, 19),
        (100, 1, 0, 0, 19),
        (0, 100, 2, 0, 20),
        (0, 100, 0, 1, 20),
    ] {
        let scenario = grain_review_market(wage)?;
        let Row(timber) = scenario.row_of(Identity(17)).unwrap();
        let mut state = scenario.initial()?;
        state.day = 29;
        state.set(Field::GrainQuote, 0, 20);
        state.set(Field::LandPlots, 0, 1);
        state.set(Field::Job, 0, timber as u64 + 1);
        state.set(Field::JobDaysRemaining, 0, 10);
        state.set(Field::Demand, timber, job_demand);
        state.set(Field::GrossIncome, 0, 500_000);
        state.set(Field::OpeningGrossIncome, 0, 500_000);
        state.set(
            Field::GrainReviewMinutes,
            0,
            60 * u64::from(previous_rate > 0),
        );
        state.set(Field::GrainReviewEarnings, 0, 60 * previous_rate);
        state.set(Field::GrainReviewSales, 0, previous_sales);
        let mut simulation = resume_state(&scenario, &state)?;
        simulation.advance()?;
        let after = simulation.download()?;
        assert_eq!(after.get(Field::GrainReviewEarnings, 0), 0);
        assert_eq!(after.get(Field::GrainReviewMinutes, 0), 0);
        assert_eq!(after.get(Field::GrainReviewSales, 0), 0);
        assert_eq!(after.get(Field::Hours, 0) > 0, job_demand > 0);
        assert_eq!(after.get(Field::GrainQuote, 0), expected);
    }
    Ok(())
}

#[test]
fn a_household_carries_actual_paid_work_into_its_next_grain_review_on_gpu() -> Result<()> {
    let scenario = grain_review_market(2)?;
    let Row(timber) = scenario.row_of(Identity(17)).unwrap();
    let mut initial = scenario.initial()?;
    initial.day = 28;
    for (field, value) in [
        (Field::LandPlots, 1),
        (Field::Job, timber as u64 + 1),
        (Field::JobDaysRemaining, 10),
        (Field::GrainQuote, 20),
    ] {
        initial.set(field, 0, value);
    }
    initial.set(Field::Demand, timber, 100);
    let device = support::device(64)?;
    let mut live = resume_state(&scenario, &initial)?;
    live.advance()?;
    let midway = live.download()?;
    let minutes = midway.get(Field::Hours, 0) + midway.get(Field::CartageMinutes, 0);
    let earnings = midway.get(Field::GrossIncome, 0) - midway.get(Field::OpeningGrossIncome, 0)
        + midway.get(Field::CartageIncome, 0);
    assert!(minutes > 0 && earnings > 0);
    assert_eq!(midway.get(Field::GrainReviewMinutes, 0), minutes);
    assert_eq!(midway.get(Field::GrainReviewEarnings, 0), earnings);
    assert_eq!(
        midway.get(Field::GrainReviewSales, 0),
        midway.get(Field::GrainSales, 0)
    );
    let mut restored = Simulation::from_checkpoint(live.checkpoint()?, device)?;
    live.advance()?;
    restored.advance()?;
    let after = live.download()?;
    assert_eq!(restored.download()?, after);
    assert_eq!(after.get(Field::GrainQuote, 0), 20);
    assert_eq!(after.get(Field::GrainReviewMinutes, 0), 0);
    assert_eq!(after.get(Field::GrainReviewEarnings, 0), 0);
    Ok(())
}
