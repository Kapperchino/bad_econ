use super::fixtures::{ScenarioFixture, resume_state};
use anyhow::Result;
use bad_econ_compute::testing as support;
use bad_econ_domain::{measures::GRAMS_PER_KILOGRAM, railway::*, *};
use bad_econ_simulation::Simulation;

fn network() -> Result<ScenarioConfig> {
    let mut config = ScenarioFixture::baseline(4, 42, Experiment::Transport)?
        .inert_behavior()
        .stable_population()
        .without_famine()
        .retained_profits()
        .fixed_forecasts()
        .without_entrepreneurs()
        .config();
    config.firms = 6;
    config.wage = 12;
    config.search_radius = 1000;
    config.shipment_speed = 100;
    config.coverage = 2;
    config.railway = RailwayConfig {
        connections: Vec::new(),
        sharing_agreements: Vec::new(),
        speed_multiplier: 10,
        length_unit: 1000,
        units_per_level: 100,
        construction: RailMaterials {
            coal: 4,
            steel: 6,
            locomotives: 2,
        },
        maintenance: RailUpkeep {
            steel: MAINTENANCE_TRACK_UNITS,
            locomotives: MAINTENANCE_TRACK_UNITS,
        },
        fuel: FUEL_UNITS,
        companies: vec![
            RailwayCompany {
                firm: Identity(11),
                freight_rate: 2,
                access_fee: 3,
                sharing: RailSharing::Shared,
            },
            RailwayCompany {
                firm: Identity(12),
                freight_rate: 3,
                access_fee: 5,
                sharing: RailSharing::Shared,
            },
        ],
        segments: vec![
            RailSegment {
                company: Identity(11),
                from: Position { x: 0, y: 0 },
                to: Position { x: 400, y: 0 },
            },
            RailSegment {
                company: Identity(12),
                from: Position { x: 400, y: 0 },
                to: Position { x: 900, y: 0 },
            },
        ],
    };
    config.population = Some(Population {
        households: (1..=4)
            .map(|identity| HouseholdSeed {
                identity: Identity(identity),
                position: Position { x: 900, y: 0 },
                cash: match identity {
                    1 => 1000,
                    _ => 0,
                },
                inventories: {
                    let mut stock = match identity {
                        1 => PerGood::default(),
                        _ => Good::food([0, 0, 100]),
                    };
                    stock[Good::Fodder] = 1000;
                    stock
                },
                fatigue: 0,
            })
            .collect(),
        firms: [
            Good::Bread,
            Good::Railway,
            Good::Railway,
            Good::Coal,
            Good::Steel,
            Good::Locomotives,
        ]
        .into_iter()
        .enumerate()
        .map(|(index, good)| {
            let mut inventories = PerGood::default();
            match good {
                Good::Bread => inventories[Good::Bread] = 1000,
                Good::Railway => {
                    inventories[Good::Coal] = 20;
                    inventories[Good::Steel] = 20;
                    inventories[Good::Locomotives] = 20;
                    inventories[Good::Fodder] = 1000;
                }
                _ => (),
            }
            FirmSeed {
                identity: Identity(10 + index as u64),
                position: Position { x: 0, y: 0 },
                owner: Identity((index % 4 + 1) as u64),
                good,
                cash: match good {
                    Good::Bread => 10_000,
                    Good::Railway => 60,
                    _ => 0,
                },
                inventories,
                capacity: match good {
                    Good::Railway => 0,
                    _ => 1,
                },
                technique: match good {
                    Good::Railway => Technique::railway(),
                    _ => Technique::new(60, u32::from(good.inputs()[0].is_some()), 1).unwrap(),
                },
                wage: match good {
                    Good::Bread => 10_000,
                    _ => 1,
                },
                price: match good {
                    Good::Railway => Carting::of(config.shifts).nominal_fare(config.wage),
                    _ => 10,
                },
            }
        })
        .collect(),
    });
    Ok(config)
}

fn restocking_network(shops: u32) -> Result<ScenarioConfig> {
    let mut config = network()?;
    let population = config.population.as_mut().unwrap();
    for household in &mut population.households {
        household.inventories[Good::Bread] = 100;
    }
    super::fixtures::add_bread_shops(
        &mut config,
        20..20 + u64::from(shops),
        Position { x: 900, y: 0 },
        60,
    )?;
    config
        .population
        .iter_mut()
        .flat_map(|population| &mut population.firms)
        .filter(|firm| firm.position.x == 900)
        .for_each(|shop| shop.price = 40);
    Ok(config)
}

const RAIL_FEE: u64 = 2 * 2 + 5;

fn wagon_kilograms(quantity: u64) -> u64 {
    (quantity * u64::from(Vehicle::Wagon.freight_grams(Good::Bread)))
        .div_ceil(u64::from(GRAMS_PER_KILOGRAM))
}

fn delivered(state: &State, scenario: &Scenario, day: usize) -> u64 {
    state.values.at(state
        .shipment_coordinate(
            Good::Bread,
            day % scenario.ring(),
            scenario.layout(),
            scenario.row_of(Identity(20)).unwrap().0,
        )
        .0 as usize)
}

#[test]
fn connected_railways_charge_freight_and_foreign_track_fees_on_gpu() -> Result<()> {
    let scenario = Scenario::new(restocking_network(1)?)?;
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    simulation.advance()?;
    let state = simulation.download()?;
    let Row(shop) = scenario.row_of(Identity(20)).unwrap();
    let quantity = state.get(Field::Purchased, shop);
    assert!(quantity > 0);
    assert_eq!(delivered(&state, &scenario, 1), quantity);
    let carried = wagon_kilograms(quantity);
    assert_eq!(
        state.get(Field::Cash, shop),
        60 - quantity * 10 - carried * RAIL_FEE
    );
    assert_eq!(state.get(Field::Cash, 4), 10_000 + quantity * 10);
    assert_eq!(state.get(Field::Cash, 5), carried * 2 * 2);
    assert_eq!(state.get(Field::Cash, 6), carried * 5);
    assert_eq!(state.get(Field::BusinessRevenue, 5), carried * 2 * 2);
    assert_eq!(state.get(Field::BusinessRevenue, 6), carried * 5);
    assert_eq!(state.get(Field::DeliveryEscrow, shop), 0);
    for firm in [5, 6] {
        assert_eq!(
            state.get(Field::Plan, firm) - state.get(Field::Slots, firm),
            1
        );
        let payroll: u64 = (0..4)
            .filter(|&worker| state.get(Field::Employer, worker) == firm as u64 + 1)
            .map(|worker| state.get(Field::GrossIncome, worker))
            .sum();
        assert_eq!(payroll, 60);
    }
    assert_eq!(simulation.snapshot.used[Good::Coal], 2 * (4 + carried));
    assert_eq!(simulation.snapshot.used[Good::Steel], 12);
    assert_eq!(simulation.snapshot.used[Good::Locomotives], 4);
    let encoded = serde_json::to_vec(&simulation.checkpoint()?)?;
    let mut replay =
        Simulation::from_checkpoint(serde_json::from_slice(&encoded)?, support::device(64)?)?;
    for _ in 0..4 {
        simulation.advance()?;
        replay.advance()?;
        let state = simulation.download()?;
        assert_eq!(state, replay.download()?);
        assert_eq!(simulation.snapshot.cash, state.initial_cash);
        assert!((0..scenario.config().households as usize).all(|actor| {
            state.get(Field::Hours, actor)
                + state.get(Field::Time, actor)
                + state.get(Field::CartageMinutes, actor)
                <= u64::from(scenario.config().work_cap)
        }));
    }
    simulation.checkpoint()?.restore()?;
    Ok(())
}

#[test]
fn merchant_ranks_suppliers_by_the_quoted_rail_fee_on_gpu() -> Result<()> {
    let mut config = restocking_network(1)?;
    let firms = &mut config.population.as_mut().unwrap().firms;
    let mut alternate = firms[0].clone();
    alternate.identity = Identity(30);
    alternate.position = Position { x: 400, y: 0 };
    alternate.price = 17;
    firms.push(alternate);
    firms
        .iter_mut()
        .find(|firm| firm.identity == Identity(20))
        .unwrap()
        .cash = 1_000;
    config.firms = firms.len() as u32;
    let scenario = Scenario::new(config)?;
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    simulation.advance()?;
    let state = simulation.download()?;
    let Row(supplier) = scenario.row_of(Identity(10)).unwrap();
    let Row(alternate) = scenario.row_of(Identity(30)).unwrap();
    let Row(shop) = scenario.row_of(Identity(20)).unwrap();
    assert!(state.get(Field::Sales, supplier) > 0);
    assert_eq!(state.get(Field::Sales, alternate), 0);
    let unit_fare = (RAIL_FEE * u64::from(Vehicle::Wagon.freight_grams(Good::Bread)))
        .div_ceil(u64::from(GRAMS_PER_KILOGRAM));
    assert_eq!(state.get(Field::ReplacementCost, shop), 10 + unit_fare);
    let quantity = state.get(Field::Purchased, shop);
    assert_eq!(
        state.get(Field::Cash, shop),
        1_000 - quantity * 10 - wagon_kilograms(quantity) * RAIL_FEE
    );
    Ok(())
}

#[test]
fn disconnected_or_unbuilt_tracks_use_animals_on_gpu() -> Result<()> {
    for missing in [
        None,
        Some(Good::Coal),
        Some(Good::Steel),
        Some(Good::Locomotives),
    ] {
        let mut config = restocking_network(1)?;
        match missing {
            None => config.railway.segments[1].from.x = 401,
            Some(good) => config.population.as_mut().unwrap().firms[2].inventories[good] = 0,
        }
        let scenario = Scenario::new(config)?;
        let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
        simulation.advance()?;
        let state = simulation.download()?;
        let Row(shop) = scenario.row_of(Identity(20)).unwrap();
        let quantity = state.get(Field::Purchased, shop);
        assert!(quantity > 0);
        assert_eq!(delivered(&state, &scenario, 9), quantity);
        assert_eq!(delivered(&state, &scenario, 1), 0);
        let kilogram_days = (quantity * 9 * u64::from(Vehicle::Cart.freight_grams(Good::Bread)))
            .div_ceil(u64::from(GRAMS_PER_KILOGRAM));
        let asked = Carting::of(scenario.config().shifts).nominal_fare(scenario.config().wage);
        let charge = (kilogram_days * u64::from(asked)).div_ceil(u64::from(CART_LOAD_KILOGRAMS));
        let paid = 60 - quantity * 10 - state.get(Field::Cash, shop);
        assert_eq!(state.get(Field::Cash, 4), 10_000 + quantity * 10);
        assert!((1..=charge).contains(&paid));
        let carted = |field| {
            (0..state.actors.len())
                .map(|carter| state.get(field, carter))
                .sum::<u64>()
        };
        assert_eq!(carted(Field::CartageIncome), paid);
        assert!(carted(Field::CartageMinutes) > 0);
        assert_eq!(carted(Field::RailRevenue), 0);
        assert_eq!(state.get(Field::RoadFreight, shop), 0);
        assert_eq!(state.get(Field::CartagePayable, shop), 0);
        if missing.is_some() {
            assert_eq!(state.get(Field::RailBuilt, 6), 0);
            for good in [Good::Coal, Good::Steel, Good::Locomotives] {
                assert_eq!(
                    state
                        .values
                        .at((USED_FIELDS + good as usize - 1) * state.actors.len() + 6),
                    0
                );
            }
        }
    }
    Ok(())
}

#[test]
fn private_tracks_require_a_directional_sharing_agreement_on_gpu() -> Result<()> {
    for agreements in [
        Vec::new(),
        vec![RailAgreement {
            owner: Identity(12),
            carrier: Identity(11),
        }],
        vec![RailAgreement {
            owner: Identity(11),
            carrier: Identity(12),
        }],
    ] {
        let shared = agreements
            .first()
            .is_some_and(|agreement| agreement.owner == Identity(12));
        let mut config = restocking_network(1)?;
        config.railway.companies[1].sharing = RailSharing::Private;
        config.railway.sharing_agreements = agreements;
        let scenario = Scenario::new(config)?;
        let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
        simulation.advance()?;
        let state = simulation.download()?;
        let Row(shop) = scenario.row_of(Identity(20)).unwrap();
        let quantity = state.get(Field::Purchased, shop);
        assert!(quantity > 0);
        assert_eq!(
            delivered(&state, &scenario, 1),
            if shared { quantity } else { 0 }
        );
        assert_eq!(
            state.get(Field::RailRevenue, 6),
            if shared {
                wagon_kilograms(quantity) * 5
            } else {
                0
            }
        );
        simulation.checkpoint()?.restore()?;
    }
    Ok(())
}

#[test]
fn concurrent_shared_freight_preserves_capacity_payments_and_checkpoints_on_gpu() -> Result<()> {
    let shops = 261;
    for capacity in [7, 1000] {
        let mut config = restocking_network(shops)?;
        config.railway.units_per_level = capacity;
        for company in &mut config.population.as_mut().unwrap().firms[1..3] {
            company.inventories[Good::Coal] = 2 * u64::from(capacity);
        }
        let scenario = Scenario::new(config)?;
        let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
        simulation.advance()?;
        let state = simulation.download()?;
        let Row(first_shop) = scenario.row_of(Identity(20)).unwrap();
        let rail_units = (first_shop..first_shop + shops as usize)
            .map(|buyer| {
                state.values.at(state
                    .shipment_coordinate(Good::Bread, 1, scenario.layout(), buyer)
                    .0 as usize)
            })
            .sum::<u64>();
        let per_shop = wagon_kilograms(1);
        assert_eq!(
            rail_units,
            (u64::from(capacity) / per_shop).min(u64::from(shops))
        );
        let carried = rail_units * per_shop;
        assert_eq!(state.get(Field::RailRevenue, 5), carried * 2 * 2);
        assert_eq!(state.get(Field::RailRevenue, 6), carried * 5);
        for company in [5, 6] {
            assert_eq!(
                state.get(Field::Railway, company),
                u64::from(capacity) - carried
            );
        }
        simulation.checkpoint()?.restore()?;
    }
    Ok(())
}

#[test]
fn one_shop_ships_several_orders_within_the_tracks_capacity_on_gpu() -> Result<()> {
    for (capacity, orders_by_rail) in [(7, 1), (1000, 2)] {
        let mut config = restocking_network(1)?;
        config.railway.units_per_level = capacity;
        let population = config.population.as_mut().unwrap();
        let shop = population
            .firms
            .iter_mut()
            .find(|firm| firm.identity == Identity(20))
            .unwrap();
        shop.cash = 10_000;
        let bakery = &mut population.firms[0];
        bakery.inventories[Good::Bread] = 5;
        let second = FirmSeed {
            identity: Identity(40),
            ..bakery.clone()
        };
        population.firms.push(second);
        config.firms += 1;
        let scenario = Scenario::new(config)?;
        let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
        simulation.advance()?;
        let state = simulation.download()?;
        let Row(shop) = scenario.row_of(Identity(20)).unwrap();
        let sold = [Identity(10), Identity(40)].map(|bakery| {
            let Row(bakery) = scenario.row_of(bakery).unwrap();
            state.get(Field::Sales, bakery)
        });
        let bought = state.get(Field::Purchased, shop);
        assert_eq!(sold, [5, 5]);
        assert_eq!(sold.iter().sum::<u64>(), bought);
        let by_rail = delivered(&state, &scenario, 1);
        assert_eq!(by_rail, 5 * orders_by_rail);
        let by_road = (2..scenario.ring())
            .map(|day| delivered(&state, &scenario, day))
            .sum::<u64>();
        assert_eq!(by_road, bought - by_rail);
        let carried = orders_by_rail * wagon_kilograms(5);
        assert_eq!(state.get(Field::RailRevenue, 5), carried * 2 * 2);
        assert_eq!(state.get(Field::RailRevenue, 6), carried * 5);
        simulation.checkpoint()?.restore()?;
    }
    Ok(())
}

#[test]
fn freight_waits_for_workers_then_dispatches_after_checkpoint_restore_on_gpu() -> Result<()> {
    let mut config = restocking_network(1)?;
    let working_age = config.legislation.setting(Statute::ChildLabor) * calendar::DAYS_PER_YEAR;
    config.demography.people = (1..=4)
        .map(|household| demography::PersonSeed {
            identity: demography::PersonIdentity(100 + household),
            household: Identity(household),
            age_days: working_age - 2,
            sex: demography::Sex::Male,
        })
        .collect();
    let scenario = Scenario::new(config)?;
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    simulation.advance()?;
    let state = simulation.download()?;
    let Row(shop) = scenario.row_of(Identity(20)).unwrap();
    let quantity = state.get(Field::Purchased, shop);
    assert!(quantity > 0);
    let fare = Carting::of(scenario.config().shifts).fare(scenario.config().wage, Good::Bread, 9);
    assert_eq!(state.get(Field::DeliveryEscrow, shop), quantity * fare);
    assert_eq!(state.get(Field::CartagePayable, shop), 0);
    assert_eq!(state.get(Field::RoadFreight, shop), quantity);
    assert_eq!(delivered(&state, &scenario, 9), 0);
    assert_eq!(simulation.snapshot.economy.transport_workers, 0);
    assert_eq!(simulation.snapshot.economy.cartage_receipts, 0);
    for firm in [5, 6] {
        assert_eq!(state.get(Field::RailBuilt, firm), 0);
        assert_eq!(state.get(Field::Used, firm), 0);
    }
    let checkpoint = simulation.checkpoint()?;
    let mut resumed = Simulation::from_checkpoint(checkpoint, support::device(64)?)?;
    let mut receipts = 0;
    for _ in 0..4 {
        simulation.advance()?;
        resumed.advance()?;
        receipts += simulation.snapshot.economy.cartage_receipts;
        assert_eq!(resumed.snapshot, simulation.snapshot);
    }
    assert!(receipts > 0);
    let settled = simulation.download()?;
    assert_eq!(settled.get(Field::RoadFreight, shop), 0);
    assert_eq!(settled.get(Field::DeliveryEscrow, shop), 0);
    assert_eq!(settled, resumed.download()?);
    Ok(())
}

struct WaitingOrder {
    waiting: u64,
    cash: u64,
    reserved: u64,
    owed: u64,
}

fn order_with_idle_carters_asking(asked: u32, purse: u64) -> Result<WaitingOrder> {
    let mut config = restocking_network(1)?;
    config.railway.segments.clear();
    let population = config.population.as_mut().unwrap();
    population
        .households
        .iter_mut()
        .for_each(|household| household.inventories[Good::Fodder] = 0);
    for firm in &mut population.firms {
        match (firm.identity, firm.good) {
            (Identity(20), _) => firm.cash = purse,
            (_, Good::Railway) => {
                firm.price = asked;
                firm.cash = 0;
                firm.inventories[Good::Fodder] = 0;
            }
            _ => (),
        }
    }
    let scenario = Scenario::new(config)?;
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    simulation.advance()?;
    let state = simulation.download()?;
    simulation.checkpoint()?.restore()?;
    let Row(shop) = scenario.row_of(Identity(20)).unwrap();
    let read = |field| state.get(field, shop);
    Ok(WaitingOrder {
        waiting: read(Field::RoadFreight),
        cash: read(Field::Cash),
        reserved: read(Field::DeliveryEscrow),
        owed: read(Field::CartagePayable),
    })
}

#[test]
fn a_shop_budgets_and_reserves_what_carters_ask_on_gpu() -> Result<()> {
    const BREAD: u64 = 10;
    const PURSE: u64 = 35;
    let config = network()?;
    let nominal = Carting::of(config.shifts).nominal_fare(config.wage);
    let cheap = nominal / 4;
    let fare = |asked| Carting::carriage(asked, Good::Bread, 9);

    let unaffordable = order_with_idle_carters_asking(nominal, PURSE)?;
    assert_eq!(unaffordable.waiting, 0);
    assert_eq!(unaffordable.cash, PURSE);

    let order = order_with_idle_carters_asking(cheap, PURSE)?;
    assert_eq!(order.waiting, 1);
    assert_eq!(order.reserved, fare(cheap));
    assert_eq!(order.cash + BREAD + order.reserved, PURSE);
    assert_eq!(order.reserved + order.owed, fare(nominal));
    Ok(())
}

#[test]
fn a_family_buys_bread_in_person_without_a_carrier_on_gpu() -> Result<()> {
    let mut config = network()?;
    let population = config.population.as_mut().unwrap();
    population.households[0].cash = 10;
    for firm in &mut population.firms {
        firm.cash = 0;
    }
    let scenario = Scenario::new(config)?;
    let mut simulation = Simulation::new(scenario, support::device(64)?)?;
    simulation.advance()?;
    let state = simulation.download()?;
    assert_eq!(state.get(Field::Purchased, 0), 1);
    assert_eq!(state.get(Field::Consumed, 0), 1);
    assert_eq!(state.get(Field::Cash, 0), 0);
    assert_eq!(state.get(Field::Cash, 4), 10);
    assert_eq!(state.get(Field::Transit, 0), 0);
    assert_eq!(state.get(Field::OutboundFreight, 4), 0);
    assert_eq!(simulation.snapshot.economy.cartage_receipts, 0);
    assert_eq!(simulation.snapshot.cash, state.initial_cash);
    Ok(())
}

#[test]
fn short_days_need_more_hands_to_keep_the_same_track_running_on_gpu() -> Result<()> {
    let crews = |limit: u32| -> Result<State> {
        let mut config = restocking_network(1)?;
        config.shifts = shifts::ShiftLengths::Historical;
        config.work_cap = 880;
        config.reserved_minutes = 560;
        config.legislation = config.legislation.enact(Statute::WorkdayLimit, limit)?;
        config
            .population
            .as_mut()
            .unwrap()
            .firms
            .iter_mut()
            .filter(|firm| firm.good == Good::Railway)
            .for_each(|firm| {
                firm.cash = 1_000;
                firm.technique.labor_minutes = 720;
            });
        let scenario = Scenario::new(config)?;
        let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
        simulation.advance()?;
        let state = simulation.download()?;
        assert_eq!(
            simulation.snapshot,
            ObservationSnapshot::from_state(&scenario, &state)?
        );
        Ok(state)
    };
    let workers =
        |state: &State, firm| state.get(Field::Plan, firm) - state.get(Field::Slots, firm);
    let customary = crews(shifts::MAXIMUM_WORKDAY)?;
    let limited = crews(360)?;
    for firm in [5, 6] {
        assert_eq!(customary.get(Field::RailOperating, firm), 1);
        assert_eq!(limited.get(Field::RailOperating, firm), 1);
        assert_eq!(customary.get(Field::LaborMinutes, firm), 720);
        assert_eq!(limited.get(Field::LaborMinutes, firm), 720);
        assert_eq!(workers(&customary, firm), 1);
        assert_eq!(workers(&limited, firm), 2);
    }
    Ok(())
}

#[test]
fn funded_transport_companies_can_run_wagons_without_tracks_on_gpu() -> Result<()> {
    let mut config = restocking_network(1)?;
    config.railway.segments.clear();
    let scenario = Scenario::new(config)?;
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    simulation.advance()?;
    let state = simulation.download()?;
    let company_receipts: u64 = [5, 6]
        .into_iter()
        .map(|firm| state.get(Field::CartageIncome, firm))
        .sum();
    assert!(company_receipts > 0);
    assert_eq!(simulation.snapshot.economy.transport_workers, 2);
    for firm in [5, 6] {
        assert_eq!(state.get(Field::RailOperating, firm), 0);
        assert_eq!(state.get(Field::RailRevenue, firm), 0);
        assert_eq!(
            state.get(Field::BusinessRevenue, firm),
            state.get(Field::CartageIncome, firm)
        );
        assert!(state.get(Field::CartageMinutes, firm) <= 60);
    }
    assert_eq!(delivered(&state, &scenario, 9), 1);
    assert_eq!(
        simulation.snapshot.economy.cartage_receipts,
        company_receipts
    );
    assert_eq!(
        simulation.snapshot,
        ObservationSnapshot::from_state(&scenario, &state)?
    );
    Ok(())
}

#[test]
fn a_household_ships_its_grain_surplus_to_a_distributor_by_rail_on_gpu() -> Result<()> {
    let mut config = network()?;
    config.household_production = enterprise::HouseholdProduction::industrial();
    let population = config.population.as_mut().unwrap();
    for household in &mut population.households {
        household.inventories[Good::Bread] = 1000;
    }
    let farmer = &mut population.households[0];
    farmer.position = Position { x: 0, y: 0 };
    farmer.inventories[Good::Grain] = 93;
    let dealer = &mut population.firms[0];
    dealer.good = Good::Grain;
    dealer.technique = Technique::new(5, 0, 24)?;
    dealer.wage = 12;
    dealer.price = 300;
    dealer.position = Position { x: 900, y: 0 };
    config.distributors.push(enterprise::Distributor {
        firm: dealer.identity,
        good: Good::Grain,
        handling_minutes: 5,
        units_per_shift: 24,
        reserve_days: 3,
        margin_per_mille: PerMille::literal(250),
    });
    let scenario = Scenario::new(config)?;
    let mut state = scenario.initial()?;
    let Row(dealer) = scenario.row_of(Identity(10)).unwrap();
    state.set(Field::LandPlots, 0, 1);
    state.set(Field::Demand, dealer, 100);
    let mut simulation = resume_state(&scenario, &state)?;
    simulation.advance()?;
    let delivered = simulation.download()?;
    let carried = u64::from(Vehicle::Wagon.freight_grams(Good::Grain))
        .div_ceil(u64::from(GRAMS_PER_KILOGRAM));
    let grain_price = u64::from(scenario.config().prices[0]);
    assert!(
        carried * RAIL_FEE
            < Carting::of(scenario.config().shifts).fare(scenario.config().wage, Good::Grain, 9)
    );
    assert_eq!(delivered.get(Field::GrainSales, 0), 1);
    assert_eq!(delivered.get(Field::Grain, 0), 92);
    assert_eq!(
        delivered.get(Field::ReplacementCost, dealer),
        grain_price + carried * RAIL_FEE
    );
    assert_eq!(delivered.get(Field::RoadFreight, dealer), 0);
    assert_eq!(
        delivered.values.at(delivered
            .shipment_coordinate(Good::Grain, 1, scenario.layout(), dealer)
            .0 as usize),
        1
    );
    assert_eq!(
        delivered.get(Field::Cash, 0),
        1000 + delivered.get(Field::GrossIncome, 0) + grain_price
    );
    assert_eq!(delivered.get(Field::RailRevenue, 5), carried * 2 * 2);
    assert_eq!(delivered.get(Field::RailRevenue, 6), carried * 5);
    simulation.checkpoint()?.restore()?;
    Ok(())
}
