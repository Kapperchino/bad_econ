use super::support;
use anyhow::Result;
use bad_econ::domain::PerMille;
use bad_econ::domain::ScenarioVersion;
use bad_econ::{
    domain::{
        enterprise::{Distributor, HouseholdProduction},
        *,
    },
    simulation::{Simulation, Trace},
};

fn economy() -> Result<Scenario> {
    let mut config = Scenario::baseline(3, 17, Experiment::Baseline)?
        .config()
        .clone();
    config.version = ScenarioVersion::try_from(7)?;
    config.search_radius = 600;
    config.shipment_speed = 600;
    config.coverage = 2;
    config.distribution_rate = 0;
    config.forecast_weight = 0;
    config.behavior.price_response = PerMille::ZERO;
    config.demography.annual_births_per_million_fertile_women = 0;
    config.demography.mortality.background_annual_ppm = [0; 5];
    config.demography.mortality.occupational_annual_ppm = [0; Good::COUNT];
    config.population = Some(Population {
        households: (1..=3)
            .map(|identity| HouseholdSeed {
                identity,
                position: Position { x: 999, y: 0 },
                cash: 10_000,
                inventories: [0; Good::COUNT],
                fatigue: 0,
            })
            .collect(),
        firms: vec![
            FirmSeed {
                identity: 4,
                position: Position { x: 0, y: 0 },
                owner: 1,
                good: Good::Bread,
                cash: 10_000,
                inventories: Good::food([0, 200, 200]),
                capacity: 2,
                technique: Technique::new(60, 10, 10)?,
                wage: 1,
                price: 10,
            },
            FirmSeed {
                identity: 5,
                position: Position { x: 500, y: 0 },
                owner: 2,
                good: Good::Bread,
                cash: 10_000,
                inventories: [0; Good::COUNT],
                capacity: 1,
                technique: Technique::new(60, 10, 10)?,
                wage: 1,
                price: 15,
            },
            FirmSeed {
                identity: 6,
                position: Position { x: 0, y: 0 },
                owner: 3,
                good: Good::Grain,
                cash: 0,
                inventories: [0; Good::COUNT],
                capacity: 1,
                technique: Technique::new(60, 0, 10)?,
                wage: 1,
                price: 5,
            },
        ],
    });
    config.distributors = vec![Distributor {
        firm: 5,
        good: Good::Bread,
        handling_minutes: 60,
        units_per_shift: 24,
        reserve_days: 3,
        margin_per_mille: PerMille::literal(250),
    }];
    Scenario::new(config)
}

#[test]
fn producers_and_distributors_reserve_for_at_most_installed_capacity_on_gpu() -> Result<()> {
    let mut config = economy()?.config().clone();
    config.household_production = HouseholdProduction::industrial();
    config.behavior.wage_increment = 0;
    let scenario = Scenario::new(config)?;
    let bakery = scenario.index_of(4).unwrap();
    let dealer = scenario.index_of(5).unwrap();
    let mut initial = scenario.initial()?;
    initial.set(Field::Demand, bakery, 240);
    initial.set(Field::Demand, dealer, 240);
    let mut simulation =
        Simulation::from_checkpoint(Checkpoint::new(&scenario, &initial)?, support::device(64)?)?;
    simulation.advance()?;
    let state = simulation.download()?;
    let bakery_labor = state.get(Field::LaborMinutes, bakery) * state.get(Field::Wage, bakery);
    let bakery_flour =
        state.get(Field::InputTicks, bakery) * state.get(Field::FirstInputCost, bakery);
    let bakery_days = u64::from(scenario.config().coverage) + scenario.ring() as u64;
    let bakery_capacity = u64::from(state.actors.at(bakery).capacity);
    assert_eq!(
        state.get(Field::OperatingReserve, bakery),
        bakery_capacity * bakery_days * (bakery_labor + bakery_flour)
    );
    let dealer_labor = state.get(Field::LaborMinutes, dealer) * state.get(Field::Wage, dealer);
    let dealer_stock =
        state.get(Field::OutputTicks, dealer) * state.get(Field::ReplacementCost, dealer);
    let dealer_days = state.get(Field::StockCoverage, dealer) + scenario.ring() as u64;
    let dealer_capacity = u64::from(state.actors.at(dealer).capacity);
    assert_eq!(
        state.get(Field::OperatingReserve, dealer),
        dealer_capacity * dealer_days * (dealer_labor + dealer_stock)
    );
    Ok(())
}

#[test]
fn distributor_staff_work_repeat_batches_before_expanding_on_gpu() -> Result<()> {
    let mut config = economy()?.config().clone();
    config.household_production = HouseholdProduction::industrial();
    config.expansion = enterprise::ExpansionPolicy {
        small_business_per_mille: PerMille::WHOLE,
        industrial_per_mille: PerMille::WHOLE,
    };
    let population = config.population.as_mut().unwrap();
    let shop = &mut population.firms[1];
    shop.position = population.households[0].position;
    shop.cash = 100_000;
    shop.inventories = Good::food([100, 100, 0]);
    let scenario = Scenario::new(config)?;
    let dealer = scenario.index_of(5).unwrap();
    let demand_field =
        scenario.fields() - RetailAccount::FIELDS + RetailAccount::Demand as usize * Good::COUNT;
    let forecast = |good: Good| (demand_field + good as usize - 1) * scenario.actors() + dealer;
    let device = support::device(64)?;
    for (grain, flour, minutes, units, expansion) in [(12, 13, 120, 48, 0), (97, 96, 480, 192, 1)] {
        let mut initial = scenario.initial()?;
        initial.set(Field::Demand, dealer, 0);
        initial.values[forecast(Good::Grain)] = grain;
        initial.values[forecast(Good::Flour)] = flour;
        let mut simulation =
            Simulation::from_checkpoint(Checkpoint::new(&scenario, &initial)?, device.clone())?;
        for phase in &Phase::ALL[..5] {
            simulation.phase(*phase, Trace::Discard)?;
        }
        let open = simulation.download()?;
        assert_eq!(open.get(Field::LaborMinutes, dealer), minutes);
        assert_eq!(open.get(Field::OutputTicks, dealer), units);
        assert_eq!(open.get(Field::RetailOpen, dealer), units);
        assert_eq!(open.get(Field::PendingCapacity, dealer), expansion);
        let worker = (0..3)
            .find(|&worker| open.get(Field::Employer, worker) == dealer as u64 + 1)
            .unwrap();
        assert_eq!(open.get(Field::Hours, worker), minutes);
        assert_eq!(
            open.get(Field::GrossIncome, worker),
            minutes * open.get(Field::Wage, dealer)
        );
        for phase in &Phase::ALL[5..] {
            simulation.phase(*phase, Trace::Discard)?;
        }
        simulation.checkpoint()?.restore()?;
    }
    Ok(())
}

#[test]
fn buying_tools_preserves_the_delivered_cost_of_resale_stock_on_gpu() -> Result<()> {
    let mut config = economy()?.config().clone();
    config.household_production = HouseholdProduction::industrial();
    let firms = &mut config.population.as_mut().unwrap().firms;
    firms[2].good = Good::Tools;
    firms[2].technique = Technique::new(60, 1, 1)?;
    firms[2].price = 400;
    firms[2].position = firms[1].position;
    firms[2].inventories[Good::Tools as usize - 1] = 100;
    let scenario = Scenario::new(config)?;
    let dealer = scenario.index_of(5).unwrap();
    let device = support::device(64)?;
    for trace in [Trace::Discard, Trace::Record] {
        let mut simulation = Simulation::new(scenario.clone(), device.clone())?;
        for phase in Phase::ALL {
            simulation.phase(phase, trace)?;
        }
        let settled = simulation.download()?;
        let incoming = |good: Good| {
            settled.values[(TRANSIT_FIELDS + good as usize - 1) * settled.actors.len() + dealer]
        };
        assert!(incoming(Good::Bread) > 0);
        assert_eq!(incoming(Good::Tools), 2);
        assert_eq!(settled.get(Field::ReplacementCost, dealer), 13);
        simulation.checkpoint()?.restore()?;
    }
    Ok(())
}

#[test]
fn grocery_restock_and_same_day_checkout_conserve_food_and_cash_on_gpu() -> Result<()> {
    let scenario = economy()?;
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    simulation.advance()?;
    let first = simulation.download()?;
    assert_eq!(first.get(Field::Bread, 4), 0);
    assert!(first.get(Field::Transit, 4) > 0);
    assert_eq!(first.get(Field::Sales, 4), 0);
    simulation.advance()?;
    let second = simulation.download()?;
    assert!(second.get(Field::Sales, 4) > 0);
    let customers = (0..3).filter(|&buyer| second.get(Field::Purchased, buyer) > 0);
    assert!(customers.clone().count() > 0);
    for buyer in customers {
        assert_eq!(
            second.get(Field::FoodPrice, buyer),
            first.get(Field::Price, 4)
        );
        assert_eq!(second.get(Field::Transit, buyer), 0);
        assert_eq!(second.get(Field::RoadFreight, buyer), 0);
        assert!(second.get(Field::Consumed, buyer) > first.get(Field::Consumed, buyer));
        assert_eq!(second.get(Field::CartagePayable, buyer), 0);
    }
    assert_eq!(second.get(Field::Produced, 4), 0);
    assert_eq!(simulation.snapshot.produced[Good::Bread as usize - 1], 0);
    assert!(second.get(Field::RetailOpen, 4) > 0);
    assert_eq!(second.get(Field::ReplacementCost, 4), 13);
    assert!(second.get(Field::Price, 4) > 10);
    simulation.advance()?;
    assert!(simulation.snapshot.consumed > 0);
    let final_state = simulation.download()?;
    assert_eq!(
        simulation.snapshot,
        ObservationSnapshot::from_state(&scenario, &final_state)?
    );
    Ok(())
}

#[test]
fn pooled_bread_orders_sell_through_in_seeded_family_order_on_gpu() -> Result<()> {
    let mut config = economy()?.config().clone();
    config.households = 70;
    config.firms = 6;
    config.household_production = HouseholdProduction::industrial();
    config.distributors.clear();
    let population = config.population.as_mut().unwrap();
    let household = population.households[0].clone();
    let bakery = population.firms[0].clone();
    population.households = (1..=u64::from(config.households))
        .map(|identity| HouseholdSeed {
            identity,
            cash: 40,
            ..household.clone()
        })
        .collect();
    population.firms = (0..config.firms)
        .map(|shop| FirmSeed {
            identity: u64::from(config.households + shop + 1),
            position: household.position,
            cash: 0,
            price: 15 + shop,
            inventories: Good::food([0, 0, 3]),
            ..bakery.clone()
        })
        .collect();
    let checkout = |seed, workgroup| -> Result<Vec<u64>> {
        let mut config = config.clone();
        config.seed = seed;
        let scenario = Scenario::new(config)?;
        let initial = Checkpoint::new(&scenario, &scenario.initial()?)?;
        let mut simulation = Simulation::from_checkpoint(initial, support::device(workgroup)?)?;
        for phase in Phase::ALL
            .into_iter()
            .take_while(|&p| p != Phase::ProvisionPurchase)
        {
            simulation.phase(phase, Trace::Discard)?;
        }
        let before = simulation.download()?;
        simulation.phase(Phase::ProvisionPurchase, Trace::Discard)?;
        let after = simulation.download()?;
        let mut winners = Vec::new();
        let mut paid = 0;
        let mut receipts = 0;
        for actor in 0..after.actors.len() {
            let bread = after.get(Field::Bread, actor);
            let cash = after.get(Field::Cash, actor);
            let balance = before.get(Field::Cash, actor);
            if after.actors.kind(actor).is_household() {
                assert!(matches!(bread, 0 | 2));
                paid += balance - cash;
                if bread == 2 {
                    winners.push(after.actors.at(actor).identity);
                }
            } else {
                assert_eq!(bread, 0);
                assert_eq!(cash - balance, 3 * before.get(Field::Price, actor));
                receipts += cash - balance;
            }
        }
        assert_eq!(winners.len(), 9);
        assert_eq!(paid, receipts);
        Ok(winners)
    };
    let winners = checkout(42, 64)?;
    assert_eq!(winners, checkout(42, 32)?);
    assert_ne!(winners, checkout(73, 64)?);
    Ok(())
}

#[test]
fn grocery_counts_unfilled_bread_once_after_households_finish_shopping_on_gpu() -> Result<()> {
    let mut config = economy()?.config().clone();
    config.food = Some(food::FoodPolicy::industrial());
    config.household_production = HouseholdProduction::industrial();
    let population = config.population.as_mut().unwrap();
    population.households[2].inventories = Good::food([0, 0, 1000]);
    for firm in &mut population.firms {
        firm.cash = 0;
        firm.inventories = [0; Good::COUNT];
    }
    let scenario = Scenario::new(config)?;
    let shop = scenario.index_of(5).unwrap();
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    for phase in Phase::ALL
        .into_iter()
        .take_while(|&phase| phase != Phase::ProvisionPurchase)
    {
        simulation.phase(phase, Trace::Discard)?;
    }
    let before = simulation.download()?;
    let target = (0..2)
        .map(|buyer| before.get(Field::FoodNeed, buyer))
        .sum::<u64>()
        * 2
        * u64::from(scenario.config().coverage);
    simulation.phase(Phase::ProvisionPurchase, Trace::Discard)?;
    let after = simulation.download()?;
    let orders = scenario.fields() - RetailAccount::FIELDS
        + RetailAccount::Orders as usize * Good::COUNT
        + Good::Bread as usize
        - 1;
    assert!(target > 0);
    assert_eq!(after.get(Field::Sales, shop), 0);
    assert_eq!(after.get(Field::PrimaryRetailUnfilled, shop), target);
    assert_eq!(after.values[orders * after.actors.len() + shop], target);
    Ok(())
}

#[test]
fn wholesale_markdowns_survive_reopening_above_delivered_cost_on_gpu() -> Result<()> {
    let mut config = economy()?.config().clone();
    config.version = ScenarioVersion::try_from(8)?;
    config.wage = 1;
    config.behavior.wage_increment = 0;
    config.behavior.price_response = PerMille::WHOLE;
    config
        .stores
        .push(super::fixtures::merchant_site(4, Good::Bread));
    let scenario = Scenario::new(config)?;
    let dealer = scenario.index_of(5).unwrap();
    let secondary = |account: RetailAccount| {
        (scenario.fields() - RetailAccount::FIELDS
            + account as usize * Good::COUNT
            + Good::Steel as usize
            - 1)
            * scenario.actors()
            + dealer
    };
    let mut state = scenario.initial()?;
    state.set(Field::ReplacementCost, dealer, 100);
    state.set(Field::Price, dealer, 110);
    state.values[secondary(RetailAccount::Cost)] = 100;
    state.values[secondary(RetailAccount::Quote)] = 90;
    let mut simulation =
        Simulation::from_checkpoint(Checkpoint::new(&scenario, &state)?, support::device(64)?)?;
    for phase in Phase::ALL
        .into_iter()
        .take_while(|&phase| phase != Phase::ProvisionPurchase)
    {
        simulation.phase(phase, Trace::Discard)?;
    }
    let opened = simulation.download()?;
    assert_eq!(opened.get(Field::Price, dealer), 110);
    let handling = 60u64.div_ceil(24);
    let delivery = u64::from(railway::CART_BILLABLE_MINUTES_PER_UNIT_DAY);
    assert_eq!(
        opened.values[secondary(RetailAccount::Quote)],
        100 + handling + delivery
    );
    Ok(())
}

#[test]
fn a_dealer_carries_a_secondary_quote_forward_while_its_primary_good_sells_on_gpu() -> Result<()> {
    let mut config = economy()?.config().clone();
    config.behavior.price_response = PerMille::WHOLE;
    config.behavior.wage_increment = 0;
    let dealer_seed = &mut config.population.as_mut().unwrap().firms[1];
    dealer_seed.inventories[Good::Steel as usize - 1] = 5;
    dealer_seed.inventories[Good::Bread as usize - 1] = 50;
    let scenario = Scenario::new(config)?;
    let dealer = scenario.index_of(5).unwrap();
    let row = scenario.fields() - RetailAccount::FIELDS + Good::Steel as usize - 1;
    let mut initial = scenario.initial()?;
    let quote = row * initial.actors.len() + dealer;
    initial.values[quote] = 100;
    let mut simulation =
        Simulation::from_checkpoint(Checkpoint::new(&scenario, &initial)?, support::device(64)?)?;
    simulation.advance()?;
    let first = simulation.download()?;
    assert!(first.get(Field::Sales, dealer) > 0);
    assert_eq!(first.get(Field::Steel, dealer), 5);
    assert_eq!(first.values[quote], 95);
    simulation.advance()?;
    assert_eq!(simulation.download()?.values[quote], 90);
    Ok(())
}

#[test]
fn orders_restore_a_discounted_secondary_shelf_to_its_delivered_cost_on_gpu() -> Result<()> {
    let mut config = economy()?.config().clone();
    config.economy = Economy::Industrial;
    config.household_production = HouseholdProduction::industrial();
    config.behavior.price_response = PerMille::literal(250);
    config.behavior.wage_increment = 0;
    let firms = &mut config.population.as_mut().unwrap().firms;
    firms[0].good = Good::Locomotives;
    firms[0].position = firms[1].position;
    firms[0].technique = Technique::new(60, 1, 1)?;
    firms[0].inventories = [0; Good::COUNT];
    firms[1].inventories[Good::Steel as usize - 1] = 1000;
    firms[1].inventories[Good::Bread as usize - 1] = 4;
    let scenario = Scenario::new(config)?;
    let dealer = scenario.index_of(5).unwrap();
    let mut initial = scenario.initial()?;
    let account = |good: Good, account: RetailAccount| {
        (scenario.fields() - RetailAccount::FIELDS
            + (account as usize) * Good::COUNT
            + good as usize
            - 1)
            * scenario.actors()
            + dealer
    };
    let quote = account(Good::Steel, RetailAccount::Quote);
    initial.values[quote] = 4;
    initial.values[account(Good::Steel, RetailAccount::Cost)] = 60;
    initial.set(Field::PrimaryRetailUnfilled, dealer, 1234);
    let mut simulation =
        Simulation::from_checkpoint(Checkpoint::new(&scenario, &initial)?, support::device(64)?)?;
    simulation.advance()?;
    let after = simulation.download()?;
    assert!(after.values[account(Good::Steel, RetailAccount::Orders)] > 0);
    assert!(after.get(Field::Steel, dealer) < 1000);
    assert!(after.values[quote] >= 60);
    let bread_sales = initial.get(Field::Bread, dealer) - after.get(Field::Bread, dealer);
    assert_eq!(
        after.get(Field::PrimaryRetailUnfilled, dealer),
        after.values[account(Good::Bread, RetailAccount::Orders)] - bread_sales
    );
    Ok(())
}

#[test]
fn stores_source_at_the_capacity_threshold_and_households_shop_in_person_on_gpu() -> Result<()> {
    let device = support::device(64)?;
    for capacity in [49, 50] {
        let mut config = economy()?.config().clone();
        config.version = ScenarioVersion::try_from(8)?;
        config.stores = std::mem::take(&mut config.distributors);
        let store = config.stores[0].clone();
        config.distributors.push(Distributor { firm: 6, ..store });
        let population = config.population.as_mut().unwrap();
        let town = Position { x: 500, y: 0 };
        for home in &mut population.households {
            home.position = town;
        }
        let factory = &mut population.firms[0];
        factory.position = Position { x: 499, y: 0 };
        factory.inventories = Good::food([0, 0, 20_000]);
        factory.price = 10;
        let shop = &mut population.firms[1];
        shop.position = town;
        shop.capacity = capacity;
        shop.inventories = Good::food([0, 0, 12]);
        shop.inventories[Good::Coal as usize - 1] = 24;
        shop.cash = 1_000_000;
        shop.price = 80;
        let warehouse = &mut population.firms[2];
        warehouse.good = Good::Bread;
        warehouse.technique = Technique::new(60, 10, 10)?;
        warehouse.position = Position { x: 501, y: 0 };
        warehouse.inventories = Good::food([0, 0, 500]);
        warehouse.cash = 50_000;
        warehouse.price = 60;
        let scenario = Scenario::new(config)?;
        let shop = scenario.index_of(5).unwrap();
        let warehouse = scenario.index_of(6).unwrap();
        let mut sim = Simulation::new(scenario.clone(), device.clone())?;
        sim.advance()?;
        let after = sim.download()?;
        let incoming =
            after.values[(TRANSIT_FIELDS + Good::Bread as usize - 1) * after.actors.len() + shop];
        assert!(incoming > 0, "capacity {capacity}");
        let wholesale = capacity < 50;
        let factory_freight = u64::from(scenario.config().wage)
            * u64::from(railway::CART_BILLABLE_MINUTES_PER_UNIT_DAY);
        assert_eq!(
            after.get(Field::ReplacementCost, shop),
            if wholesale { 60 } else { 10 + factory_freight }
        );
        assert_eq!(after.get(Field::OutboundFreight, warehouse) > 0, wholesale);
        assert!(after.get(Field::Sales, shop) > 0);
        assert!(after.get(Field::Coal, shop) < 24);
        for buyer in 0..3 {
            assert_eq!(after.get(Field::FoodPrice, buyer), 80);
            assert_eq!(after.get(Field::Transit, buyer), 0);
            assert_eq!(after.get(Field::CartagePayable, buyer), 0);
        }
        sim.checkpoint()?.restore()?;
    }
    Ok(())
}

#[test]
fn wholesale_trade_relays_goods_and_narrows_regional_prices_on_gpu() -> Result<()> {
    let mut config = economy()?.config().clone();
    config.household_production = HouseholdProduction::industrial();
    config.version = ScenarioVersion::try_from(8)?;
    config.economy = Economy::Industrial;
    config.search_radius = 500;
    config.shipment_speed = 500;
    config.behavior.price_response = PerMille::literal(400);
    config.behavior.wage_increment = 0;
    config.entrepreneurship.interested_per_mille = PerMille::ZERO;
    let terms = config.distributors[0].clone();
    config.distributors = (4..=6)
        .map(|firm| Distributor {
            firm,
            good: Good::Grain,
            handling_minutes: 12,
            units_per_shift: 50,
            reserve_days: 2,
            ..terms.clone()
        })
        .collect();
    let population = config.population.as_mut().unwrap();
    let prices = [10, 60, 120];
    for (i, (home, warehouse)) in population
        .households
        .iter_mut()
        .zip(&mut population.firms)
        .enumerate()
    {
        let position = Position {
            x: i as u32 * 499,
            y: 0,
        };
        home.position = position;
        home.inventories = Good::food([0, 0, 100]);
        warehouse.position = position;
        warehouse.good = Good::Grain;
        warehouse.technique = Technique::new(60, 0, 10)?;
        warehouse.inventories = Good::food([if i == 0 { 2000 } else { 0 }, 0, 0]);
        warehouse.price = prices[i];
        warehouse.capacity = 1;
        warehouse.cash = 100_000;
    }
    let scenario = Scenario::new(config)?;
    let mut initial = scenario.initial()?;
    for (i, price) in prices.into_iter().enumerate() {
        initial.set(Field::ReplacementCost, 3 + i, u64::from(price - 1));
    }
    let device = support::device(64)?;
    for trace in [Trace::Discard, Trace::Record] {
        let mut sim =
            Simulation::from_checkpoint(Checkpoint::new(&scenario, &initial)?, device.clone())?;
        for day in 1..=8 {
            for phase in Phase::ALL {
                sim.phase(phase, trace)?;
            }
            if day == 1 {
                let state = sim.download()?;
                let incoming = |firm| state.values[TRANSIT_FIELDS * state.actors.len() + firm];
                assert!(incoming(4) > 0);
                assert_eq!(incoming(5), 0);
                assert!(state.get(Field::Price, 4) < u64::from(prices[1]));
                assert_eq!(state.get(Field::ReplacementCost, 4), 13);
            }
        }
        let state = sim.download()?;
        assert!(state.get(Field::Grain, 5) > 0);
        assert!(
            state
                .get(Field::Price, 5)
                .abs_diff(state.get(Field::Price, 3))
                < u64::from(prices[2] - prices[0]) / 4
        );
        sim.checkpoint()?.restore()?;
    }
    Ok(())
}

#[test]
fn secondary_wholesale_goods_trade_only_across_a_profitable_spread_on_gpu() -> Result<()> {
    let mut config = economy()?.config().clone();
    config.version = ScenarioVersion::try_from(8)?;
    config.economy = Economy::Industrial;
    let terms = config.distributors[0].clone();
    config.distributors.push(Distributor { firm: 4, ..terms });
    let population = config.population.as_mut().unwrap();
    population.households[0].position = population.firms[0].position;
    population.households[1].position = population.firms[1].position;
    population.firms[0].inventories[Good::Steel as usize - 1] = 200;
    let scenario = Scenario::new(config)?;
    let source = scenario.index_of(4).unwrap();
    let buyer = scenario.index_of(5).unwrap();
    let steel = Good::Steel as usize - 1;
    let account = |account: RetailAccount, firm| {
        (scenario.fields() - RetailAccount::FIELDS + account as usize * Good::COUNT + steel)
            * scenario.actors()
            + firm
    };
    let device = support::device(64)?;
    for price in [16, 17] {
        let mut initial = scenario.initial()?;
        initial.values[account(RetailAccount::Quote, source)] = 10;
        initial.values[account(RetailAccount::Quote, buyer)] = price;
        initial.values[account(RetailAccount::Demand, source)] = 24;
        initial.values[account(RetailAccount::Demand, buyer)] = 24;
        let mut sim =
            Simulation::from_checkpoint(Checkpoint::new(&scenario, &initial)?, device.clone())?;
        sim.advance()?;
        let state = sim.download()?;
        let incoming = |firm| state.values[(TRANSIT_FIELDS + steel) * state.actors.len() + firm];
        assert_eq!(incoming(source), 0);
        assert_eq!(incoming(buyer) > 0, price == 17);
        assert_eq!(200 - state.get(Field::Steel, source), incoming(buyer));
        if price == 17 {
            assert_eq!(state.values[account(RetailAccount::Cost, buyer)], 13);
        }
        sim.checkpoint()?.restore()?;
    }
    Ok(())
}
