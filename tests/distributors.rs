use super::fixtures::{Households, ScenarioFixture, resume_state};
use anyhow::Result;
use bad_econ_compute::testing as support;
use bad_econ_domain::PerMille;
use bad_econ_domain::ScenarioVersion;
use bad_econ_domain::network::{Depth, Observation, StateColumns};
use bad_econ_domain::{
    enterprise::{Distributor, HouseholdProduction},
    *,
};
use bad_econ_simulation::reporting::network::{NetworkReport, geometry};
use bad_econ_simulation::{Simulation, Trace};

fn economy() -> Result<Scenario> {
    let mut config = ScenarioFixture::baseline(3, 17, Experiment::Baseline)?
        .without_home_production()
        .stable_population()
        .retained_profits()
        .fixed_forecasts()
        .fixed_prices()
        .config();
    config.version = ScenarioVersion::try_from(7)?;
    config.search_radius = 600;
    config.shipment_speed = 600;
    config.coverage = 2;
    config.population = Some(Population {
        households: Households {
            position: Position { x: 999, y: 0 },
            cash: 10_000,
            inventories: {
                let mut stock = PerGood::default();
                stock[Good::Fodder] = 1000;
                stock
            },
        }
        .seeds(1..=3),
        firms: vec![
            FirmSeed {
                identity: Identity(4),
                position: Position { x: 0, y: 0 },
                owner: Identity(1),
                good: Good::Bread,
                cash: 10_000,
                inventories: Good::food([0, 200, 200]),
                capacity: 2,
                technique: Technique::new(60, 10, 10)?,
                wage: 1,
                price: 10,
            },
            FirmSeed {
                identity: Identity(5),
                position: Position { x: 500, y: 0 },
                owner: Identity(2),
                good: Good::Bread,
                cash: 10_000,
                inventories: PerGood::default(),
                capacity: 1,
                technique: Technique::new(60, 10, 10)?,
                wage: 1,
                price: 15,
            },
            FirmSeed {
                identity: Identity(6),
                position: Position { x: 0, y: 0 },
                owner: Identity(3),
                good: Good::Grain,
                cash: 0,
                inventories: PerGood::default(),
                capacity: 1,
                technique: Technique::new(60, 0, 10)?,
                wage: 1,
                price: 5,
            },
        ],
    });
    config.distributors = vec![Distributor {
        firm: Identity(5),
        good: Good::Bread,
        handling_minutes: 60,
        units_per_shift: 24,
        reserve_days: 3,
        margin_per_mille: PerMille::literal(250),
    }];
    Scenario::new(config)
}

fn delivered(config: &ScenarioConfig, good: Good, price: u64) -> u64 {
    price + railway::Carting::of(config.shifts).fare(config.wage, good, 1)
}

#[test]
fn producers_and_distributors_reserve_for_at_most_installed_capacity_on_gpu() -> Result<()> {
    let mut config = ScenarioFixture::of(&economy()?).fixed_wages().config();
    config.household_production = HouseholdProduction::industrial();
    let scenario = Scenario::new(config)?;
    let Row(bakery) = scenario.row_of(Identity(4)).unwrap();
    let Row(dealer) = scenario.row_of(Identity(5)).unwrap();
    let mut initial = scenario.initial()?;
    initial.set(Field::Demand, bakery, 240);
    initial.set(Field::Demand, dealer, 240);
    let mut simulation = resume_state(&scenario, &initial)?;
    simulation.advance()?;
    let state = simulation.download()?;
    let bakery_labor = state.get(Field::LaborMinutes, bakery) * state.get(Field::Wage, bakery);
    let bakery_flour =
        state.get(Field::FirstInputTicks, bakery) * state.get(Field::FirstInputCost, bakery);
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
    let Row(dealer) = scenario.row_of(Identity(5)).unwrap();
    let demand_field =
        scenario.fields() - RetailAccount::FIELDS + RetailAccount::Demand as usize * Good::COUNT;
    let forecast = |good: Good| (demand_field + good as usize - 1) * scenario.actors() + dealer;
    for (grain, flour, minutes, units, expansion) in [(12, 13, 120, 48, 0), (97, 96, 480, 192, 1)] {
        let mut initial = scenario.initial()?;
        initial.set(Field::Demand, dealer, 0);
        initial.values.set(forecast(Good::Grain), grain);
        initial.values.set(forecast(Good::Flour), flour);
        let mut simulation = resume_state(&scenario, &initial)?;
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
    firms[2].inventories[Good::Tools] = 100;
    let scenario = Scenario::new(config)?;
    let Row(dealer) = scenario.row_of(Identity(5)).unwrap();
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    simulation.advance()?;
    let settled = simulation.download()?;
    let incoming = |good: Good| {
        settled
            .values
            .at((TRANSIT_FIELDS + good as usize - 1) * settled.actors.len() + dealer)
    };
    assert!(incoming(Good::Bread) > 0);
    assert_eq!(incoming(Good::Tools), 2);
    assert_eq!(
        settled.get(Field::ReplacementCost, dealer),
        delivered(scenario.config(), Good::Bread, 10)
    );
    simulation.checkpoint()?.restore()?;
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
    assert_eq!(simulation.snapshot.produced[Good::Bread], 0);
    assert!(second.get(Field::RetailOpen, 4) > 0);
    assert_eq!(
        second.get(Field::ReplacementCost, 4),
        delivered(scenario.config(), Good::Bread, 10)
    );
    assert!(second.get(Field::Price, 4) > 10);
    simulation.advance()?;
    assert!(simulation.snapshot.consumed > 0);
    let final_state = simulation.download()?;
    assert_eq!(
        simulation.snapshot,
        ObservationSnapshot::from_state(&scenario, &final_state)?
    );
    let layout = scenario.layout();
    let sold = |state: &State, account: RetailAccount, good: Good, firm: usize| {
        state.get(layout.column(LayoutColumn::Retail { account, good }), firm)
    };
    let total = |state: &State, account: RetailAccount, firm: usize| {
        Good::ALL
            .into_iter()
            .map(|good| sold(state, account, good, firm))
            .sum::<u64>()
    };
    [&first, &second, &final_state]
        .into_iter()
        .for_each(|state| {
            (scenario.population_rows()..state.actors.len()).for_each(|firm| {
                let units = total(state, RetailAccount::Sold, firm);
                assert_eq!(units, state.get(Field::Sales, firm));
                assert!(total(state, RetailAccount::SoldFinal, firm) <= units);
            });
        });
    assert!(final_state.get(Field::Sales, 4) > 0);
    assert_eq!(
        sold(&final_state, RetailAccount::SoldFinal, Good::Bread, 4),
        final_state.get(Field::Sales, 4)
    );
    Ok(())
}

#[test]
fn scarce_bread_is_shared_among_families_in_seeded_order_on_gpu() -> Result<()> {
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
            identity: Identity(identity),
            cash: 40,
            ..household.clone()
        })
        .collect();
    population.firms = (0..config.firms)
        .map(|shop| FirmSeed {
            identity: Identity(u64::from(config.households + shop + 1)),
            position: household.position,
            cash: 0,
            price: 15 + shop,
            inventories: Good::food([0, 0, 3]),
            ..bakery.clone()
        })
        .collect();
    let checkout = |seed, workgroup| -> Result<Vec<Identity>> {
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
                assert!(bread <= 1);
                paid += balance - cash;
                winners.extend((bread == 1).then_some(after.actors.at(actor).identity));
            } else {
                assert_eq!(bread, 0);
                assert_eq!(cash - balance, 3 * before.get(Field::Price, actor));
                receipts += cash - balance;
            }
        }
        assert_eq!(winners.len(), 18);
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
        firm.inventories = PerGood::default();
    }
    let scenario = Scenario::new(config)?;
    let Row(shop) = scenario.row_of(Identity(5)).unwrap();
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
    assert_eq!(after.values.at(orders * after.actors.len() + shop), target);
    Ok(())
}

#[test]
fn posted_wholesale_quotes_survive_reopening_and_empty_ones_open_at_the_going_price_on_gpu()
-> Result<()> {
    let mut config = ScenarioFixture::of(&economy()?).fixed_wages().config();
    config.version = ScenarioVersion::try_from(8)?;
    config.wage = 1;
    config.behavior.price_response = PerMille::WHOLE;
    config
        .stores
        .push(super::fixtures::merchant_site(Identity(4), Good::Bread));
    let scenario = Scenario::new(config)?;
    let Row(dealer) = scenario.row_of(Identity(5)).unwrap();
    let secondary = |account: RetailAccount| {
        (scenario.fields() - RetailAccount::FIELDS
            + account as usize * Good::COUNT
            + Good::Steel as usize
            - 1)
            * scenario.actors()
            + dealer
    };
    let going = 100 + 60u64.div_ceil(24);
    for (posted, opened) in [(90, 90), (0, going)] {
        let mut state = scenario.initial()?;
        state.set(Field::ReplacementCost, dealer, 100);
        state.set(Field::Price, dealer, 110);
        state.values.set(secondary(RetailAccount::Cost), 100);
        state.values.set(secondary(RetailAccount::Quote), posted);
        let mut simulation = resume_state(&scenario, &state)?;
        for phase in Phase::ALL
            .into_iter()
            .take_while(|&phase| phase != Phase::ProvisionPurchase)
        {
            simulation.phase(phase, Trace::Discard)?;
        }
        let state = simulation.download()?;
        assert_eq!(state.get(Field::Price, dealer), 110);
        assert_eq!(state.values.at(secondary(RetailAccount::Quote)), opened);
    }
    Ok(())
}

#[test]
fn a_dealer_carries_a_secondary_quote_forward_while_its_primary_good_sells_on_gpu() -> Result<()> {
    let mut config = ScenarioFixture::of(&economy()?).fixed_wages().config();
    config.behavior.price_response = PerMille::WHOLE;
    let dealer_seed = &mut config.population.as_mut().unwrap().firms[1];
    dealer_seed.inventories[Good::Steel] = 5;
    dealer_seed.inventories[Good::Bread] = 50;
    let scenario = Scenario::new(config)?;
    let Row(dealer) = scenario.row_of(Identity(5)).unwrap();
    let row = scenario.fields() - RetailAccount::FIELDS + Good::Steel as usize - 1;
    let mut initial = scenario.initial()?;
    let quote = row * initial.actors.len() + dealer;
    initial.values.set(quote, 100);
    let mut simulation = resume_state(&scenario, &initial)?;
    simulation.advance()?;
    let first = simulation.download()?;
    assert!(first.get(Field::Sales, dealer) > 0);
    assert_eq!(first.get(Field::Steel, dealer), 5);
    assert_eq!(first.values.at(quote), 95);
    simulation.advance()?;
    assert_eq!(simulation.download()?.values.at(quote), 90);
    Ok(())
}

#[test]
fn secondary_shelf_prices_follow_sales_not_what_the_dealer_paid_on_gpu() -> Result<()> {
    for (steel, raised) in [(1000, false), (1, true)] {
        let mut config = ScenarioFixture::of(&economy()?).fixed_wages().config();
        config.economy = Economy::Industrial;
        config.household_production = HouseholdProduction::industrial();
        config.behavior.price_response = PerMille::literal(250);
        let firms = &mut config.population.as_mut().unwrap().firms;
        firms[0].good = Good::Locomotives;
        firms[0].position = firms[1].position;
        firms[0].technique = Technique::new(60, 1, 1)?;
        firms[0].inventories = PerGood::default();
        firms[1].inventories[Good::Steel] = steel;
        firms[1].inventories[Good::Bread] = 4;
        let scenario = Scenario::new(config)?;
        let Row(dealer) = scenario.row_of(Identity(5)).unwrap();
        let account = |good: Good, account: RetailAccount| {
            (scenario.fields() - RetailAccount::FIELDS
                + (account as usize) * Good::COUNT
                + good as usize
                - 1)
                * scenario.actors()
                + dealer
        };
        let quote = account(Good::Steel, RetailAccount::Quote);
        let mut initial = scenario.initial()?;
        initial.values.set(quote, 4);
        initial
            .values
            .set(account(Good::Steel, RetailAccount::Cost), 60);
        initial.set(Field::PrimaryRetailUnfilled, dealer, 1234);
        let mut simulation = resume_state(&scenario, &initial)?;
        simulation.advance()?;
        let after = simulation.download()?;
        assert!(after.values.at(account(Good::Steel, RetailAccount::Orders)) > 0);
        assert!(after.get(Field::Steel, dealer) < steel);
        assert_eq!(after.values.at(quote) > 4, raised, "steel {steel}");
        assert!(after.values.at(quote) < 60);
        let bread_sales = initial.get(Field::Bread, dealer) - after.get(Field::Bread, dealer);
        assert_eq!(
            after.get(Field::PrimaryRetailUnfilled, dealer),
            after.values.at(account(Good::Bread, RetailAccount::Orders)) - bread_sales
        );
    }
    Ok(())
}

#[test]
fn an_empty_shelf_grows_dearer_only_while_buyers_are_turned_away_on_gpu() -> Result<()> {
    for (buyer, raised) in [(Good::Locomotives, true), (Good::Bread, false)] {
        let mut config = ScenarioFixture::of(&economy()?).fixed_wages().config();
        config.economy = Economy::Industrial;
        config.household_production = HouseholdProduction::industrial();
        config.behavior.price_response = PerMille::literal(250);
        let firms = &mut config.population.as_mut().unwrap().firms;
        firms[0].good = buyer;
        firms[0].position = firms[1].position;
        firms[0].technique = Technique::new(60, 1, 1)?;
        firms[0].inventories = PerGood::default();
        firms[1].inventories[Good::Bread] = 4;
        let scenario = Scenario::new(config)?;
        let layout = scenario.layout();
        let steel = |account: RetailAccount| {
            layout.column(LayoutColumn::Retail {
                account,
                good: Good::Steel,
            })
        };
        let Row(dealer) = scenario.row_of(Identity(5)).unwrap();
        let mut initial = scenario.initial()?;
        initial.set(steel(RetailAccount::Quote), dealer, 100);
        initial.set(steel(RetailAccount::Cost), dealer, 60);
        let mut simulation = resume_state(&scenario, &initial)?;
        simulation.advance()?;
        let after = simulation.download()?;
        assert_eq!(after.get(Field::Steel, dealer), 0);
        assert_eq!(after.get(steel(RetailAccount::Sold), dealer), 0);
        assert_eq!(after.get(steel(RetailAccount::Orders), dealer) > 0, raised);
        let quote = after.get(steel(RetailAccount::Quote), dealer);
        assert_eq!(quote > 100, raised, "quote {quote} for a {buyer:?} buyer");
        assert_eq!(quote < 100, !raised, "quote {quote} for a {buyer:?} buyer");
    }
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
        config.distributors.push(Distributor {
            firm: Identity(6),
            ..store
        });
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
        shop.inventories[Good::Coal] = 24;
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
        let Row(shop) = scenario.row_of(Identity(5)).unwrap();
        let Row(warehouse) = scenario.row_of(Identity(6)).unwrap();
        let mut sim = Simulation::new(scenario.clone(), device.clone())?;
        sim.advance()?;
        let after = sim.download()?;
        let incoming = after
            .values
            .at((TRANSIT_FIELDS + Good::Bread as usize - 1) * after.actors.len() + shop);
        assert!(incoming > 0, "capacity {capacity}");
        let wholesale = capacity < 50;
        let factory_freight = railway::Carting::of(scenario.config().shifts).fare(
            scenario.config().wage,
            Good::Bread,
            1,
        );
        assert_eq!(
            after.get(Field::ReplacementCost, shop),
            factory_freight + if wholesale { 60 } else { 10 }
        );
        assert_eq!(after.get(Field::Sales, warehouse) > 0, wholesale);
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
    let mut config = ScenarioFixture::of(&economy()?)
        .fixed_wages()
        .without_entrepreneurs()
        .config();
    config.household_production = HouseholdProduction::industrial();
    config.version = ScenarioVersion::try_from(8)?;
    config.economy = Economy::Industrial;
    config.search_radius = 500;
    config.shipment_speed = 500;
    config.behavior.price_response = PerMille::literal(400);
    let terms = config.distributors[0].clone();
    config.distributors = (4..=6)
        .map(Identity)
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
        home.inventories[Good::Fodder] = 1000;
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
    let mut sim = resume_state(&scenario, &initial)?;
    sim.advance()?;
    let state = sim.download()?;
    let incoming = |firm| state.values.at(TRANSIT_FIELDS * state.actors.len() + firm);
    assert!(incoming(4) > 0);
    assert_eq!(incoming(5), 0);
    assert!(state.get(Field::Price, 4) < u64::from(prices[1]));
    assert_eq!(
        state.get(Field::ReplacementCost, 4),
        delivered(scenario.config(), Good::Grain, 10)
    );
    (2..=5).try_for_each(|_| sim.advance())?;
    let state = sim.download()?;
    assert!(state.get(Field::Grain, 5) > 0);
    assert!(state.get(Field::Price, 5) < u64::from(prices[2]));
    sim.checkpoint()?.restore()?;
    Ok(())
}

#[test]
fn secondary_wholesale_goods_trade_only_across_a_profitable_spread_on_gpu() -> Result<()> {
    let mut config = economy()?.config().clone();
    config.version = ScenarioVersion::try_from(8)?;
    config.economy = Economy::Industrial;
    let terms = config.distributors[0].clone();
    config.distributors.push(Distributor {
        firm: Identity(4),
        ..terms
    });
    let population = config.population.as_mut().unwrap();
    population.households[0].position = population.firms[0].position;
    population.households[1].position = population.firms[1].position;
    population.firms[0].inventories[Good::Steel] = 200;
    let scenario = Scenario::new(config)?;
    let Row(source) = scenario.row_of(Identity(4)).unwrap();
    let Row(buyer) = scenario.row_of(Identity(5)).unwrap();
    let steel = Good::Steel as usize - 1;
    let account = |account: RetailAccount, firm| {
        (scenario.fields() - RetailAccount::FIELDS + account as usize * Good::COUNT + steel)
            * scenario.actors()
            + firm
    };
    let cost = delivered(scenario.config(), Good::Steel, 10);
    let profitable = cost + 60u64.div_ceil(24) + 1;
    for price in [profitable - 1, profitable] {
        let mut initial = scenario.initial()?;
        initial
            .values
            .set(account(RetailAccount::Quote, source), 10);
        initial
            .values
            .set(account(RetailAccount::Quote, buyer), price);
        initial
            .values
            .set(account(RetailAccount::Demand, source), 24);
        initial
            .values
            .set(account(RetailAccount::Demand, buyer), 24);
        initial.values.set(
            account(RetailAccount::Position, source),
            position::PositionState::Trading.opening_word(),
        );
        initial.values.set(
            account(RetailAccount::Position, buyer),
            position::PositionState::Trading.opening_word(),
        );
        let mut sim = resume_state(&scenario, &initial)?;
        sim.advance()?;
        let state = sim.download()?;
        let incoming = |firm| {
            state
                .values
                .at((TRANSIT_FIELDS + steel) * state.actors.len() + firm)
        };
        assert_eq!(incoming(source), 0);
        assert_eq!(incoming(buyer) > 0, price == profitable);
        assert_eq!(200 - state.get(Field::Steel, source), incoming(buyer));
        if price == profitable {
            assert_eq!(state.values.at(account(RetailAccount::Cost, buyer)), cost);
        }
        sim.checkpoint()?.restore()?;
    }
    Ok(())
}

#[test]
fn shops_sell_to_final_users_and_network_probes_match_the_downloaded_state_on_gpu() -> Result<()> {
    let scenario = Scenario::industrial(2_000, 7, Experiment::Baseline)?;
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    let mut report = NetworkReport::new(&simulation, 1)?;
    let layout = scenario.layout();
    let mut consumer = 0;
    let samples = (0..12)
        .map(|_| {
            simulation.advance()?;
            let state = simulation.download()?;
            let sold = |account: RetailAccount, good: Good, firm: usize| {
                state.get(layout.column(LayoutColumn::Retail { account, good }), firm)
            };
            (scenario.population_rows()..state.actors.len())
                .filter(|&firm| {
                    state.get(Field::EnterpriseModel, firm)
                        == enterprise::EnterpriseModel::Store as u64
                })
                .flat_map(|firm| Good::ALL.into_iter().map(move |good| (firm, good)))
                .for_each(|(firm, good)| {
                    let units = sold(RetailAccount::SoldFinal, good, firm);
                    assert_eq!(units, sold(RetailAccount::Sold, good, firm));
                    consumer += match good {
                        Good::Bread | Good::Flour | Good::Grain => 0,
                        _ => units,
                    };
                });
            report.sample(&simulation)
        })
        .collect::<Result<Vec<_>>>()?;
    assert!(consumer > 0);
    let observed = report.observation(&simulation)?;
    let state = simulation.download()?;
    let downloaded = Observation::read(
        &mut StateColumns::new(&state),
        &state.actors,
        scenario.layout(),
        geometry(&simulation)?,
        observed.day,
        Depth::Structure,
    )?;
    assert_eq!(observed, downloaded);
    assert!(samples.iter().all(|sample| sample.structure.is_some()));
    assert!(
        samples
            .iter()
            .any(|sample| sample.goods.values().any(|flow| flow.resold > 0))
    );
    assert!(
        downloaded
            .links
            .as_ref()
            .is_some_and(|links| !links.is_empty())
    );
    Ok(())
}

#[test]
fn rival_survey_matches_the_cheapest_delivered_stocked_dealer_ask_per_good_on_gpu() -> Result<()> {
    let scenario = Scenario::industrial(2_000, 11, Experiment::Baseline)?;
    let layout = scenario.layout();
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    let retail =
        |account: RetailAccount, good: Good| layout.column(LayoutColumn::Retail { account, good });
    let reviewed = (0..7)
        .map(|_| {
            let day = simulation.snapshot.day;
            [Phase::Opening, Phase::Observation, Phase::Proposal]
                .into_iter()
                .try_for_each(|phase| simulation.phase(phase, Trace::Discard).map(|_| ()))?;
            let geometry = geometry(&simulation)?;
            let state = simulation.download()?;
            let firms = scenario.population_rows()..state.actors.len();
            let ask = |firm: usize, good: Good| match state.actors.kind(firm).good() == Some(good) {
                true => state.get(Field::Price, firm),
                false => state.get(retail(RetailAccount::Quote, good), firm),
            };
            let checks = firms
                .clone()
                .filter(|&firm| state.get(Field::EnterpriseModel, firm) != 0)
                .filter(|&firm| (day + firm as u64).is_multiple_of(7))
                .flat_map(|firm| Good::ALL.into_iter().map(move |good| (firm, good)))
                .map(|(site, good)| {
                    let origin = state.actors.at(site).position;
                    let expected = firms
                        .clone()
                        .filter(|&firm| firm != site)
                        .filter(|&firm| {
                            state.get(Field::EnterpriseModel, firm)
                                == enterprise::EnterpriseModel::Distributor as u64
                                && state.get(Field::EnterpriseStatus, firm)
                                    == enterprise::EnterpriseState::Operating as u64
                                && state.actors.kind(firm).good() == Some(good)
                                && state.get(Field::inventory(good), firm) > 0
                                && ask(firm, good) > 0
                        })
                        .map(|firm| (firm, origin.distance(state.actors.at(firm).position)))
                        .filter(|&(_, distance)| distance <= geometry.search_radius)
                        .map(|(firm, distance)| ask(firm, good) + geometry.freight(good, distance))
                        .min()
                        .unwrap_or(0);
                    assert_eq!(
                        state.get(retail(RetailAccount::Rival, good), site),
                        expected,
                        "firm {site} good {good:?} day {day}"
                    );
                    usize::from(expected > 0)
                })
                .sum::<usize>();
            [
                Phase::Commitment,
                Phase::WorkPayment,
                Phase::ProvisionPurchase,
                Phase::PhysicalClose,
                Phase::AccountsDecisions,
                Phase::Audit,
            ]
            .into_iter()
            .try_for_each(|phase| simulation.phase(phase, Trace::Discard).map(|_| ()))?;
            Ok(checks)
        })
        .collect::<Result<Vec<_>>>()?;
    assert!(reviewed.iter().sum::<usize>() > 0);
    Ok(())
}

#[test]
fn merchants_buy_secondary_goods_only_while_trialling_or_trading_them_on_gpu() -> Result<()> {
    let scenario = Scenario::industrial(2_000, 11, Experiment::Baseline)?;
    let layout = scenario.layout();
    let mut simulation = Simulation::new(scenario.clone(), support::device(64)?)?;
    let position = |good: Good| {
        layout.column(LayoutColumn::Retail {
            account: RetailAccount::Position,
            good,
        })
    };
    let run = |simulation: &mut Simulation, phases: &[Phase]| {
        phases
            .iter()
            .try_for_each(|&phase| simulation.phase(phase, Trace::Discard).map(|_| ()))
    };
    let seen = (0..24)
        .map(|_| {
            run(&mut simulation, &[Phase::Opening])?;
            let opened = simulation.download()?;
            run(
                &mut simulation,
                &[
                    Phase::Observation,
                    Phase::Proposal,
                    Phase::Commitment,
                    Phase::WorkPayment,
                    Phase::ProvisionPurchase,
                ],
            )?;
            let bought = simulation.download()?;
            run(
                &mut simulation,
                &[Phase::PhysicalClose, Phase::AccountsDecisions, Phase::Audit],
            )?;
            let merchants = (scenario.population_rows()..opened.actors.len())
                .filter(|&firm| opened.get(Field::EnterpriseModel, firm) != 0);
            Ok(merchants
                .flat_map(|firm| Good::ALL.into_iter().map(move |good| (firm, good)))
                .filter(|&(firm, good)| opened.actors.kind(firm).good() != Some(good))
                .filter(|&(_, good)| !matches!(good, Good::Wood | Good::Tools))
                .map(|(firm, good)| {
                    let state = position::PositionState::of_word(opened.get(position(good), firm))
                        .expect("position code");
                    let incoming = bought.get(StateColumn::Transit(good), firm)
                        > opened.get(StateColumn::Transit(good), firm);
                    assert!(
                        !incoming
                            || matches!(
                                state,
                                position::PositionState::Trial | position::PositionState::Trading
                            ),
                        "firm {firm} bought {good:?} while {state:?}"
                    );
                    state
                })
                .collect::<Vec<_>>())
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    assert!(seen.contains(&position::PositionState::Trading));
    assert!(seen.contains(&position::PositionState::Trial));
    assert!(seen.contains(&position::PositionState::Liquidating));
    Ok(())
}

#[test]
fn merchants_ration_cash_by_daily_sales_across_the_lines_still_to_buy_on_gpu() -> Result<()> {
    let trading = position::PositionState::Trading.opening_word();
    let shares = [(0u64, 0u64), (24, 0), (72, 0), (24, 24), (24, 1_000)]
        .into_iter()
        .map(|(tools_demand, tools_stock)| {
            let mut config = ScenarioFixture::of(&economy()?).config();
            config.population.as_mut().unwrap().firms[1].inventories[Good::Tools] = tools_stock;
            let scenario = Scenario::new(config)?;
            let Row(dealer) = scenario.row_of(Identity(5)).unwrap();
            let column = |account: RetailAccount, good: Good| {
                scenario
                    .layout()
                    .column(LayoutColumn::Retail { account, good })
            };
            let mut initial = scenario.initial()?;
            [(Good::Steel, 24), (Good::Tools, tools_demand)]
                .into_iter()
                .for_each(|(good, demand)| {
                    initial.set(column(RetailAccount::Quote, good), dealer, 20);
                    initial.set(column(RetailAccount::Cost, good), dealer, 10);
                    initial.set(column(RetailAccount::Demand, good), dealer, demand);
                    initial.set(column(RetailAccount::Position, good), dealer, trading);
                });
            let mut simulation = resume_state(&scenario, &initial)?;
            [Phase::Opening, Phase::Observation, Phase::Proposal]
                .into_iter()
                .try_for_each(|phase| simulation.phase(phase, Trace::Discard).map(|_| ()))?;
            let state = simulation.download()?;
            Ok(state.get(column(RetailAccount::Earmarked, Good::Steel), dealer))
        })
        .collect::<Result<Vec<_>>>()?;
    let [alone, even, outweighed, half_stocked, overstocked] = shares[..] else {
        unreachable!("five tools lines")
    };
    assert_eq!(alone, 0);
    assert!((495_000..=500_000).contains(&even), "{even}");
    assert!((745_000..=750_000).contains(&outweighed), "{outweighed}");
    assert_eq!(half_stocked, even);
    assert_eq!(overstocked, 0);
    Ok(())
}

#[test]
fn heating_fuel_lines_hold_stock_and_price_through_the_warm_season_on_gpu() -> Result<()> {
    let track = |opening: position::PositionState,
                 day: u64|
     -> Result<Vec<[(position::PositionState, u64); 2]>> {
        let mut config = ScenarioFixture::of(&economy()?).config();
        config.behavior.price_response = PerMille::WHOLE;
        let firm = &mut config.population.as_mut().unwrap().firms[1];
        firm.inventories[Good::Coal] = 100;
        firm.inventories[Good::Steel] = 100;
        let scenario = Scenario::new(config)?;
        let Row(dealer) = scenario.row_of(Identity(5)).unwrap();
        let column = |account: RetailAccount, good: Good| {
            scenario
                .layout()
                .column(LayoutColumn::Retail { account, good })
        };
        let mut initial = scenario.initial()?;
        initial.day = day;
        [Good::Coal, Good::Steel].into_iter().for_each(|good| {
            initial.set(column(RetailAccount::Quote, good), dealer, 20);
            initial.set(column(RetailAccount::Cost, good), dealer, 10);
            initial.set(
                column(RetailAccount::Position, good),
                dealer,
                opening.opening_word(),
            );
        });
        let mut simulation = resume_state(&scenario, &initial)?;
        (0..14)
            .map(|_| {
                simulation.advance()?;
                let state = simulation.download()?;
                Ok([Good::Coal, Good::Steel].map(|good| {
                    (
                        position::PositionState::of_word(
                            state.get(column(RetailAccount::Position, good), dealer),
                        )
                        .unwrap_or_default(),
                        state.get(column(RetailAccount::Quote, good), dealer),
                    )
                }))
            })
            .collect()
    };
    let summer = track(position::PositionState::Trading, 150)?;
    let held = summer
        .iter()
        .position(|[(coal, _), _]| *coal == position::PositionState::Holding)
        .expect("coal is held in summer");
    assert!(
        summer[held..]
            .iter()
            .all(|[coal, _]| *coal == summer[held][0])
    );
    let [_, (steel, _)] = summer[summer.len() - 1];
    assert_eq!(steel, position::PositionState::Liquidating);
    let cleared = summer
        .iter()
        .position(|[_, (steel, _)]| *steel == position::PositionState::Liquidating)
        .expect("steel liquidates");
    assert!(summer[summer.len() - 1][1].1 < summer[cleared][1].1);
    let autumn = track(position::PositionState::Holding, 270)?;
    let [(coal, _), (steel, _)] = autumn[0];
    assert_eq!(coal, position::PositionState::Holding);
    assert_eq!(steel, position::PositionState::Trading);
    let [(coal, _), _] = autumn[autumn.len() - 1];
    assert_eq!(coal, position::PositionState::Trading);
    Ok(())
}
