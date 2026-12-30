use super::{Actor, ActorRow, Code, LOW_WORD, Living, People, Work, loss, move_people, ticks};
use crate::habits::order_loss;
use anyhow::Result;
use bad_econ_compute::testing::device;
use bad_econ_core::system;
use bad_econ_core::world::Version;
use bad_econ_domain::{
    ActorKind, BAND_WORDS, CASH_WORDS, CREW_WORDS, Detail, Economy, Experiment, Field, Good,
    GroupTarget, HOUSEHOLD_BANDS, LayoutColumn, PURSE_WORDS, Parting, Position, RetailAccount,
    Scenario, State,
    enterprise::{EnterpriseModel, EnterpriseState},
};
use bad_econ_world::purses::{Heating, SavingsPlan};
use bad_econ_world::{
    Location,
    configuration::Configured,
    crews,
    kinds::good_word,
    purses,
    stock::each_good,
    world::{Opening, World},
};
use cubecl::prelude::*;

#[system(over = Actor)]
fn forecast_shortages(mut row: ActorRow, people: People) {
    let id = row.id().row();
    if id < 16 {
        let group = row.view();
        let fortune = people.means.look(&group);
        let plan = SavingsPlan {
            stock: group.inventory(each_good(good_word(Good::Bread))),
            target: ticks(2, 0),
            goal: ticks(20, 0),
        };
        let prices = people.prices(&group, 5, 5);
        let heating = Heating {
            comfort: 4u64,
            minimum: 4u64,
            days: 0u32,
        };
        let orders = people
            .means
            .outlook(&group, &fortune, &plan, &heating, &prices);
        let living = Living::of(&group, 0, 0, 0);
        let batch = u64::cast_from(people.config.batch_output(good_word(Good::Wood)));
        let units = select(id == 0, 0u64, select(id == 1, 1u64, batch));
        let score = order_loss(
            &people.config,
            Good::Wood,
            units,
            &living,
            units + 1,
            &living,
            1.0f32,
        );
        row.set_demand(ticks(orders.buyers.members, 0));
        row.set_sales(ticks(orders.luxury.members, 0));
        row.set_due(ticks(u32::cast_from(orders.coal), 0));
        row.set_purchased(ticks(u32::cast_from(orders.wood), 0));
        row.set_shortage(ticks(u32::cast_from(orders.unmet), 0));
        row.set_plan(ticks(u32::cast_from(orders.burned_coal), 0));
        row.set_slots(ticks(u32::cast_from(orders.burned_wood), 0));
        row.set_parting_workers(ticks(u32::cast_from(score * 100.0f32), 0));
    }
}

#[test]
fn shortages_preserve_fuel_choices_joint_savings_and_batch_boundaries_on_gpu() -> Result<()> {
    let device = device(64)?;
    let scenario = Scenario::for_people(
        2000,
        Detail::from(GroupTarget::at_least_one(50)),
        Economy::Industrial,
        42,
        Experiment::Shortage,
    )?;
    let mut state = scenario.initial()?;
    enum Shop {
        Both,
        WoodOnly,
        CoalOnly,
        DearCoal,
        Busy,
        Unknown,
        Far,
        LastLog,
        LastSale,
        FourPerBuyer,
    }
    let cases = [
        (1, 2, 15, 1, Shop::Both),
        (2, 1, 15, 1, Shop::Both),
        (2, 0, 2, 1, Shop::Both),
        (2, 0, 1, 1, Shop::Both),
        (2, 0, 3, 1, Shop::Both),
        (1, 2, 15, 0, Shop::Both),
        (2, 0, 15, 1, Shop::WoodOnly),
        (2, 0, 15, 1, Shop::CoalOnly),
        (2, 0, 15, 1, Shop::DearCoal),
        (2, 0, 15, 1, Shop::Busy),
        (2, 0, 1, 1, Shop::Unknown),
        (2, 0, 15, 1, Shop::Far),
        (2, 0, 17, 1, Shop::LastLog),
        (2, 0, 17, 1, Shop::LastSale),
        (0, 0, 8, 2, Shop::FourPerBuyer),
        (2, 0, 10_000, 1, Shop::Unknown),
    ];
    let quote = |good| {
        scenario.layout().column(LayoutColumn::Retail {
            account: RetailAccount::Quote,
            good,
        })
    };
    for (row, (poor, rich, cash, food, shop)) in cases.into_iter().enumerate() {
        let seller = state.actors.first_firm() + row;
        let mut actor = state.actors.at(seller);
        actor.kind = ActorKind::Firm(Good::Bread);
        actor.position = state.actors.at(row).position;
        if matches!(shop, Shop::Far) {
            actor.position.x += 11;
        }
        state.actors.set(seller, actor);
        state.set_code(seller, EnterpriseModel::Store);
        state.set_code(seller, EnterpriseState::Operating);
        state.set(Field::RetailOpen, seller, 100);
        state.set(Field::Sales, seller, 0);
        state.set(Field::Coal, seller, 20);
        state.set(Field::Wood, seller, 20);
        state.set(quote(Good::Coal), seller, 3);
        state.set(quote(Good::Wood), seller, 2);
        state.set(Field::BreadShop, row, seller as u64 + 1);
        match shop {
            Shop::WoodOnly => state.set(Field::Coal, seller, 0),
            Shop::CoalOnly => state.set(Field::Wood, seller, 0),
            Shop::DearCoal => state.set(quote(Good::Coal), seller, 5),
            Shop::Busy => state.set(Field::RetailOpen, seller, 0),
            Shop::Unknown => state.set(Field::BreadShop, row, 0),
            Shop::LastLog | Shop::LastSale => {
                state.set(Field::Coal, seller, 0);
                let limit = match shop {
                    Shop::LastLog => Field::Wood,
                    _ => Field::RetailOpen,
                };
                state.set(limit, seller, 1);
            }
            Shop::FourPerBuyer => {
                state.set(quote(Good::Coal), seller, 6);
                state.set(quote(Good::Wood), seller, 4);
            }
            Shop::Both | Shop::Far => (),
        }
        for (field, value) in [
            (Field::LivingMembers, 2),
            (Field::Cash, cash),
            (Field::Bread, 2),
            (Field::FoodPrice, 1),
            (Field::Wood, poor + rich),
            (Field::Coal, 0),
        ] {
            state.set(field, row, value);
        }
        let wallet = &mut state.purses[row * PURSE_WORDS..][..PURSE_WORDS];
        wallet.fill(0);
        let broke = u32::from(!matches!(shop, Shop::FourPerBuyer));
        wallet[..5].copy_from_slice(&[broke, 2 - broke, cash as u32, 0, (2 - broke) << 16]);
        for (rank, logs, bread) in [(0, poor, 2 - food), (1, rich, food)] {
            let at = CASH_WORDS + rank * BAND_WORDS;
            wallet[at] = [broke, 2 - broke][rank];
            wallet[at + 2] = bread;
            wallet[at + BAND_WORDS - 4] = logs as u32;
        }
    }
    let mut config = Configured::new(&device, &scenario, &state);
    config.config.search_radius = 10;
    let world = World::new(
        &device,
        Opening {
            config,
            capacity: state.actors.len(),
            balances: Vec::new(),
            scenario,
            state: state.clone(),
        },
    )?;
    world.play().run(forecast_shortages);
    world.check()?;
    state.values = world.ledger(Version::Live)?;
    let values = |field| [0, 1, 2, 3, 4, 5].map(|row| state.get(field, row));
    let local = |field| [6, 7, 8, 9, 10, 11].map(|row| state.get(field, row));
    assert_eq!(local(Field::Due), [0, 1, 0, 0, 0, 0]);
    assert_eq!(local(Field::Purchased), [2, 0, 2, 0, 0, 0]);
    assert_eq!(local(Field::Shortage), [0, 0, 0, 2, 2, 2]);
    assert_eq!(local(Field::Demand), [0, 0, 0, 1, 0, 1]);
    assert_eq!(values(Field::Demand), [1, 0, 0, 0, 0, 0]);
    assert_eq!(values(Field::Sales), [1, 0, 0, 0, 0, 0]);
    assert_eq!(values(Field::Due), [0, 1, 0, 0, 1, 0]);
    assert_eq!(values(Field::Purchased), [0, 0, 1, 0, 0, 0]);
    assert_eq!(values(Field::Shortage), [1, 0, 1, 2, 0, 1]);
    assert_eq!(values(Field::Plan), [0, 1, 0, 0, 1, 0]);
    assert_eq!(values(Field::Slots), [3, 2, 3, 2, 2, 3]);
    for row in [12, 13] {
        assert_eq!(state.get(Field::Purchased, row), 1);
        assert_eq!(state.get(Field::Shortage, row), 1);
        assert_eq!(state.get(Field::Demand, row), 1);
    }
    assert_eq!(state.get(Field::Due, 14), 0);
    assert_eq!(state.get(Field::Purchased, 14), 2);
    assert_eq!(state.get(Field::Shortage, 14), 2);
    assert_eq!(state.get(Field::Shortage, 15), 0);
    assert_eq!(
        state.get(Field::Due, 15) * 2 + state.get(Field::Purchased, 15),
        2
    );
    let scores = values(Field::PartingWorkers);
    assert!(scores[0] > scores[1]);
    assert!(scores[2] > scores[1]);
    Ok(())
}

#[system(over = Actor)]
fn compare_identical_groups(mut row: ActorRow) {
    let people = row.living_members().extract(LOW_WORD);
    let own = Living::of(&row.view(), 0, people, people);
    row.set_parting_workers(ticks(u32::cast_from(loss(&own, &own)), 0));
}

#[test]
fn the_cost_of_sharing_searches_falls_as_food_and_heat_recover_on_gpu() -> Result<()> {
    let device = device(64)?;
    let scenario = Scenario::for_people(
        2_000,
        Detail::from(GroupTarget::at_least_one(50)),
        Economy::Industrial,
        42,
        Experiment::Shortage,
    )?;
    let mut state = scenario.initial()?;
    let supplies = [
        (0, 0, 0),
        (4, 0, 0),
        (8, 0, 0),
        (8, 0, 8),
        (8, 4, 8),
        (0, 8, 0),
    ];
    for (row, (bread, coal, wood)) in supplies.into_iter().enumerate() {
        state.set(Field::LivingMembers, row, 8);
        state.set(Field::Bread, row, bread);
        state.set(Field::HeatingNeed, row, 16);
        state.set(Field::Coal, row, coal);
        state.set(Field::Wood, row, wood);
    }
    let world = World::new(
        &device,
        Opening {
            config: Configured::new(&device, &scenario, &state),
            capacity: state.actors.len(),
            balances: Vec::new(),
            scenario,
            state: state.clone(),
        },
    )?;
    world.play().run(compare_identical_groups);
    world.check()?;
    state.values = world.ledger(Version::Live)?;
    let costs = [0, 1, 2, 3, 4, 5].map(|row| state.get(Field::PartingWorkers, row));
    assert_eq!(costs, [8, 5, 4, 1, 0, 4]);
    Ok(())
}

#[system(over = Actor)]
fn compare_production(mut row: ActorRow, people: People) {
    let id = row.id().row();
    if id < 9 {
        let living = Living::of(&row.view(), 0, 0, 0);
        let mut own = Work::none();
        let mut other = Work::none();
        let cloth = Code::<ActorKind>::of(comptime!(ActorKind::Firm(Good::Cloth)));
        let cotton = Code::<ActorKind>::of(comptime!(ActorKind::Firm(Good::Cotton)));
        let railway = Code::<ActorKind>::of(comptime!(ActorKind::Firm(Good::Railway)));
        let wood = Code::<ActorKind>::of(comptime!(ActorKind::Firm(Good::Wood)));
        let engine = Code::<ActorKind>::of(comptime!(ActorKind::Firm(Good::Locomotives)));
        let luxury = Code::<ActorKind>::of(comptime!(ActorKind::Firm(Good::LuxuryClothes)));
        let product = Code::<ActorKind>::select(id == 7, engine, luxury);
        let transport = Code::<ActorKind>::select(id < 7, railway, product);
        let goods = Code::<ActorKind>::select(id < 2, cloth, wood);
        let industry = Code::<ActorKind>::select(id < 4, goods, transport);
        own.employ(
            &people.config,
            &industry,
            &row.view(),
            1,
            1,
            u32::cast_from(id == 3),
        );
        if id < 4 {
            let rival = Code::<ActorKind>::select(id == 1, cotton, industry);
            other.employ(&people.config, &rival, &row.view(), 1, 1, 0);
        }
        let jobs = own.loss(&living, &other, &living);
        let lot = people.means.purchase_lot();
        let orders = people.purchases(id, lot);
        let same = people.purchases(0, lot);
        let demand = orders.loss(&people.config, &living, &same, &living);
        row.set_parting_workers(ticks(u32::cast_from(jobs * 100.0f32), 0));
        row.set_shortage(ticks(u32::cast_from(demand * 100.0f32), 0));
        row.set_demand(ticks(u32::cast_from(orders.clothes), 0));
    }
}

#[test]
fn regrouping_prices_distinct_industries_lost_shifts_and_joint_purchasing_power_on_gpu()
-> Result<()> {
    let device = device(64)?;
    let scenario = Scenario::for_people(
        2_000,
        Detail::from(GroupTarget::at_least_one(50)),
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let mut state = scenario.initial()?;
    for row in 0..9 {
        state.set_code(row, EnterpriseModel::Producer);
        for (field, value) in [
            (Field::LivingMembers, 2),
            (Field::FoodPrice, 10),
            (Field::FoodNeed, 2),
            (Field::NutritionNeed, 2),
            (Field::Bread, 100),
            (Field::Cash, 1_000_000),
            (Field::inventory(Good::Clothes), u64::from(row == 3) * 2),
            (Field::HeatingNeed, 0),
            (Field::OutputTicks, 100),
            (Field::BatchCrew, 1),
            (Field::Plan, 10),
            (Field::Slots, 0),
            (Field::RailCapacity, if row == 6 { 4000 } else { 1000 }),
            (Field::FinishedToday, 1000),
            (Field::Sales, u64::from(row >= 5) * 500),
        ] {
            state.set(field, row, value);
        }
        let wallet = &mut state.purses[row * PURSE_WORDS..][..PURSE_WORDS];
        wallet.fill(0);
        wallet[..5].copy_from_slice(&[1, 1, 1_000_000, 0, 1000 << 16]);
        wallet[CASH_WORDS] = 1;
        wallet[CASH_WORDS + BAND_WORDS] = 1;
        wallet[CASH_WORDS + (row % 2) * BAND_WORDS + 2] = 100;
    }
    let world = World::new(
        &device,
        Opening {
            config: Configured::new(&device, &scenario, &state),
            capacity: state.actors.len(),
            balances: Vec::new(),
            scenario,
            state: state.clone(),
        },
    )?;
    world.play().run(compare_production);
    world.check()?;
    state.values = world.ledger(Version::Live)?;
    let jobs = |row| state.get(Field::PartingWorkers, row);
    assert_eq!(jobs(0), 0);
    assert!(jobs(1) > jobs(0));
    assert_eq!(jobs(2), 0);
    assert!(jobs(3) > jobs(2));
    assert!(jobs(5) > jobs(4));
    assert_eq!(jobs(5), jobs(6));
    assert!(jobs(7) > jobs(8));
    assert_eq!(state.get(Field::Shortage, 0), 0);
    assert!(state.get(Field::Shortage, 1) > 0);
    assert_eq!(
        [0, 1, 3].map(|row| state.get(Field::Demand, row)),
        [0, 1, 0]
    );
    Ok(())
}

#[system(over = Actor)]
fn compare_grain_markets(mut row: ActorRow, people: People) {
    let id = row.id().row();
    if id < 4 {
        let nearby = people.displaced_grain(id, 1, 1);
        let elsewhere = people.displaced_grain(id, 1, 2);
        row.set_demand(ticks(u32::cast_from(nearby), 0));
        row.set_shortage(ticks(u32::cast_from(elsewhere), 0));
    }
}

#[test]
fn moving_a_farm_between_markets_counts_sales_and_unreserved_grain_on_gpu() -> Result<()> {
    let device = device(64)?;
    let scenario = Scenario::for_people(
        2_000,
        GroupTarget::at_least_one(50),
        Economy::Industrial,
        42,
        Experiment::Shortage,
    )?;
    let mut state = scenario.initial()?;
    for (row, reserve) in [8, 12, 15, 0].into_iter().enumerate() {
        state.set(Field::LandPlots, row, u64::from(row < 3));
        state.set(Field::Grain, row, 12);
        state.set(Field::GrainReserve, row, reserve);
        state.set(Field::GrainSales, row, 3);
    }
    let world = World::new(
        &device,
        Opening {
            config: Configured::new(&device, &scenario, &state),
            capacity: state.actors.len(),
            balances: Vec::new(),
            scenario,
            state: state.clone(),
        },
    )?;
    world.play().run(compare_grain_markets);
    world.check()?;
    state.values = world.ledger(Version::Live)?;
    let costs = |field| [0, 1, 2, 3].map(|row| state.get(field, row));
    assert_eq!(costs(Field::Demand), [0, 0, 0, 0]);
    assert_eq!(costs(Field::Shortage), [7, 3, 3, 0]);
    Ok(())
}

#[system(over = Actor)]
fn compare_mills(mut row: ActorRow, people: People) {
    if row.id().row() < 6 {
        let steel = Code::<ActorKind>::of(comptime!(ActorKind::Firm(Good::Steel)));
        let living = Living::of(&row.view(), 0, 0, 0);
        let mut mill = Work::none();
        mill.employ(&people.config, &steel, &row.view(), 2, 1, 0);
        let jobs = mill.loss(&living, &Work::none(), &living);
        row.set_parting_workers(ticks(u32::cast_from(jobs * 100.0f32), 0));
    }
}

#[test]
fn steel_jobs_reflect_trial_batches_after_stock_and_pipeline_on_gpu() -> Result<()> {
    let device = device(64)?;
    let scenario = Scenario::for_people(
        2_000,
        GroupTarget::at_least_one(50),
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let mut state = scenario.initial()?;
    let stocks = [[0, 0], [1, 0], [0, 8], [8, 1], [16, 0], [0, 0]];
    for (row, [finished, pipeline]) in stocks.into_iter().enumerate() {
        state.set_code(row, EnterpriseModel::Producer);
        state.set_code(row, EnterpriseState::Operating);
        state.set(Field::LivingMembers, row, 1);
        state.set(Field::Cash, row, 0);
        state.set(Field::OutputTicks, row, 8);
        state.set(Field::BatchCrew, row, 1);
        state.set(Field::Steel, row, finished);
        state.set(Field::Pipeline, row, pipeline);
    }
    state.set_code(5, EnterpriseState::Dormant);
    let world = World::new(
        &device,
        Opening {
            config: Configured::new(&device, &scenario, &state),
            capacity: state.actors.len(),
            balances: Vec::new(),
            scenario,
            state: state.clone(),
        },
    )?;
    world.play().run(compare_mills);
    world.check()?;
    state.values = world.ledger(Version::Live)?;
    let jobs = |row| state.get(Field::PartingWorkers, row);
    assert!(jobs(0) > jobs(1));
    assert_eq!(jobs(1), jobs(2));
    assert!(jobs(2) > jobs(3));
    assert_eq!(jobs(3), jobs(4));
    assert_eq!(jobs(4), jobs(5));
    Ok(())
}

#[system(over = Actor)]
fn compare_commutes(mut row: ActorRow, people: People) {
    let id = row.id().row();
    if id < 3 {
        let living = Living::of(&row.view(), 0, 0, 0);
        let home = Location::new(0, 0);
        let destination = Location::new(people.config.search_radius, u32::cast_from(id == 1));
        let capacity = select(id == 2, 1u32, 1000u32);
        let stay = people.work(id, &home, 1000);
        let moved = people.work(id, &destination, capacity);
        let penalty = stay.loss(&living, &moved, &living);
        row.set_demand(ticks(u32::cast_from(penalty * 100.0f32), 0));
    }
}

#[test]
fn a_move_beyond_hiring_range_costs_the_same_shift_as_running_out_of_time_on_gpu() -> Result<()> {
    let device = device(64)?;
    let scenario = Scenario::for_people(
        2_000,
        Detail::from(GroupTarget::at_least_one(50)),
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let mut state = scenario.initial()?;
    let firm = state.actors.first_firm();
    for row in [0, 1, 2, firm] {
        let mut actor = state.actors.at(row);
        actor.position = Position { x: 0, y: 0 };
        state.actors.set(row, actor);
    }
    for row in 0..3 {
        state.set(Field::LivingMembers, row, 1);
        state.set(Field::Fatigue, row, 0);
        let crew = &mut state.crews[row * CREW_WORDS..][..CREW_WORDS];
        crew.fill(0);
        crew[..3].copy_from_slice(&[firm as u32 + 1, 1, 10]);
    }
    let mut config = Configured::new(&device, &scenario, &state);
    config.config.search_radius = 10;
    let world = World::new(
        &device,
        Opening {
            config,
            capacity: state.actors.len(),
            balances: Vec::new(),
            scenario,
            state: state.clone(),
        },
    )?;
    world.play().run(compare_commutes);
    world.check()?;
    state.values = world.ledger(Version::Live)?;
    let cost = |row| state.get(Field::Demand, row);
    assert_eq!(cost(0), 0);
    assert!(cost(1) > 0);
    assert_eq!(cost(1), cost(2));
    Ok(())
}

#[derive(Clone, Copy)]
enum Hungry {
    Broke,
    Paid,
}

fn prepare(state: &mut State, row: usize, hungry: Hungry, reason: Parting, employer: u32) {
    for group in row..=row + 1 {
        for field in [
            Field::LivingMembers,
            Field::EligibleWorkers,
            Field::YoungAdults,
            Field::OlderAdults,
            Field::Infants,
            Field::Children,
            Field::Seniors,
            Field::Cash,
            Field::Bread,
            Field::Wood,
            Field::Coal,
            Field::IncomeForecast,
            Field::RentArrears,
            Field::CohortFamineExposure,
            Field::HousingAvailable,
            Field::UnionMembers,
        ] {
            state.set(field, group, 0);
        }
        state.purses[group * PURSE_WORDS..][..PURSE_WORDS].fill(0);
        state.crews[group * CREW_WORDS..][..CREW_WORDS].fill(0);
    }
    for field in [
        Field::LivingMembers,
        Field::EligibleWorkers,
        Field::YoungAdults,
    ] {
        state.set(field, row, 10);
    }
    state.set(Field::Cash, row, 500);
    state.set(Field::Bread, row, 5_000_000_000);
    state.set(Field::Coal, row, 75);
    state.set(Field::Wood, row, 15);
    state.set(Field::RentArrears, row, 35);
    state.set(Field::IncomeForecast, row, 6_000_000_000);
    state.set(Field::CohortFamineExposure, row, 800);
    state.set(Field::PartingWorkers, row, 5);
    state.set_code(row, reason);
    state.set(Field::SplitsFrom, row + 1, row as u64 + 1);
    let wallet = &mut state.purses[row * PURSE_WORDS..][..PURSE_WORDS];
    wallet[..5].copy_from_slice(&[5, 5, 500, 0, 10 << 16]);
    let poor = CASH_WORDS;
    let rich = poor + BAND_WORDS;
    let (hungry, working) = match hungry {
        Hungry::Broke => (poor, rich),
        Hungry::Paid => (rich, poor),
    };
    wallet[poor] = 5;
    wallet[rich] = 5;
    wallet[working + 1] = 5;
    wallet[working + 2..working + 6].copy_from_slice(&[
        5_000_000_000u64 as u32,
        1,
        6_000_000_000u64 as u32,
        1,
    ]);
    wallet[working + BAND_WORDS - 6] = 75;
    wallet[hungry + BAND_WORDS - 4] = 15;
    wallet[hungry + 6] = 35;
    wallet[hungry + 8..hungry + 13].copy_from_slice(&[5, 8_000, 0, 50_000, 0]);
    state.crews[row * CREW_WORDS..][..2].copy_from_slice(&[employer, 5]);
}

#[test]
fn same_totals_different_households_part_with_their_own_food_pay_and_hardship_on_gpu() -> Result<()>
{
    let device = device(64)?;
    let scenario = Scenario::for_people(
        2_000,
        Detail::from(GroupTarget::at_least_one(50)),
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let mut state = scenario.initial()?;
    let employer = scenario.population_rows() as u32 + 1;
    prepare(&mut state, 0, Hungry::Broke, Parting::Poorest, employer);
    prepare(&mut state, 2, Hungry::Paid, Parting::Poorest, employer);
    prepare(&mut state, 4, Hungry::Paid, Parting::Jobless, employer);
    let opening = Opening {
        config: Configured::new(&device, &scenario, &state),
        capacity: state.actors.len(),
        balances: Vec::new(),
        scenario,
        state: state.clone(),
    };
    let world = World::new(&device, opening)?;
    assert!(world.instance(super::weigh_divisions).spec.filter.is_some());
    assert!(world.instance(move_people).spec.filter.is_some());
    world.play().run(move_people);
    state.values = world.ledger(Version::Live)?;
    let wallets = purses::history(&world, Version::Live)?;
    let jobs = crews::history(&world, Version::Live)?;
    for row in 0..6 {
        let working = [0, 3, 4].contains(&row);
        let employed = u64::from(working);
        let broke = [1, 3, 4].contains(&row);
        let wanted = [
            (Field::LivingMembers, 5),
            (Field::Cash, if broke { 0 } else { 500 }),
            (Field::Bread, employed * 5_000_000_000),
            (Field::Coal, employed * 75),
            (Field::Wood, (1 - employed) * 15),
            (Field::IncomeForecast, employed * 6_000_000_000),
            (Field::RentArrears, (1 - employed) * 35),
            (Field::CohortFamineExposure, (1 - employed) * 1_600),
        ];
        for (field, expected) in wanted {
            assert_eq!(state.get(field, row), expected, "{field:?}, group {row}");
        }
        assert_eq!(state.get(Field::Job, row), employed * u64::from(employer));
        let band = row * PURSE_WORDS + CASH_WORDS + usize::from(!broke) * BAND_WORDS;
        assert_eq!(wallets[band], 5);
        assert_eq!(wallets[band + 1], 5 * u32::from(working));
        assert_eq!(wallets[band + 8], 5 * u32::from(!working));
        assert_eq!(wallets[band + 11], 50_000 * u32::from(!working));
        assert_eq!(jobs[row * CREW_WORDS + 1], 5 * u32::from(working));
    }
    Ok(())
}

#[test]
fn uneven_splits_keep_large_cohorts_and_their_assets_intact_on_gpu() -> Result<()> {
    let device = device(64)?;
    let scenario = Scenario::for_people(
        2_000,
        Detail::from(GroupTarget::at_least_one(50)),
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let mut state = scenario.initial()?;
    let employer = scenario.population_rows() as u32 + 1;
    let departing = [7u32, 213, 50_003, 1_000_000_007];
    for (pair, count) in departing.into_iter().enumerate() {
        let row = pair * 2;
        prepare(&mut state, row, Hungry::Broke, Parting::Poorest, employer);
        for field in [
            Field::LivingMembers,
            Field::YoungAdults,
            Field::EligibleWorkers,
        ] {
            state.set(field, row, u64::from(count) + 5);
        }
        state.set(Field::PartingWorkers, row, count.into());
        let wallet = &mut state.purses[row * PURSE_WORDS..][..PURSE_WORDS];
        wallet[0] = count;
        wallet[CASH_WORDS] = count;
    }
    let opening = Opening {
        config: Configured::new(&device, &scenario, &state),
        capacity: state.actors.len(),
        balances: Vec::new(),
        scenario,
        state: state.clone(),
    };
    let world = World::new(&device, opening)?;
    world.play().run(move_people);
    state.values = world.ledger(Version::Live)?;
    let wallets = purses::history(&world, Version::Live)?;
    for (pair, count) in departing.into_iter().enumerate() {
        let row = pair * 2;
        for (field, kept, moved) in [
            (Field::LivingMembers, 5, count.into()),
            (Field::YoungAdults, 5, count.into()),
            (Field::Cash, 500, 0),
            (Field::Bread, 5_000_000_000, 0),
            (Field::IncomeForecast, 6_000_000_000, 0),
            (Field::RentArrears, 0, 35),
            (Field::Wood, 0, 15),
            (Field::Coal, 75, 0),
        ] {
            assert_eq!(state.get(field, row), kept, "{field:?} kept for {count}");
            assert_eq!(
                state.get(field, row + 1),
                moved,
                "{field:?} moved for {count}"
            );
        }
        let wallet = (row + 1) * PURSE_WORDS;
        assert_eq!(wallets[wallet], count);
        assert_eq!(wallets[wallet + CASH_WORDS], count);
        assert_eq!(wallets[wallet + CASH_WORDS + 8], 5);
    }
    Ok(())
}

#[test]
fn merging_full_wallets_keeps_each_cohorts_assets_together_on_gpu() -> Result<()> {
    let device = device(64)?;
    let scenario = Scenario::for_people(
        2_000,
        Detail::from(GroupTarget::at_least_one(50)),
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let mut state = scenario.initial()?;
    let employer = scenario.population_rows() as u32 + 1;
    prepare(&mut state, 0, Hungry::Broke, Parting::Poorest, employer);
    state.set(Field::SplitsFrom, 1, 0);
    state.set(Field::JoinsGroup, 0, 2);
    for row in 0..2 {
        let roots: [u32; HOUSEHOLD_BANDS - 1] = std::array::from_fn(|i| (4 * i + row + 1) as u32);
        let people = roots.len() as u64 * 3;
        let total = u64::from(roots.map(|n| n * n).into_iter().sum::<u32>()) * 3;
        for (field, amount) in [
            (Field::LivingMembers, people),
            (Field::YoungAdults, people),
            (Field::EligibleWorkers, people),
            (Field::PartingWorkers, 0),
            (Field::Cash, total),
            (Field::Bread, 2 * total),
            (Field::Coal, 0),
            (Field::Wood, 0),
            (Field::IncomeForecast, 3 * total),
            (Field::RentArrears, 4 * total),
        ] {
            state.set(field, row, amount);
        }
        let words = &mut state.purses[row * PURSE_WORDS..][..PURSE_WORDS];
        words.fill(0);
        for (index, root) in roots.into_iter().enumerate() {
            let cash = root * root * 3;
            words[1 + index * 4..][..4].copy_from_slice(&[3, cash, 0, root << 16]);
            let start = CASH_WORDS + (index + 1) * BAND_WORDS;
            words[start..][..8].copy_from_slice(&[3, 0, 2 * cash, 0, 3 * cash, 0, 4 * cash, 0]);
        }
        state.crews[row * CREW_WORDS..][..CREW_WORDS].fill(0);
    }
    let total = state.get(Field::Cash, 0) + state.get(Field::Cash, 1);
    let opening = Opening {
        config: Configured::new(&device, &scenario, &state),
        capacity: state.actors.len(),
        balances: Vec::new(),
        scenario,
        state,
    };
    let world = World::new(&device, opening)?;
    world.play().run(move_people);
    let saved = purses::history(&world, Version::Live)?;
    let joined = &saved[PURSE_WORDS..2 * PURSE_WORDS];
    assert!(saved[..PURSE_WORDS].iter().all(|word| *word == 0));
    let mut counted = 0;
    let mut cash = 0u64;
    for (index, layer) in joined[1..CASH_WORDS].chunks_exact(4).enumerate() {
        let at = CASH_WORDS + (index + 1) * BAND_WORDS;
        let band = &joined[at..][..BAND_WORDS];
        assert_eq!(band[0], layer[0]);
        assert_eq!([band[2], band[4], band[6]], [2, 3, 4].map(|n| n * layer[1]));
        counted += band[0];
        cash += u64::from(layer[1]);
    }
    assert_eq!(counted, 6 * (HOUSEHOLD_BANDS as u32 - 1));
    assert_eq!(cash, total);
    Ok(())
}

#[test]
fn an_owner_forms_a_household_with_its_own_pay_savings_and_food_on_gpu() -> Result<()> {
    use bad_econ_domain::demography::PersonIdentity;
    use bad_econ_world::registry::HouseholdFormation;
    let device = device(64)?;
    let scenario = Scenario::for_people(
        2_000,
        Detail::from(GroupTarget::at_least_one(50)),
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let mut state = scenario.initial()?;
    let employer = scenario.population_rows() as u32 + 1;
    prepare(&mut state, 0, Hungry::Broke, Parting::Poorest, employer);
    for (field, amount) in [
        (Field::Cash, 50),
        (Field::Bread, 500_000_000),
        (Field::LivingMembers, 1),
    ] {
        state.set(field, 0, state.get(field, 0) - amount);
        state.set(field, 1, amount);
    }
    state.set(Field::InvestmentGood, 1, 1);
    let world = World::new(
        &device,
        Opening {
            config: Configured::new(&device, &scenario, &state),
            capacity: state.actors.len(),
            balances: Vec::new(),
            scenario,
            state: state.clone(),
        },
    )?;
    super::form_wallets(
        &world,
        &[HouseholdFormation {
            parent: 0,
            household: 1,
            person: PersonIdentity(1),
        }],
    );
    state.values = world.ledger(Version::Live)?;
    for (field, amounts) in [
        (Field::Cash, [400, 100]),
        (Field::Bread, [4_000_000_000, 1_000_000_000]),
        (Field::IncomeForecast, [4_800_000_000, 1_200_000_000]),
        (Field::RentArrears, [35, 0]),
        (Field::LivingMembers, [9, 1]),
    ] {
        assert_eq!(
            [0, 1].map(|row| state.get(field, row)),
            amounts,
            "{field:?}"
        );
    }
    let wallets = purses::history(&world, Version::Live)?;
    assert_eq!(wallets[PURSE_WORDS + CASH_WORDS + BAND_WORDS + 1], 1);
    let employment = crews::history(&world, Version::Live)?;
    assert_eq!(&employment[CREW_WORDS..][..2], &[employer, 1]);
    Ok(())
}

#[test]
fn a_founder_uses_a_vacancy_and_keeps_the_household_budget_fixed_on_gpu() -> Result<()> {
    use bad_econ_domain::enterprise::EstateStatus;
    use bad_econ_world::registry::{
        records::{BirthCode, PendingRecord, Petitions},
        request::{HouseholdSplit, Request, RequestKind, RequestWord},
    };
    let device = device(64)?;
    let scenario = Scenario::for_people(
        2_000,
        Detail::from(GroupTarget::at_least_one(50)),
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let mut state = scenario.initial()?;
    let employer = scenario.population_rows() as u32 + 1;
    prepare(&mut state, 0, Hungry::Broke, Parting::Poorest, employer);
    state.set(Field::InvestmentGood, 0, 1);
    state.set(Field::InvestmentFirm, 1, 0);
    state.set(Field::SplitsFrom, 1, 0);
    state.set(Field::EstateSettled, 1, EstateStatus::Transferred as u64);
    state.set(Field::FemaleYoungAdults, 0, 5);
    state.set(Field::FemaleYoungAdults, 1, 0);
    let rows = state.actors.len();
    let world = World::new(
        &device,
        Opening {
            config: Configured::new(&device, &scenario, &state),
            capacity: rows,
            balances: Vec::new(),
            scenario,
            state: state.clone(),
        },
    )?;
    let owner = PendingRecord {
        actor: 0,
        request: RequestWord::household(HouseholdSplit::SeparateOwner),
        birth: BirthCode::default(),
    };
    let day = world.play();
    day.hand_over::<Petitions>(PendingRecord::listed(&device, &[owner], rows));
    let assigned = super::owners::rehouse(&day);
    let changes = PendingRecord::read(&device, &assigned)?;
    assert_eq!(changes.len(), 1);
    assert_eq!(changes[0].actor, 1);
    assert!(changes[0].request.is(RequestKind::Rehouse));
    assert_eq!(changes[0].request.decode(), Request::Part(0));
    day.run(move_people);
    world.check()?;
    state.values = world.ledger(Version::Live)?;
    for (field, amounts) in [
        (Field::Cash, [400, 100]),
        (Field::Bread, [4_000_000_000, 1_000_000_000]),
        (Field::IncomeForecast, [4_800_000_000, 1_200_000_000]),
        (Field::LivingMembers, [9, 1]),
        (Field::YoungAdults, [9, 1]),
        (Field::FemaleYoungAdults, [4, 1]),
        (Field::InvestmentGood, [0, 1]),
    ] {
        assert_eq!(
            [0, 1].map(|row| state.get(field, row)),
            amounts,
            "{field:?}"
        );
    }
    assert_eq!(
        state.get(Field::ParentHousehold, 1),
        state.actors.at(0).identity.0
    );
    assert_eq!(world.metadata.actors.len(), rows);
    let employment = crews::history(&world, Version::Live)?;
    assert_eq!(&employment[CREW_WORDS..][..2], &[employer, 1]);
    Ok(())
}

#[test]
fn full_wallets_preserve_different_food_stocks_at_the_same_savings_on_gpu() -> Result<()> {
    let device = device(64)?;
    let scenario = Scenario::for_people(
        2_000,
        Detail::from(GroupTarget::at_least_one(50)),
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let mut state = scenario.initial()?;
    prepare(&mut state, 0, Hungry::Broke, Parting::Poorest, 1);
    state.set(Field::SplitsFrom, 1, 0);
    state.set(Field::JoinsGroup, 0, 2);
    for (row, roots) in [[10u32, 20, 30, 50], [10, 21, 40, 60]]
        .into_iter()
        .enumerate()
    {
        let total = roots.into_iter().map(|n| u64::from(n * n)).sum();
        for (field, amount) in [
            (Field::LivingMembers, 4),
            (Field::YoungAdults, 4),
            (Field::EligibleWorkers, 4),
            (Field::PartingWorkers, 0),
            (Field::Cash, total),
            (Field::Bread, row as u64 * 10),
            (Field::Coal, 0),
            (Field::Wood, 0),
            (Field::IncomeForecast, 0),
            (Field::RentArrears, 0),
        ] {
            state.set(field, row, amount);
        }
        state.crews[row * CREW_WORDS..][..CREW_WORDS].fill(0);
        let words = &mut state.purses[row * PURSE_WORDS..][..PURSE_WORDS];
        words.fill(0);
        for (index, root) in roots.into_iter().enumerate() {
            words[1 + index * 4..][..4].copy_from_slice(&[1, root * root, 0, root << 16]);
            words[CASH_WORDS + (index + 1) * BAND_WORDS] = 1;
        }
        words[CASH_WORDS + BAND_WORDS + 2] = row as u32 * 10;
    }
    let world = World::new(
        &device,
        Opening {
            config: Configured::new(&device, &scenario, &state),
            capacity: state.actors.len(),
            balances: Vec::new(),
            scenario,
            state,
        },
    )?;
    world.play().run(move_people);
    world.check()?;
    let saved = purses::history(&world, Version::Live)?;
    let joined = &saved[PURSE_WORDS..2 * PURSE_WORDS];
    assert_eq!([joined[1], joined[5], joined[9]], [1, 1, 2]);
    assert_eq!([joined[2], joined[6], joined[10]], [100, 100, 841]);
    let mut reserves = [1, 2].map(|rank| joined[CASH_WORDS + rank * BAND_WORDS + 2]);
    reserves.sort();
    assert_eq!(reserves, [0, 10]);
    Ok(())
}
