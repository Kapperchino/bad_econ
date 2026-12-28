use crate::Simulation;
use anyhow::Result;
use bad_econ_compute::testing::device;
use bad_econ_core::{system, table, world::TableStore};
use bad_econ_domain::{Experiment, Field, Good, Scenario, enterprise::EnterpriseModel};
use bad_econ_economy::market::{
    eligibility::Trader,
    pricing::{ProductOrders, sensed_demand},
};
use bad_econ_world::{
    Ticks,
    configuration::EconomyConfig,
    good_word,
    host::Control,
    tables::{Actor, ActorRow, Firms},
};
use cubecl::prelude::*;

#[table]
pub struct Takings {
    ordered: Ticks,
    sold: Ticks,
    stock: Ticks,
    counted: Ticks,
}

#[system(over = Takings)]
fn count_orders(mut takings: TakingsRow, config: EconomyConfig, mut control: Control) {
    let counted = sensed_demand(
        &config,
        takings.ordered(),
        takings.sold(),
        takings.stock(),
        &mut control.words,
    );
    takings.set_counted(counted);
}

#[test]
fn a_merchant_that_ran_short_counts_a_days_share_of_missed_orders_on_gpu() -> Result<()> {
    let scenario = Scenario::industrial(257, 42, Experiment::Baseline)?;
    let simulation = Simulation::new(scenario, device(64)?)?;
    let config = simulation.world.config();
    let days = u64::from(config.coverage + config.ring);
    let cases = [
        (100, 100, 0, 100),
        (100 + 50 * days, 100, 0, 150),
        (50 * days, 0, 0, 50),
        (50 * days, 0, 50 * days, 50 * days),
        (1, 0, 0, 1),
        (0, 0, 0, 0),
    ];
    let takings = TableStore::filled::<Takings, TakingsMirror, _>(
        &simulation.world.device,
        cases,
        |takings, row, (ordered, sold, stock, _)| {
            takings.set_ordered(row, ordered);
            takings.set_sold(row, sold);
            takings.set_stock(row, stock);
        },
    );
    let counting = simulation.world.aside([takings]);
    counting.play().run(count_orders);
    let takings = counting.read::<Takings>()?;
    let counted = (0..cases.len())
        .map(|row| takings.counted(row))
        .collect::<Vec<_>>();
    assert_eq!(counted, cases.map(|(.., counted)| counted));
    Ok(())
}

#[system(over = Actor)]
fn record_wood_orders(
    mut actor: ActorRow,
    firms: Firms,
    config: EconomyConfig,
    mut control: Control,
) {
    if actor.id().row() >= config.first_firm {
        let trader = Trader::new(actor.view(), firms.beside(&actor).view());
        let orders = ProductOrders::of(&config, &trader, good_word(Good::Wood), &mut control.words);
        actor.set_demand(orders.requested);
    }
}

#[test]
fn timber_orders_count_sales_and_the_daily_share_of_a_backlog_on_gpu() -> Result<()> {
    let scenario = Scenario::industrial(257, 42, Experiment::Baseline)?;
    let mut state = scenario.initial()?;
    let mut simulation = Simulation::new(scenario, device(64)?)?;
    let config = simulation.world.config();
    let days = u64::from(config.coverage + config.ring);
    let firms = state.actors.firm_indices().take(3).collect::<Vec<_>>();
    assert_eq!(firms.len(), 3);
    for (case, &firm) in firms.iter().enumerate() {
        state.set_code(firm, EnterpriseModel::Producer);
        state.set(Field::Sales, firm, 10);
        state.set(Field::Unfilled, firm, [5 * days, 5 * days, 0][case]);
        state.set(Field::Wood, firm, [0, 5 * days, 0][case]);
    }
    simulation.world.write_state(&state.values);
    simulation.world.play().run(record_wood_orders);
    simulation.world.check()?;
    let after = simulation.download()?;
    for (case, firm) in firms.into_iter().enumerate() {
        assert_eq!(
            after.get(Field::Demand, firm),
            [15, 10 + 5 * days, 10][case]
        );
        assert_eq!(
            after.get(Field::Unfilled, firm),
            state.get(Field::Unfilled, firm)
        );
    }
    Ok(())
}
