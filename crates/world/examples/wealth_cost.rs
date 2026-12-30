use anyhow::Result;
use bad_econ_compute::{
    Device,
    gpu::random::mix,
    storage::words::{narrowed, native, quotient, ticks},
};
use bad_econ_core::{
    Ticks,
    groups::{Layer, Spread},
    system, table,
    table::{At, Ref, TableName},
    world::{Store, TableStore, World},
};
use bad_econ_domain::{Economy, Experiment, Good, GroupTarget, Scenario};
use bad_econ_world::{
    kinds::good_word,
    purses::{HOUSEHOLD_CASH, PurchaseDraw, SavingsPlan, Wallets, purse_plot},
    tables::{Band, Purse, PurseRow, Purses, Rank},
};
use cubecl::prelude::*;
use std::time::Instant;

const ROWS: usize = 1_000_000;
const SAMPLES: usize = 7;

#[table]
pub struct Sample {
    buyers: u32,
    reached: u32,
    purchasing_power: Ticks,
    members: u32,
    cash: Ticks,
    cost: Ticks,
    change: Ticks,
    paid_members: u32,
    delivered_members: u32,
    holdings: Ticks,
}

#[system(over = Purse)]
fn prepare(mut wallet: PurseRow) {
    let seed = mix(wallet.id().row());
    wallet.set_broke(0u32);
    let empty = At::<Band>::new(0);
    wallet.set_people(empty, 0u32);
    wallet.set_bread(empty, ticks(0, 0));
    wallet.set_coal(empty, ticks(0, 0));
    wallet.set_working(empty, 0u32);
    wallet.set_income(empty, ticks(0, 0));
    for rank in 0..comptime!(Rank::ALL) {
        let at = At::<Rank>::new(rank);
        let money = band(seed, rank);
        let people = money.members;
        wallet.set_members(at, people);
        wallet.set_amount(at, narrowed(money.amount));
        wallet.set_height(at, money.height);
        let band = At::<Band>::new(rank + 1);
        wallet.set_people(band, people);
        wallet.set_working(band, people / 2);
        wallet.set_bread(band, ticks(people * 3, 0));
        wallet.set_coal(band, ticks(people, 0));
        wallet.set_income(band, ticks(people * 1_000_000, 0));
    }
}

#[system(over = Sample)]
fn delivery(wallet: SampleRow, wallets: Wallets) {
    let row = wallet.id().row();
    let plan = SavingsPlan {
        stock: ticks(1000, 0),
        target: ticks(800, 0),
        goal: ticks(2000, 0),
    };
    let seed = mix(row);
    wallets.spend_drawn(
        row,
        &plan,
        good_word(Good::Clothes),
        1 + seed % 535,
        u64::cast_from(1 + seed % 125),
        PurchaseDraw {
            savings: 452312,
            spending: 313423,
        },
    );
}

#[system(over = Sample)]
fn balance(mut wallet: SampleRow, purses: Purses) {
    let purse = purses.at(Ref::<Purse>::new(wallet.id().row()));
    let mut members = 0u32;
    let mut amount = 0u64;
    for rank in 0..comptime!(Rank::ALL + 1) {
        let band = At::<Band>::new(rank);
        members += purse.people(band);
        amount += native(purse.bread(band))
            + native(purse.income(band))
            + native(purse.coal(band))
            + native(purse.wood(band));
    }
    wallet.set_delivered_members(members);
    wallet.set_holdings(narrowed(amount));
}

#[cube]
fn band(seed: u32, rank: u32) -> Layer {
    let people = 1 + (mix(seed + rank) & 255);
    Layer {
        members: people,
        amount: u64::cast_from(people * (rank + 1) * 48),
        height: 262_144 + rank * 131_072,
    }
}

#[system(over = Sample)]
fn allocate_bands(mut wallet: SampleRow) {
    let seed = mix(wallet.id().row());
    let mut amount = 0u64;
    let mut members = 0u32;
    for rank in 0..comptime!(Rank::ALL) {
        let money = band(seed, rank);
        let rich = money
            .part(
                u64::cast_from(seed % 400 + 1),
                mix(seed + rank),
                comptime!(HOUSEHOLD_CASH.shape),
            )
            .richer;
        amount += rich.amount;
        members += rich.members;
    }
    wallet.set_buyers(members);
    wallet.set_purchasing_power(narrowed(amount));
}

#[system(over = Sample)]
fn count_buyers(mut wallet: SampleRow) {
    let seed = mix(wallet.id().row());
    let price = u64::cast_from(seed % 400 + 1);
    let mut members = 0u32;
    for rank in 0..comptime!(Rank::ALL) {
        members +=
            band(seed, rank).reaching(price, mix(seed + rank), comptime!(HOUSEHOLD_CASH.shape));
    }
    wallet.set_reached(members);
}

#[system(over = Sample)]
fn make_change(mut wallet: SampleRow) {
    let seed = mix(wallet.id().row());
    let mut cash = Spread::empty(comptime!(HOUSEHOLD_CASH));
    for rank in 0..comptime!(Rank::ALL) {
        cash.restore(&band(seed, rank));
    }
    let price = u64::cast_from(seed % 200 + 1);
    let held = cash.amount();
    let cost = quotient(held, price + 1) * price;
    wallet.set_cash(narrowed(held));
    wallet.set_cost(narrowed(cost));
    wallet.set_members(cash.members());
    cash.spend(cost, price, seed);
    wallet.set_change(narrowed(cash.amount()));
    wallet.set_paid_members(cash.members());
}

fn main() -> Result<()> {
    let width = std::env::args()
        .nth(1)
        .map(|arg| arg.parse())
        .transpose()?
        .unwrap_or(64);
    let device = Device::headless(width)?;
    println!(
        "{} · {ROWS} rows · workgroup {width} · {SAMPLES} samples",
        device.name
    );
    let scenario = Scenario::for_people(
        128_000,
        GroupTarget::at_least_one(1_000),
        Economy::Industrial,
        42,
        Experiment::Baseline,
    )?;
    let mut world = World::holding(&device, [TableStore::cleared::<Sample>(&device, ROWS)]);
    world.keep(Store::laid(
        &device,
        Purse::NAME,
        [purse_plot(&scenario, ROWS)],
    ));
    let systems = [
        world.instance(allocate_bands),
        world.instance(count_buyers),
        world.instance(make_change),
        world.instance(prepare),
        world.instance(delivery),
        world.instance(balance),
    ];
    for system in &systems {
        world.launch(std::slice::from_ref(system));
        world.check()?;
    }
    let mut samples = systems.each_ref().map(|_| [0.0; SAMPLES]);
    for pass in 0..SAMPLES {
        for (index, system) in systems.iter().enumerate() {
            device.sync()?;
            let start = Instant::now();
            world.launch(std::slice::from_ref(system));
            device.sync()?;
            samples[index][pass] = start.elapsed().as_secs_f64() * 1000.0;
            world.check()?;
        }
    }
    for (system, mut times) in systems.iter().zip(samples) {
        times.sort_by(f64::total_cmp);
        println!("{} median {:.3} ms", system.spec.name, times[SAMPLES / 2]);
    }
    let wallets = world.read::<Sample>()?;
    for row in 0..ROWS {
        let members = wallets.members(row);
        let cash = wallets.cash(row);
        assert!(members > 0);
        assert_eq!(wallets.reached(row), wallets.buyers(row));
        assert!(wallets.buyers(row) <= members);
        assert!(wallets.purchasing_power(row) <= cash);
        assert_eq!(wallets.paid_members(row), members);
        assert_eq!(wallets.change(row) + wallets.cost(row), cash);
        assert_eq!(wallets.delivered_members(row), members);
        assert_eq!(wallets.holdings(row), u64::from(members) * 1_000_004);
    }
    println!("Verified all {ROWS} rows.");
    Ok(())
}
