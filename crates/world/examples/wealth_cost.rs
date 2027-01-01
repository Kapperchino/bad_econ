use anyhow::Result;
use bad_econ_core::model::prelude::*;
use bad_econ_core::{
    Device,
    gpu::random::mix,
    storage::words::{narrowed, native, quotient, ticks},
};
use bad_econ_core::{
    Ticks,
    groups::{Layer, Ranks, Spread},
    model,
    system::SystemInstance,
    table,
    table::{At, ColumnMarker, Extents, Mirror, Ref, Table, TableName},
    world::{Store, TableStore, Version, World},
};
use bad_econ_domain::{Economy, Experiment, Good, GroupTarget, Scenario};
use bad_econ_world::{
    kinds::good_word,
    purses::{HOUSEHOLD_CASH, PurchaseDraw, SavingsPlan, SavingsPurchase, Wallets, purse_plot},
    tables::{Actor, ActorRow, Band, Purse, PurseRow, Purses, Rank, actor, purse},
};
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

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum Membership {
    Aligned,
    Shifted,
}

#[calculation]
fn populate(wallet: &mut PurseRow, #[fixed] membership: Membership) {
    let seed = mix(wallet.id().row());
    wallet.broke = 0u32;
    let empty = At::<Band>::new(0);
    wallet.people[empty] = 0u32;
    wallet.bread[empty] = ticks(0, 0);
    wallet.coal[empty] = ticks(0, 0);
    wallet.working[empty] = 0u32;
    wallet.income[empty] = ticks(0, 0);
    for rank in 0..const { Rank::ALL } {
        let at = At::<Rank>::new(rank);
        let minimum = match const { membership } {
            Membership::Aligned => 1u32,
            Membership::Shifted => 2u32,
        };
        let money = band(seed, rank, minimum);
        wallet.members[at] = money.members;
        wallet.amount[at] = narrowed(money.amount);
        wallet.height[at] = money.height;
        let band = At::<Band>::new(rank + 1);
        let people = match const { membership } {
            Membership::Aligned => money.members,
            Membership::Shifted => {
                money.members + select(rank == 2, 1, 0) - select(rank == 3, 1, 0)
            }
        };
        wallet.people[band] = people;
        wallet.working[band] = people / 2;
        wallet.bread[band] = ticks(people * 3, 0);
        wallet.coal[band] = ticks(people, 0);
        wallet.income[band] = ticks(people * 1_000_000, 0);
    }
}

#[model]
fn prepare(wallet: &mut Purse) {
    populate(&mut wallet, const { Membership::Aligned });
}

#[model]
fn shift_membership(wallet: &mut Purse) {
    populate(&mut wallet, const { Membership::Shifted });
}

#[model]
fn realign(household: &Actor, wallets: Wallets) {
    let fortune = wallets.look(&household.view());
    wallets.close(&fortune);
}

#[calculation]
fn purchase(row: u32) -> SavingsPurchase {
    let seed = mix(row);
    SavingsPurchase {
        plan: SavingsPlan {
            stock: ticks(1000, 0),
            target: ticks(800, 0),
            goal: ticks(2000, 0),
        },
        good: good_word(Good::Clothes),
        units: 1 + seed % 535,
        price: (1 + seed % 125) as u64,
        draw: 452312,
    }
}

#[model]
fn delivery(wallet: &Sample, wallets: Wallets) {
    let row = wallet.id().row();
    let order = purchase(row);
    wallets.spend_drawn(
        row,
        &order.plan,
        order.good,
        order.units,
        order.price,
        PurchaseDraw {
            savings: order.draw,
            spending: 313423,
        },
    );
}

#[model]
fn tiled_delivery(wallet: &Sample, wallets: Wallets, bands: Ranks<Band>) {
    let row = wallet.id().row();
    let order = purchase(row);
    wallets.try_spend_together(row, &order, &bands);
}

fn compare_wallets(world: &World, device: &Device) -> Result<()> {
    let reset = world.instance(prepare);
    let scalar = world.instance(delivery);
    let tiled = world.instance(tiled_delivery);
    let run = |system: &SystemInstance| -> Result<f64> {
        world.launch(std::slice::from_ref(&reset));
        device.sync()?;
        let start = Instant::now();
        world.launch(std::slice::from_ref(system));
        device.sync()?;
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        world.check()?;
        Ok(ms)
    };
    run(&scalar)?;
    let expected = Mirror::from(world.read::<Purse>()?);
    run(&tiled)?;
    let actual = Mirror::from(world.read::<Purse>()?);
    assert!(expected.words == actual.words);
    println!("Matched all {} wallet words.", actual.words.len());
    const PAIRS: usize = 20;
    let systems = [scalar, tiled];
    let mut samples = systems.each_ref().map(|_| Vec::with_capacity(PAIRS));
    for pass in 0..PAIRS {
        for index in [pass % 2, 1 - pass % 2] {
            samples[index].push(run(&systems[index])?);
        }
    }
    for (system, mut times) in systems.iter().zip(samples) {
        println!("{} samples {times:?}", system.spec.name);
        times.sort_by(f64::total_cmp);
        let median = (times[PAIRS / 2 - 1] + times[PAIRS / 2]) / 2.0;
        println!("{} median {median:.3} ms", system.spec.name);
    }
    Ok(())
}

#[model]
fn balance(wallet: &mut Sample, purses: Purses) {
    let purse = purses.at(Ref::<Purse>::new(wallet.id().row()));
    let mut members = 0u32;
    let mut amount = 0u64;
    for rank in 0..const { Rank::ALL + 1 } {
        let band = At::<Band>::new(rank);
        members += purse.people(band);
        amount += native(purse.bread(band))
            + native(purse.income(band))
            + native(purse.coal(band))
            + native(purse.wood(band));
    }
    wallet.delivered_members = members;
    wallet.holdings = narrowed(amount);
}

#[calculation]
fn band(seed: u32, rank: u32, minimum: u32) -> Layer {
    let people = minimum + (mix(seed + rank) & 255);
    Layer {
        members: people,
        amount: ((people * (rank + 1) * 48) as u64),
        height: 262_144 + rank * 131_072,
    }
}

#[model]
fn allocate_bands(wallet: &mut Sample) {
    let seed = mix(wallet.id().row());
    let mut amount = 0u64;
    let mut members = 0u32;
    for rank in 0..const { Rank::ALL } {
        let money = band(seed, rank, 1u32);
        let rich = money
            .part(
                (seed % 400 + 1) as u64,
                mix(seed + rank),
                const { HOUSEHOLD_CASH.shape },
            )
            .richer;
        amount += rich.amount;
        members += rich.members;
    }
    wallet.buyers = members;
    wallet.purchasing_power = narrowed(amount);
}

#[model]
fn count_buyers(wallet: &mut Sample) {
    let seed = mix(wallet.id().row());
    let price = (seed % 400 + 1) as u64;
    let mut members = 0u32;
    for rank in 0..const { Rank::ALL } {
        members += band(seed, rank, 1u32).reaching(
            price,
            mix(seed + rank),
            const { HOUSEHOLD_CASH.shape },
        );
    }
    wallet.reached = members;
}

#[model]
fn make_change(wallet: &mut Sample) {
    let seed = mix(wallet.id().row());
    let mut cash = Spread::empty(const { HOUSEHOLD_CASH });
    for rank in 0..const { Rank::ALL } {
        cash.restore(&band(seed, rank, 1u32));
    }
    let price = (seed % 200 + 1) as u64;
    let held = cash.amount();
    let cost = quotient(held, price + 1) * price;
    wallet.cash = narrowed(held);
    wallet.cost = narrowed(cost);
    wallet.members = cash.members();
    cash.spend(cost, price, seed);
    wallet.change = narrowed(cash.amount());
    wallet.paid_members = cash.members();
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
    let mut schema = Actor::schema();
    schema.parts.clear();
    schema
        .columns
        .retain(|column| matches!(column.id, actor::cash::ID | actor::living_members::ID));
    let actors = TableStore::new(&device, schema.into(), &Extents::assumed(), ROWS);
    let mut world = World::holding(
        &device,
        [TableStore::cleared::<Sample>(&device, ROWS), actors],
    );
    world.keep(Store::laid(
        &device,
        Purse::NAME,
        [purse_plot(&scenario, ROWS)],
    ));
    if std::env::args().nth(2).as_deref() == Some("--compare-wallets") {
        compare_wallets(&world, &device)?;
    }
    let systems = [
        world.instance(allocate_bands),
        world.instance(count_buyers),
        world.instance(make_change),
        world.instance(prepare),
        world.instance(delivery),
        world.instance(balance),
        world.instance(shift_membership),
        world.instance(realign),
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
    let observations = systems
        .iter()
        .zip(&samples)
        .map(|(system, elapsed)| bad_econ_diagnostics::Throughput {
            device: &device.name,
            workgroup: device.workgroup(),
            workload: system.spec.name,
            rows: ROWS,
            milliseconds: elapsed,
        })
        .collect::<Vec<_>>();
    bad_econ_diagnostics::Database::default()
        .record(bad_econ_diagnostics::Report::Throughput, &observations)?;
    for (system, mut times) in systems.iter().zip(samples) {
        times.sort_by(f64::total_cmp);
        println!("{} median {:.3} ms", system.spec.name, times[SAMPLES / 2]);
    }
    let wallets = world.read::<Sample>()?;
    let aligned = world
        .read_columns(
            Version::Live,
            &[purse::people::ID, purse::members::ID, purse::bread::ID],
        )?
        .table::<Purse>();
    for row in 0..ROWS {
        for slot in 0..Rank::ALL as usize {
            let people = aligned.members(row, slot);
            assert_eq!(aligned.people(row, slot + 1), people);
            assert_eq!(aligned.bread(row, slot + 1), u64::from(people) * 3);
        }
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
