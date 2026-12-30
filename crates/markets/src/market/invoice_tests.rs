use super::posting::Trades;
use crate::configuration::Configured;
use anyhow::Result;
use bad_econ_compute::{storage::words::Ticks, testing::device};
use bad_econ_core::{
    list::{List, Listed, Listing},
    operator::Trade,
    play::Play,
    settlement::{Desk, Exchange, Invoice, Invoiced, Issued, Issuer, Paid, Receipts, Service},
    system,
    system::RowId,
    table,
    world::TableStore,
};
use bad_econ_domain::{Experiment, Scenario};
use bad_econ_world::{
    host::Control,
    world::{Opening, World},
};
use cubecl::prelude::*;

#[table]
pub struct Line {
    units: Ticks,
}

#[table]
pub struct Account {
    bought: Ticks,
    sold: u32,
    paid: Ticks,
    earned: Ticks,
    orders: u32,
}

struct Bills;

impl List for Bills {
    type Row = Invoice;
}

impl Exchange for Bills {
    type Source = Trades;
    type Seller = Account;
    type Account = Account;
}

#[system(over = Line)]
fn list_trades(line: LineRow, mut trades: Listing<Trades>) {
    let row = line.id().row();
    trades.list(Trade {
        claim: row / 4,
        offer: row % 3,
        amount: line.units(),
    });
}

#[system(over = Listed<Trades>)]
fn issue(id: RowId, trades: Listed<Trades>, mut outbox: Issuer<Bills>, mut control: Control) {
    let deal = trades.at(id.row);
    let ticket = Invoice::from_trade(&deal, u32::MAX - id.row, &mut control.words);
    outbox.issue(0, ticket, 0, 1, &mut control.words);
}

#[system(over = Listed<Bills>)]
#[transition(Issued<Bills> -> Paid<Bills>)]
fn pay(bills: Invoiced<Bills>, accounts: Accounts, mut control: Control) {
    let group = bills.collect(&mut control.words);
    if group.leads() {
        let mut account = accounts.claim(group.account());
        account.set_bought(group.quantity);
        account.set_paid(group.amount);
    }
}

#[system(over = Account)]
fn receive(mut account: AccountRow, receipts: Receipts<Bills>) {
    let sale = receipts.collect(0);
    account.set_sold(sale.units);
    account.set_earned(sale.amount);
    account.set_orders(sale.orders);
}

fn settle(desks: &[Desk<'_, '_, ()>]) -> Result<()> {
    issue()
        .pair(receive())
        .settle(desks, || Ok(()), |_| pay(), |_| pay())
}

fn post(day: &Play<'_>) -> Result<()> {
    let desk = || Desk {
        day,
        item: (),
        service: Service::Individual,
    };
    assert!(settle(&[desk(), desk()]).is_err());
    day.run(list_trades);
    settle(&[desk()])?;
    assert!(settle(&[desk()]).is_err());
    Ok(())
}

const ACCOUNTS: usize = 97;

fn transact(counts: &[u64]) -> Result<AccountMirror> {
    let device = device(64)?;
    let scenario = Scenario::baseline(1, 42, Experiment::Baseline)?;
    let state = scenario.initial()?;
    let config = Configured::new(&device, &scenario, &state);
    let world = World::new(
        &device,
        Opening {
            scenario,
            capacity: state.actors.len(),
            state,
            config,
            balances: Vec::new(),
        },
    )?;
    let lines = TableStore::filled::<Line, LineMirror, _>(
        &device,
        counts.iter().copied(),
        LineMirror::set_units,
    );
    let accounts = TableStore::cleared::<Account>(&device, ACCOUNTS);
    let stage = world.beside([lines, accounts.clone()]);
    post(&stage.play())?;
    world.check()?;
    Ok(AccountMirror::from(accounts.download(&device)?))
}

#[test]
fn invoices_conserve_many_to_many_at_distinct_prices_once_on_gpu() -> Result<()> {
    let counts = (0..4 * ACCOUNTS)
        .map(|row| 65_536 + row as u64)
        .collect::<Vec<_>>();
    let balances = transact(&counts)?;
    for at in 0..ACCOUNTS {
        let purchases = counts.iter().enumerate().filter(|(row, _)| row / 4 == at);
        let sales = counts.iter().enumerate().filter(|(row, _)| row % 3 == at);
        let price = |(row, units): (usize, &u64)| *units * u64::from(u32::MAX - row as u32);
        assert_eq!(balances.paid(at), purchases.clone().map(price).sum::<u64>());
        assert_eq!(balances.earned(at), sales.clone().map(price).sum::<u64>());
        assert_eq!(balances.orders(at), sales.clone().count() as u32);
        assert_eq!(balances.bought(at), purchases.map(|(_, n)| *n).sum::<u64>());
        assert_eq!(
            balances.sold(at),
            sales.map(|(_, n)| *n).sum::<u64>() as u32
        );
    }
    Ok(())
}

#[test]
fn invoice_width_and_seller_overflow_raise_faults_on_gpu() -> Result<()> {
    let largest = u64::from(u32::MAX);
    for counts in [vec![largest + 1], vec![largest, 0, 0, 0, 0, 0, largest]] {
        let result = transact(&counts);
        assert!(result.is_err_and(|error| error.to_string().contains("ArithmeticOverflow")));
    }
    Ok(())
}
