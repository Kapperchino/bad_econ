use crate::{
    fault::{
        ArithmeticOverflow, DanglingReference, DoubleClaim, FaultId, FaultKinds,
        FaultWords as Control,
    },
    list::{List, Listing},
    operator::{Purchases, Trade},
    play::Play,
    settlement::{
        Desk, Directory, Exchange, Invoice, Invoiced, Issued, Issuer, Matched, Paid, Receipts,
        Service,
    },
    system,
    system::RowId,
    table,
    table::Unique,
    world::{Hosting, TableStore, World},
};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    storage::{
        flags::{CONTROL_WORDS, FAULT_WORD},
        words::Ticks,
    },
    testing::device,
};
use cubecl::prelude::*;

#[table]
pub struct Line {
    units: Ticks,
}

#[table]
pub struct Dealer {
    account: Unique<Account>,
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

struct Trades;

impl List for Trades {
    type Row = Trade;
}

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
fn issue(id: RowId, matched: Matched<Bills>, mut outbox: Issuer<Bills>, mut control: Control) {
    let order = matched.direct(&mut control.words);
    outbox.issue(order, u32::MAX - id.row, 0, 1, &mut control.words);
}

#[system(over = Listed<Trades>)]
fn issue_through(
    matched: Matched<Bills>,
    dealers: Directory<dealer::account>,
    mut outbox: Issuer<Bills>,
    mut control: Control,
) {
    let order = matched.through(&dealers, &mut control.words);
    outbox.issue(order, 3, 0, 1, &mut control.words);
}

#[system(over = Listed<Bills>)]
#[transition(Issued<Bills> -> Paid<Bills>)]
fn pay(bills: Invoiced<Bills>, accounts: Accounts, mut control: Control) {
    let group = bills.collect(&mut control.words);
    if group.leads() {
        let mut account = accounts.claim(group.account());
        account.set_bought(group.quantity());
        account.set_paid(group.amount());
    }
}

#[system(over = Account)]
fn receive(mut account: AccountRow, receipts: Receipts<Bills>) {
    let sale = receipts.collect();
    account.set_sold(sale.units());
    account.set_earned(sale.amount());
    account.set_orders(sale.orders());
}

#[system(over = Listed<Bills>)]
#[transition(batch Issued<Bills> -> Paid<Bills>)]
fn pay_shared(bills: Invoiced<Bills>, accounts: Accounts, mut control: Control) {
    let group = bills.collect(&mut control.words);
    if group.leads() {
        let mut account = accounts.claim(group.account());
        account.set_bought(group.quantity());
        account.set_paid(group.amount());
    }
}

fn settle(desks: Vec<Desk<'_, '_, ()>>) -> Result<()> {
    issue()
        .pair(receive())
        .settle(desks, || Ok(()), |group| pay_shared(group.days), |_| pay())
}

fn post(device: &Device, day: &Play<'_>) -> Result<()> {
    day.run(list_trades);
    let purchases = (0..5)
        .map(|_| Purchases::fixture(day.list::<Trades>(), ACCOUNTS))
        .collect();
    let mut books = Purchases::sort(device, purchases).into_iter();
    let mut desk = || Desk {
        day,
        trades: books.next().unwrap(),
        first_buyer: 0,
        item: (),
        service: Service::Individual,
    };
    assert!(settle(vec![desk(), desk()]).is_err());
    assert!(
        settle(vec![Desk {
            first_buyer: 1,
            ..desk()
        }])
        .is_err()
    );
    settle(vec![desk()])?;
    assert!(settle(vec![desk()]).is_err());
    Ok(())
}

const ACCOUNTS: usize = 97;

fn market(device: &Device, counts: &[u64]) -> World {
    let world = World::hosted(Hosting {
        device: device.clone(),
        moment: Default::default(),
        extents: Default::default(),
        fault_kinds: FaultKinds::mapped(
            FAULT_WORD,
            [
                FaultId::of::<ArithmeticOverflow>(),
                FaultId::of::<DanglingReference>(),
                FaultId::of::<DoubleClaim>(),
            ],
        ),
        faults: device.tensor(&[0; CONTROL_WORDS]),
    });
    let lines = TableStore::filled::<Line, LineMirror, _>(
        device,
        counts.iter().copied(),
        LineMirror::set_units,
    );
    let accounts = TableStore::cleared::<Account>(device, ACCOUNTS);
    world.beside([lines, accounts])
}

fn transact(counts: &[u64]) -> Result<AccountMirror> {
    let device = device(64)?;
    let world = market(&device, counts);
    post(&device, &world.play())?;
    world.check()?;
    world.download::<Account, AccountMirror>()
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
fn every_shared_market_debits_its_own_accounts_on_gpu() -> Result<()> {
    let device = device(64)?;
    let worlds = [market(&device, &[3, 4]), market(&device, &[7, 11])];
    let days = worlds.iter().map(World::play).collect::<Vec<_>>();
    let purchases = days
        .iter()
        .map(|day| {
            day.run(list_trades);
            Purchases::fixture(day.list::<Trades>(), ACCOUNTS - 1)
        })
        .collect();
    let books = Purchases::sort(&device, purchases);
    let desks = days
        .iter()
        .zip(books)
        .map(|(day, trades)| Desk {
            day,
            trades,
            first_buyer: 1,
            item: (),
            service: Service::Shared,
        })
        .collect();
    settle(desks)?;
    for (world, units) in worlds.iter().zip([7, 18]) {
        world.check()?;
        let balances = world.download::<Account, AccountMirror>()?;
        assert_eq!(balances.bought(0), 0);
        assert_eq!(balances.bought(1), units);
        assert_eq!(balances.paid(1), balances.earned(0) + balances.earned(1));
    }
    Ok(())
}

#[test]
fn an_out_of_range_buyer_raises_a_fault_on_gpu() {
    let result = transact(&vec![1; ACCOUNTS * 4 + 1]);
    assert!(result.is_err_and(|error| error.to_string().contains("DanglingReference")));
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

#[test]
fn a_wide_invoice_cannot_post_its_low_word_on_gpu() -> Result<()> {
    let device = device(64)?;
    let world = market(&device, &[u64::from(u32::MAX) + 8]);
    post(&device, &world.play())?;
    assert!(
        world
            .check()
            .is_err_and(|error| error.to_string().contains("ArithmeticOverflow"))
    );
    let balances = world.download::<Account, AccountMirror>()?;
    assert_eq!(balances.sold(0), 0);
    assert_eq!(balances.earned(0), 0);
    assert_eq!(balances.orders(0), 0);
    assert_eq!(balances.bought(0), 0);
    assert_eq!(balances.paid(0), 0);
    Ok(())
}

#[test]
fn a_buyer_overflow_never_debits_the_wrapped_total_on_gpu() -> Result<()> {
    let device = device(64)?;
    let world = market(&device, &[u64::from(u32::MAX); 2]);
    post(&device, &world.play())?;
    assert!(
        world
            .check()
            .is_err_and(|error| error.to_string().contains("ArithmeticOverflow"))
    );
    let balances = world.download::<Account, AccountMirror>()?;
    assert_eq!(balances.bought(0), 0);
    assert_eq!(balances.paid(0), 0);
    Ok(())
}

fn trade_through(device: &Device, dealers: TableStore) -> Result<World> {
    let world = market(device, &[2; 9]).beside([dealers]);
    {
        let day = world.play();
        day.run(list_trades);
        let purchases = Purchases::fixture(day.list::<Trades>(), 3);
        let trades = Purchases::sort(device, vec![purchases]).pop().unwrap();
        let desk = Desk {
            day: &day,
            trades,
            first_buyer: 0,
            item: (),
            service: Service::Individual,
        };
        issue_through().pair(receive()).settle(
            vec![desk],
            || Ok(()),
            |group| pay_shared(group.days),
            |_| pay(),
        )?;
    }
    Ok(world)
}

#[test]
fn dealer_accounts_follow_matched_keys_on_gpu() -> Result<()> {
    let device = device(64)?;
    let dealers = TableStore::filled::<Dealer, DealerMirror, _>(
        &device,
        [7, 2, 5],
        DealerMirror::set_account,
    );
    let world = trade_through(&device, dealers)?;
    world.check()?;
    let balances = world.read::<Account>()?;
    assert_eq!(balances.paid(7), 24);
    assert_eq!(balances.paid(2), 24);
    assert_eq!(balances.paid(5), 6);
    assert_eq!(balances.paid(0), 0);
    Ok(())
}

#[test]
fn missing_dealers_never_charge_account_zero_on_gpu() -> Result<()> {
    let device = device(64)?;
    let world = trade_through(&device, TableStore::cleared::<Dealer>(&device, 2))?;
    assert!(
        world
            .check()
            .is_err_and(|error| error.to_string().contains("DanglingReference"))
    );
    let balances = world.read::<Account>()?;
    assert_eq!(balances.paid(0), 0);
    assert_eq!(balances.earned(0), 0);
    Ok(())
}

#[test]
fn separated_dealer_claims_cannot_overwrite_one_buyer_on_gpu() -> Result<()> {
    let device = device(64)?;
    let dealers = TableStore::filled::<Dealer, DealerMirror, _>(
        &device,
        [7, 2, 7],
        DealerMirror::set_account,
    );
    let world = trade_through(&device, dealers)?;
    assert!(
        world
            .check()
            .is_err_and(|error| error.to_string().contains("DoubleClaim"))
    );
    Ok(())
}
