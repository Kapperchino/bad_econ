use super::exchange::AccountMap;
use crate::{
    Ticks, bundle,
    fault::{DoubleClaim, FaultId, Faults},
    list::{Invoices, List, Listed, Listing},
    operator::Trade,
    proven, record,
    system::{RowId, StandIns, SystemParam, Unit},
    table::{Cells, CellsExpand, ColumnMarker, Link, LinksTo, Ref, TableInput, TableName, Unique},
    tally::{Post, Sums, Tally},
};
use bad_econ_compute::kernel::prelude::*;
use bad_econ_compute::storage::{
    flags::{FaultFlags, KernelFaults},
    layout::{HIGH_WORD, LOW_WORD},
    words::{ticks, zero},
};
use std::marker::PhantomData;

#[bundle]
pub struct Progress {
    state: crate::fault::FaultWords,
}

pub struct SettlementReport {
    pub events: usize,
    pub depth: usize,
}

impl Progress {
    pub fn read(world: &crate::world::World) -> anyhow::Result<SettlementReport> {
        use anyhow::Context;
        let control = world.device.read(&world.faults)?;
        world.check_words(&control)?;
        Ok(SettlementReport {
            events: *control
                .get(world.fault_kinds.completed_word())
                .context("missing settlement count")? as usize,
            depth: control[world.fault_kinds.progress_word()] as usize,
        })
    }
}

#[device_fn]
impl Progress {
    pub fn report(&mut self, events: u32, depth: u32) {
        let completed = comptime!(self.state.completed);
        let frontier = comptime!(self.state.progress);
        self.state.words[completed] += events;
        self.state.words[frontier] = max(self.state.words[frontier], depth);
    }
}

pub trait Exchange: List<Row = Invoice> {
    type Source: List<Row = Trade>;
    type Seller: TableName;
    type Account: TableName;
}

#[record]
pub struct Invoice {
    pub claim: u32,
    pub offer: u32,
    pub units: u32,
    pub price: u32,
    pub used: u32,
    pub orders: u32,
}

#[derive(KernelType)]
pub struct Value {
    pub quantity: Ticks,
    pub amount: Ticks,
}

#[proven(result.quantity == units, result.amount == result.quantity * price)]
fn value(units: u32, price: u32) -> Value {
    let quantity = widen(units);
    let amount = product(units, price);
    Value { quantity, amount }
}

#[derive(KernelType)]
struct Posting {
    quantity: Ticks,
    charge: Ticks,
    proceeds: Ticks,
}

#[proven(
    result.quantity == bought + units,
    result.charge == paid + result.proceeds,
    result.proceeds == units * price
)]
fn posting(
    bought: Ticks,
    paid: Ticks,
    units: u32,
    price: u32,
    faults: &mut KernelFaults,
) -> Posting {
    let count = widen(units);
    let proceeds = product(units, price);
    let quantity = accumulate(bought, count, faults);
    let charge = accumulate(paid, proceeds, faults);
    Posting {
        quantity,
        charge,
        proceeds,
    }
}

#[device_fn]
impl Invoice {
    pub fn value(&self) -> Value {
        value(self.units, self.price)
    }

    pub fn trade(&self) -> Trade {
        Trade {
            claim: self.claim,
            offer: self.offer,
            amount: ticks(self.units, 0),
        }
    }
}

#[derive(KernelType)]
pub struct Order<E: Exchange> {
    valid: bool,
    buyer: u32,
    seller: u32,
    units: u32,
    #[fixed]
    market: PhantomData<E>,
}

#[device_fn]
impl<E: Exchange> Order<E> {
    pub fn buyer(&self) -> u32 {
        self.buyer
    }

    pub fn seller(&self) -> u32 {
        self.seller
    }

    pub fn units(&self) -> u32 {
        self.units
    }

    pub fn exclude_self_delivery(&mut self) {
        self.units = select(self.buyer == self.seller, 0u32, self.units);
    }
}

#[bundle]
pub struct Matched<E: Exchange> {
    id: RowId,
    trades: Listed<E::Source>,
    map: AccountMap,
}

struct Owners<C>(PhantomData<C>);

impl<C: ColumnMarker<Value: LinksTo<Target: TableName>>> Tally for Owners<C> {
    type By = <C::Value as LinksTo>::Target;
}

#[derive(KernelType)]
pub struct Directory<C: 'static> {
    cells: Cells,
    owners: Post<Owners<C>>,
    faults: Faults,
}

impl<C: ColumnMarker<Value: LinksTo<Target: TableName>>> SystemParam for Directory<C> {
    fn tallies() -> Vec<bad_econ_compute::system::TallyUse> {
        Post::<Owners<C>>::tallies()
    }

    fn tables() -> Vec<&'static str> {
        vec![C::Table::NAME]
    }

    fn stand_ins() -> StandIns {
        TableInput::stand_ins::<C::Table>().joined(Post::<Owners<C>>::stand_ins())
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        DirectoryExpand {
            cells: CellsExpand::every::<C::Table>(unit),
            owners: Post::<Owners<C>>::fetch(unit),
            faults: Faults::of(unit),
        }
    }
}

#[device_fn]
impl<E: Exchange> Matched<E> {
    fn claim(&self) -> u32 {
        self.trades.at(self.id.row).claim
    }

    pub fn direct(&self, control: &mut [u32]) -> Order<E> {
        self.order(self.map.first_buyer + self.claim(), control)
    }

    pub fn through<C: ColumnMarker<Value = Unique<E::Account>>>(
        &self,
        directory: &Directory<C>,
        control: &mut [u32],
    ) -> Order<E> {
        let account = directory
            .cells
            .at_row(self.claim())
            .get::<Link<E::Account>>(comptime!(C::ID), 0u32);
        let buyer = select(
            account.is_some(),
            account.target().row(),
            comptime!(u32::MAX),
        );
        let order = self.order(buyer, control);
        if order.valid && self.trades.trades().leads(self.id.row) {
            let mut faults = directory.faults.clone();
            faults.raise(
                comptime!(FaultId::of::<DoubleClaim>()),
                !directory.owners.reserve(buyer),
            );
        }
        order
    }

    fn order(&self, buyer: u32, control: &mut [u32]) -> Order<E> {
        let row = self.id.row;
        let trade = self.trades.at(row);
        let previous = self.trades.at(max(row, 1) - 1).claim;
        let mapped = previous <= trade.claim
            && trade.claim < self.map.buyers
            && trade.offer < self.map.sellers
            && buyer < self.map.accounts;
        let fits = trade.amount.extract(HIGH_WORD) == 0;
        if !mapped {
            KernelFaults::new(comptime!(FaultFlags::INVALID_COORDINATE)).record(control);
        }
        if !fits {
            KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)).record(control);
        }
        let valid = mapped && fits;
        Order::<E> {
            valid,
            buyer: select(valid, buyer, 0u32),
            seller: select(valid, self.map.first_seller + trade.offer, 0u32),
            units: select(valid, trade.amount.extract(LOW_WORD), 0u32),
            market: comptime!(PhantomData),
        }
    }
}

struct Volume<E>(PhantomData<E>);
struct Proceeds<E>(PhantomData<E>);
struct Orders<E>(PhantomData<E>);

impl<E: Exchange> Tally for Volume<E> {
    type By = E::Seller;
}

impl<E: Exchange> Tally for Proceeds<E> {
    type By = E::Seller;
}

impl<E: Exchange> Tally for Orders<E> {
    type By = E::Seller;
}

#[bundle(port)]
pub struct Issuer<E: Exchange> {
    invoices: Listing<E>,
}

#[device_fn]
impl<E: Exchange> Issuer<E> {
    pub fn issue(
        &mut self,
        order: Order<E>,
        price: u32,
        used: u32,
        orders: u32,
        control: &mut [u32],
    ) {
        if used > order.units {
            KernelFaults::new(comptime!(FaultFlags::UNSETTLED_COMMITMENTS)).record(control);
        }
        let ticket = Invoice {
            claim: select(order.valid, order.buyer, comptime!(u32::MAX)),
            offer: order.seller,
            units: order.units,
            price,
            used,
            orders,
        };
        self.invoices.list(ticket);
    }
}

#[derive(KernelType)]
pub struct Sale<A: 'static> {
    seller: Unique<A>,
    units: u32,
    used: u32,
    amount: Ticks,
    orders: u32,
}

#[device_fn]
impl<A: 'static> Sale<A> {
    pub fn seller(&self) -> Unique<A> {
        self.seller
    }

    pub fn units(&self) -> u32 {
        self.units
    }

    pub fn used(&self) -> u32 {
        self.used
    }

    pub fn amount(&self) -> Ticks {
        self.amount
    }

    pub fn orders(&self) -> u32 {
        self.orders
    }
}

#[bundle(port)]
pub struct Receipts<E: Exchange> {
    id: RowId,
    map: AccountMap,
    volume: Sums<Volume<E>>,
    proceeds: Sums<Proceeds<E>>,
    orders: Sums<Orders<E>>,
}

#[device_fn]
impl<E: Exchange> Receipts<E> {
    pub fn collect(&self) -> Sale<E::Account> {
        let row = self.id.row;
        Sale::<E::Account> {
            seller: Unique::<E::Account>::assume(Ref::new(self.map.first_seller + row)),
            units: self.volume.first(row),
            used: self.volume.second(row),
            amount: self.proceeds.amount(row),
            orders: self.orders.first(row),
        }
    }
}

#[derive(KernelType)]
pub struct BuyerRun<A: 'static> {
    invoices: Invoices,
    start: u32,
    end: u32,
    buyer: u32,
    shop: u32,
    price: u32,
    quantity: Ticks,
    amount: Ticks,
    #[fixed]
    account: PhantomData<A>,
}

#[device_fn]
impl<A: TableName> BuyerRun<A> {
    pub fn leads(&self) -> bool {
        self.start < self.end
    }

    pub fn account(&self) -> Unique<A> {
        Unique::<A>::assume(Ref::new(self.buyer))
    }

    pub fn start(&self) -> u32 {
        self.start
    }

    pub fn end(&self) -> u32 {
        self.end
    }

    pub fn shop(&self) -> u32 {
        self.shop
    }

    pub fn price(&self) -> u32 {
        self.price
    }

    pub fn quantity(&self) -> Ticks {
        self.quantity
    }

    pub fn amount(&self) -> Ticks {
        self.amount
    }

    pub fn at(&self, row: u32) -> Invoice {
        self.invoices.at(row)
    }
}

#[bundle(port)]
pub struct Invoiced<E: Exchange> {
    id: RowId,
    bills: Listed<E>,
    map: AccountMap,
    volume: Post<Volume<E>>,
    proceeds: Post<Proceeds<E>>,
    orders: Post<Orders<E>>,
}

#[device_fn]
impl<E: Exchange> Invoiced<E> {
    pub fn collect(&self, control: &mut [u32]) -> BuyerRun<E::Account> {
        let invoices = self.bills.invoices();
        let start = self.id.row;
        let mut end = start;
        let mut buyer = comptime!(u32::MAX).runtime();
        let mut shop = 0u32;
        let mut price = 0u32;
        let mut quantity = zero();
        let mut amount = zero();
        let mut faults = KernelFaults::none();
        if invoices.leads(start) {
            buyer = invoices.at(start).claim;
            while invoices.holds(end, buyer) {
                let ticket = invoices.at(end);
                let entry = posting(quantity, amount, ticket.units, ticket.price, &mut faults);
                let seller = ticket.offer - self.map.first_seller;
                self.volume
                    .post_checked(seller, ticket.units, ticket.used, control);
                self.proceeds
                    .post_checked_amount(seller, entry.proceeds, control);
                self.orders.post_checked(seller, ticket.orders, 0, control);
                shop = ticket.offer;
                price = ticket.price;
                quantity = entry.quantity;
                amount = entry.charge;
                end += 1;
            }
            faults.record(control);
        }
        BuyerRun::<E::Account> {
            invoices,
            start,
            end: select(faults.is_empty(), end, start),
            buyer,
            shop,
            price,
            quantity,
            amount,
            account: comptime!(PhantomData),
        }
    }
}
