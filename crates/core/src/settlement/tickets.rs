use super::exchange::AccountMap;
use crate::{
    Ticks, bundle,
    list::{Invoices, List, Listed, Listing},
    operator::Trade,
    proven, record,
    system::RowId,
    table::{Ref, TableName, Unique},
    tally::{Post, Sums, Tally},
};
use bad_econ_compute::storage::{
    flags::{FaultFlags, KernelFaults},
    layout::{HIGH_WORD, LOW_WORD},
    words::{plus, ticks, zero},
};
use cubecl::prelude::*;
use std::marker::PhantomData;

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
}

#[derive(CubeType)]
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

#[cube]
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

#[derive(CubeType)]
pub struct Order<E: Exchange> {
    buyer: u32,
    seller: u32,
    local: u32,
    units: u32,
    #[cube(comptime)]
    market: PhantomData<E>,
}

#[cube]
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

#[cube]
impl<E: Exchange> Matched<E> {
    pub fn claim(&self) -> u32 {
        self.trades.at(self.id.row).claim
    }

    pub fn direct(&self, control: &mut [u32]) -> Order<E> {
        self.order(self.map.first_buyer + self.claim(), control)
    }

    pub fn through(&self, dealer: Unique<E::Account>, control: &mut [u32]) -> Order<E> {
        self.order(dealer.row(), control)
    }

    fn order(&self, buyer: u32, control: &mut [u32]) -> Order<E> {
        let row = self.id.row;
        let trade = self.trades.at(row);
        let previous = self.trades.at(max(row, 1) - 1).claim;
        if previous > trade.claim
            || trade.claim >= self.map.buyers
            || trade.offer >= self.map.sellers
            || buyer >= self.map.accounts
        {
            KernelFaults::new(comptime!(FaultFlags::INVALID_COORDINATE)).record(control);
        }
        if trade.amount.extract(HIGH_WORD) > 0 {
            KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)).record(control);
        }
        Order::<E> {
            buyer,
            seller: self.map.first_seller + trade.offer,
            local: trade.offer,
            units: trade.amount.extract(LOW_WORD),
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
    volume: Post<Volume<E>>,
    proceeds: Post<Proceeds<E>>,
    orders: Post<Orders<E>>,
}

#[cube]
impl<E: Exchange> Issuer<E> {
    pub fn issue(
        &mut self,
        order: Order<E>,
        price: u32,
        used: u32,
        orders: u32,
        control: &mut [u32],
    ) {
        let local = order.local;
        let ticket = Invoice {
            claim: order.buyer,
            offer: order.seller,
            units: order.units,
            price,
        };
        let value = ticket.value();
        self.volume.post_checked(local, ticket.units, used, control);
        self.proceeds
            .post_checked_amount(local, value.amount, control);
        self.orders.post_checked(local, orders, 0, control);
        self.invoices.list(ticket);
    }
}

#[derive(CubeType)]
pub struct Sale<A: 'static> {
    pub seller: Unique<A>,
    pub units: u32,
    pub used: u32,
    pub amount: Ticks,
    pub orders: u32,
}

#[bundle(port)]
pub struct Receipts<E: Exchange> {
    id: RowId,
    map: AccountMap,
    volume: Sums<Volume<E>>,
    proceeds: Sums<Proceeds<E>>,
    orders: Sums<Orders<E>>,
}

#[cube]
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

#[derive(CubeType)]
pub struct BuyerRun<A: 'static> {
    invoices: Invoices,
    pub start: u32,
    pub end: u32,
    pub buyer: u32,
    pub shop: u32,
    pub price: u32,
    pub quantity: Ticks,
    pub amount: Ticks,
    #[cube(comptime)]
    account: PhantomData<A>,
}

#[cube]
impl<A: TableName> BuyerRun<A> {
    pub fn leads(&self) -> bool {
        self.start < self.end
    }

    pub fn account(&self) -> Unique<A> {
        Unique::<A>::assume(Ref::new(self.buyer))
    }

    pub fn at(&self, row: u32) -> Invoice {
        self.invoices.at(row)
    }
}

#[bundle(port)]
pub struct Invoiced<E: Exchange> {
    id: RowId,
    bills: Listed<E>,
}

#[cube]
impl<E: Exchange> Invoiced<E> {
    pub fn collect(&self, control: &mut [u32]) -> BuyerRun<E::Account> {
        let invoices = self.bills.invoices();
        let start = self.id.row;
        let mut end = start;
        let mut buyer = 0u32;
        let mut shop = 0u32;
        let mut price = 0u32;
        let mut quantity = zero();
        let mut amount = zero();
        if invoices.leads(start) {
            buyer = invoices.at(start).claim;
            while invoices.holds(end, buyer) {
                let ticket = invoices.at(end);
                let value = ticket.value();
                shop = ticket.offer;
                price = ticket.price;
                quantity = plus(quantity, value.quantity).record(control);
                amount = plus(amount, value.amount).record(control);
                end += 1;
            }
        }
        BuyerRun::<E::Account> {
            invoices,
            start,
            end,
            buyer,
            shop,
            price,
            quantity,
            amount,
            account: comptime!(PhantomData),
        }
    }
}
