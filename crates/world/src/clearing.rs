use crate::tables::{Actor, ActorRow, Carter, Landlord, LaterActor};
use bad_econ_core::model::prelude::*;
use bad_econ_core::{
    Ticks, balanced, bundle,
    index::Partition,
    model,
    settlement::Route,
    table,
    table::Ref,
    tally::{Post, Sums, Tally},
};
use std::marker::PhantomData;

struct Account<R>(PhantomData<R>);

impl<R: Route> Tally for Account<R> {
    type By = R::By;
}

#[bundle(port)]
pub struct Outgoing<R: Route> {
    amounts: Post<Account<R>>,
}

#[bundle(port)]
pub struct Incoming<R: Route> {
    amounts: Sums<Account<R>>,
}

#[value]
struct Remittance {
    amount: Ticks,
}

#[balanced]
impl Remittance {
    fn charge(&self, row: &mut ActorRow) {
        row.cash -= self.amount;
    }

    fn pay(&self, row: &mut ActorRow) {
        row.cash += self.amount;
    }
}

#[calculation]
impl<R: Route> Outgoing<R> {
    fn post_add_payment(&mut self, key: u32, amount: Ticks) {
        self.amounts.post_amount(key, amount);
    }
}

#[calculation]
impl<R: Route> Incoming<R> {
    fn post_payment(&self, key: u32) -> Ticks {
        self.amounts.amount(key)
    }
}

pub struct Arrivals<T>(PhantomData<T>);
pub struct Fares<T>(PhantomData<T>);

impl<T: 'static> Route for Arrivals<T> {
    type Source = T;
    type Destination = T;
    type By = Actor;
}

impl<T: 'static> Route for Fares<T> {
    type Source = T;
    type Destination = Carter;
    type By = Carter;
}

#[balanced]
pub fn pay_move<T: 'static>(
    mover: &mut ActorRow,
    arrivals: &mut Outgoing<Arrivals<T>>,
    destination: u32,
    fare: Ticks,
) {
    mover.cash -= fare;
    arrivals.add_payment(destination, fare);
}

#[balanced]
impl<T: 'static> Incoming<Arrivals<T>> {
    pub fn collect(&self, mover: &mut ActorRow, key: u32) {
        let fare = self.payment(key);
        mover.cash += fare;
    }
}

#[balanced]
pub fn pay_carter<T: 'static>(
    client: &mut ActorRow,
    fares: &mut Outgoing<Fares<T>>,
    offer: u32,
    amount: Ticks,
) {
    client.cash -= amount;
    fares.add_payment(offer, amount);
}

#[balanced]
impl<T: 'static> Incoming<Fares<T>> {
    pub fn collect(&self, driver: &mut ActorRow, key: u32) {
        let income = self.payment(key);
        driver.cash += income;
        driver.cartage_income += income;
    }
}

pub struct Rents;

impl Route for Rents {
    type Source = Actor;
    type Destination = Landlord;
    type By = LaterActor;
}

#[balanced]
pub fn assign_rent(tenant: &mut ActorRow, rents: &mut Outgoing<Rents>, key: u32, amount: Ticks) {
    tenant.rent_pending -= amount;
    rents.add_payment(key, amount);
}

#[balanced]
impl Incoming<Rents> {
    pub fn collect(&self, firm: &mut ActorRow, key: u32) {
        let amount = self.payment(key);
        firm.cash += amount;
        firm.rental_income += amount;
    }
}

#[table]
pub struct Share {
    firm: Ref<Actor>,
    holder: Ref<Actor>,
    units: u32,
    payment: Ticks,
}

#[model]
pub fn distribute_dividends(
    row: &mut Actor,
    shares: Shares,
    received: Partition<share::holder>,
    issued: Partition<share::firm>,
) {
    let actor = row.id().row();
    for at in 0..received.count(actor) {
        let dividend = Remittance {
            amount: shares.at(received.nth(actor, at)).payment(),
        };
        dividend.pay(&mut row);
    }
    for at in 0..issued.count(actor) {
        let dividend = Remittance {
            amount: shares.at(issued.nth(actor, at)).payment(),
        };
        dividend.charge(&mut row);
    }
}
