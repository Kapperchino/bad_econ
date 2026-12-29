use crate::tables::{Actor, ActorRow, Carter, LaterActor};
use bad_econ_core::{
    Ticks, balanced,
    index::Partition,
    system, table,
    table::Ref,
    tally::{Post, Sums, Tally},
};
use cubecl::prelude::*;

#[derive(CubeType)]
struct Remittance {
    amount: Ticks,
}

#[balanced]
impl Remittance {
    fn charge(&self, row: &mut ActorRow) {
        row.sub_cash(self.amount);
    }

    fn pay(&self, row: &mut ActorRow) {
        row.add_cash(self.amount);
    }
}

#[cube]
fn send<T: Tally>(payer: &mut ActorRow, amounts: &mut Post<T>, key: u32, amount: Ticks) {
    let transfer = Remittance { amount };
    transfer.charge(payer);
    amounts.post_amount(key, transfer.amount);
}

#[cube]
fn receive<T: Tally>(recipient: &mut ActorRow, amounts: &Sums<T>, key: u32) -> Ticks {
    let transfer = Remittance {
        amount: amounts.amount(key),
    };
    transfer.pay(recipient);
    transfer.amount
}

pub struct Arrivals;
pub struct Fares;

impl Tally for Arrivals {
    type By = Actor;
}

impl Tally for Fares {
    type By = Carter;
}

#[cube]
pub fn pay_move(
    mover: &mut ActorRow,
    arrivals: &mut Post<Arrivals>,
    destination: u32,
    fare: Ticks,
) {
    send(mover, arrivals, destination, fare);
}

#[cube]
pub fn collect_moves(mover: &mut ActorRow, arrivals: &Sums<Arrivals>) {
    let key = mover.id().row();
    receive(mover, arrivals, key);
}

#[cube]
pub fn pay_carter(client: &mut ActorRow, fares: &mut Post<Fares>, offer: u32, amount: Ticks) {
    send(client, fares, offer, amount);
}

#[cube]
pub fn collect_fares(driver: &mut ActorRow, fares: &Sums<Fares>, key: u32) {
    let income = receive(driver, fares, key);
    driver.set_cartage_income(income);
}

pub struct Rents;

impl Tally for Rents {
    type By = LaterActor;
}

#[derive(CubeType)]
struct Rent {
    amount: Ticks,
}

#[balanced]
impl Rent {
    fn assign(&self, tenant: &mut ActorRow) {
        tenant.sub_rent_pending(self.amount);
    }

    fn collect(&self, firm: &mut ActorRow) {
        firm.add_cash(self.amount);
        firm.add_rental_income(self.amount);
    }
}

#[cube]
pub fn assign_rent(tenant: &mut ActorRow, rents: &mut Post<Rents>, key: u32, amount: Ticks) {
    let rent = Rent { amount };
    rent.assign(tenant);
    rents.post_amount(key, rent.amount);
}

#[cube]
pub fn collect_rent(firm: &mut ActorRow, rents: &Sums<Rents>, key: u32) {
    let rent = Rent {
        amount: rents.amount(key),
    };
    rent.collect(firm);
}

#[table]
pub struct Share {
    firm: Ref<Actor>,
    holder: Ref<Actor>,
    units: u32,
    payment: Ticks,
}

#[system(over = Actor)]
pub fn distribute_dividends(
    mut row: ActorRow,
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
