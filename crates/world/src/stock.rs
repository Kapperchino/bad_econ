use crate::tables::{ActorRow, ActorView, EachGood, RingSlot};
use bad_econ_core::model::prelude::*;
use bad_econ_core::storage::words::{CheckedTicks, Ticks, equal, plus, zero};
use bad_econ_core::{balanced, system::Clock, table::At};

#[value]
pub struct Shipment {
    good: At<EachGood>,
    amount: Ticks,
}

#[calculation]
impl Shipment {
    pub fn of(good: At<EachGood>, amount: Ticks) -> Shipment {
        Shipment { good, amount }
    }
}

#[balanced]
impl Shipment {
    pub fn transfer(&self, sender: &mut ActorRow, recipient: &mut ActorRow) {
        sender.inventory[self.good] -= self.amount;
        recipient.inventory[self.good] += self.amount;
    }
}

#[balanced]
fn land(buyer: &mut ActorRow, good: At<EachGood>, slot: At<RingSlot>, amount: Ticks) {
    buyer.shipments[good][slot] -= amount;
    buyer.goods_transit[good] -= amount;
    buyer.transit -= amount;
    buyer.inventory[good] += amount;
}

#[calculation]
pub fn land_delivery(buyer: &mut ActorRow, good: At<EachGood>, clock: &Clock) {
    let slot = clock.slot::<RingSlot>();
    let amount = buyer.shipments[good][slot];
    if !equal(amount, zero()) {
        land(buyer, good, slot, amount);
    }
}

#[calculation]
pub fn each_good(good: u32) -> At<EachGood> {
    At::<EachGood>::new(good - 1)
}

#[calculation]
pub fn stock_with_transit(actor: &ActorView, good: u32) -> CheckedTicks {
    let at = each_good(good);
    plus(actor.inventory[at], actor.goods_transit[at])
}

#[calculation]
pub fn use_input(actor: &mut ActorRow, good: u32, amount: Ticks) {
    consume(actor, each_good(good), amount);
}

#[balanced]
fn consume(actor: &mut ActorRow, at: At<EachGood>, amount: Ticks) {
    actor.inventory[at] -= amount;
    actor.goods_used[at] += amount;
    actor.used += amount;
}

#[calculation]
pub fn return_input(actor: &mut ActorRow, good: u32, amount: Ticks) {
    restore(actor, each_good(good), amount);
}

#[balanced]
fn restore(actor: &mut ActorRow, at: At<EachGood>, amount: Ticks) {
    actor.inventory[at] += amount;
    actor.goods_used[at] -= amount;
    actor.used -= amount;
}

#[calculation]
pub fn consume_final(actor: &mut ActorRow, good: u32, amount: Ticks) {
    consume_goods(actor, each_good(good), amount);
}

#[balanced]
fn consume_goods(actor: &mut ActorRow, at: At<EachGood>, amount: Ticks) {
    actor.inventory[at] -= amount;
    actor.goods_consumed[at] += amount;
}

#[calculation]
pub fn produce_at_home(actor: &mut ActorRow, good: u32, amount: Ticks) {
    home_output(actor, each_good(good), amount);
}

#[balanced]
fn home_output(actor: &mut ActorRow, at: At<EachGood>, amount: Ticks) {
    actor.inventory[at] += amount;
    actor.household_output[at] += amount;
}

#[balanced(product)]
pub fn finish(actor: &mut ActorRow, product: At<EachGood>, amount: Ticks) {
    actor.inventory[product] += amount;
    actor.produced += amount;
}

#[calculation]
pub fn open_service(actor: &mut ActorRow, at: At<EachGood>, capacity: Ticks) {
    let expired = actor.inventory[at];
    consume(actor, at, expired);
    finish(actor, at, capacity);
    actor.unscaled_produced += capacity;
}

#[calculation]
pub fn cancel_service(actor: &mut ActorRow, at: At<EachGood>) {
    let idle = actor.inventory[at];
    cancel(actor, at, idle);
}

#[balanced(product)]
fn cancel(actor: &mut ActorRow, product: At<EachGood>, idle: Ticks) {
    actor.inventory[product] -= idle;
    actor.produced -= idle;
    actor.unscaled_produced -= idle;
}

#[calculation]
pub fn offer_construction(actor: &mut ActorRow, available: Ticks) {
    actor.take_pipeline();
    actor.finished_today = available;
    offer(actor, available);
}

#[balanced(construction)]
fn offer(actor: &mut ActorRow, available: Ticks) {
    actor.pipeline += available;
    actor.produced += available;
}

#[calculation]
pub fn close_construction(actor: &mut ActorRow, at: At<EachGood>) {
    let unused = actor.pipeline;
    discard(actor, at, unused);
}

#[balanced(construction)]
fn discard(actor: &mut ActorRow, construction: At<EachGood>, unused: Ticks) {
    actor.pipeline -= unused;
    actor.goods_consumed[construction] += unused;
}

#[value]
pub struct RailService {
    pub good: At<EachGood>,
    pub units: Ticks,
}

#[balanced]
impl RailService {
    pub fn provide(&self, carrier: &mut ActorRow) {
        carrier.inventory[self.good] -= self.units;
    }

    pub fn use_service(&self, customer: &mut ActorRow) {
        customer.goods_used[self.good] += self.units;
        customer.used += self.units;
    }
}
