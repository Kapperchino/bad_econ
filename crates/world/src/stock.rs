use crate::tables::{ActorRow, ActorView, EachGood, RingSlot};
use bad_econ_compute::storage::words::{CheckedTicks, Ticks, equal, plus, zero};
use bad_econ_core::{balanced, system::Clock, table::At};
use cubecl::prelude::*;

#[derive(CubeType)]
pub struct Shipment {
    good: At<EachGood>,
    amount: Ticks,
}

#[cube]
impl Shipment {
    pub fn of(good: At<EachGood>, amount: Ticks) -> Shipment {
        Shipment { good, amount }
    }
}

#[balanced]
impl Shipment {
    pub fn transfer(&self, sender: &mut ActorRow, recipient: &mut ActorRow) {
        sender.sub_inventory(self.good, self.amount);
        recipient.add_inventory(self.good, self.amount);
    }
}

#[balanced]
fn land(buyer: &mut ActorRow, good: At<EachGood>, slot: At<RingSlot>, amount: Ticks) {
    buyer.sub_shipments(good, slot, amount);
    buyer.sub_goods_transit(good, amount);
    buyer.sub_transit(amount);
    buyer.add_inventory(good, amount);
}

#[cube]
pub fn land_delivery(buyer: &mut ActorRow, good: At<EachGood>, clock: &Clock) {
    let slot = clock.slot::<RingSlot>();
    let amount = buyer.shipments(good, slot);
    if !equal(amount, zero()) {
        land(buyer, good, slot, amount);
    }
}

#[cube]
pub fn each_good(good: u32) -> At<EachGood> {
    At::<EachGood>::new(good - 1)
}

#[cube]
pub fn stock_with_transit(actor: &ActorView, good: u32) -> CheckedTicks {
    let at = each_good(good);
    plus(actor.inventory(at), actor.goods_transit(at))
}

#[cube]
pub fn use_input(actor: &mut ActorRow, good: u32, amount: Ticks) {
    consume(actor, each_good(good), amount);
}

#[balanced]
fn consume(actor: &mut ActorRow, at: At<EachGood>, amount: Ticks) {
    actor.sub_inventory(at, amount);
    actor.add_goods_used(at, amount);
    actor.add_used(amount);
}

#[cube]
pub fn return_input(actor: &mut ActorRow, good: u32, amount: Ticks) {
    restore(actor, each_good(good), amount);
}

#[balanced]
fn restore(actor: &mut ActorRow, at: At<EachGood>, amount: Ticks) {
    actor.add_inventory(at, amount);
    actor.sub_goods_used(at, amount);
    actor.sub_used(amount);
}

#[cube]
pub fn consume_final(actor: &mut ActorRow, good: u32, amount: Ticks) {
    consume_goods(actor, each_good(good), amount);
}

#[balanced]
fn consume_goods(actor: &mut ActorRow, at: At<EachGood>, amount: Ticks) {
    actor.sub_inventory(at, amount);
    actor.add_goods_consumed(at, amount);
}

#[cube]
pub fn produce_at_home(actor: &mut ActorRow, good: u32, amount: Ticks) {
    home_output(actor, each_good(good), amount);
}

#[balanced]
fn home_output(actor: &mut ActorRow, at: At<EachGood>, amount: Ticks) {
    actor.add_inventory(at, amount);
    actor.add_household_output(at, amount);
}

#[balanced(product)]
pub fn finish(actor: &mut ActorRow, product: At<EachGood>, amount: Ticks) {
    actor.add_inventory(product, amount);
    actor.add_produced(amount);
}

#[cube]
pub fn open_service(actor: &mut ActorRow, at: At<EachGood>, capacity: Ticks) {
    let expired = actor.inventory(at);
    consume(actor, at, expired);
    finish(actor, at, capacity);
    actor.add_unscaled_produced(capacity);
}

#[cube]
pub fn cancel_service(actor: &mut ActorRow, at: At<EachGood>) {
    let idle = actor.inventory(at);
    cancel(actor, at, idle);
}

#[balanced(product)]
fn cancel(actor: &mut ActorRow, product: At<EachGood>, idle: Ticks) {
    actor.sub_inventory(product, idle);
    actor.sub_produced(idle);
    actor.sub_unscaled_produced(idle);
}

#[cube]
pub fn offer_construction(actor: &mut ActorRow, available: Ticks) {
    actor.take_pipeline();
    actor.set_finished_today(available);
    offer(actor, available);
}

#[balanced(construction)]
fn offer(actor: &mut ActorRow, available: Ticks) {
    actor.add_pipeline(available);
    actor.add_produced(available);
}

#[cube]
pub fn close_construction(actor: &mut ActorRow, at: At<EachGood>) {
    let unused = actor.pipeline();
    discard(actor, at, unused);
}

#[balanced(construction)]
fn discard(actor: &mut ActorRow, construction: At<EachGood>, unused: Ticks) {
    actor.sub_pipeline(unused);
    actor.add_goods_consumed(construction, unused);
}

#[derive(CubeType)]
pub struct RailService {
    pub good: At<EachGood>,
    pub units: Ticks,
}

#[balanced]
impl RailService {
    pub fn provide(&self, carrier: &mut ActorRow) {
        carrier.sub_inventory(self.good, self.units);
    }

    pub fn use_service(&self, customer: &mut ActorRow) {
        customer.add_goods_used(self.good, self.units);
        customer.add_used(self.units);
    }
}
