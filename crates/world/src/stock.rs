use crate::tables::{ActorRow, ActorView, EachGood};
use bad_econ_compute::storage::words::{CheckedTicks, Ticks, plus};
use bad_econ_core::table::At;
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

    pub fn dispatch(&self, sender: &mut ActorRow) {
        sender.sub_inventory(self.good, self.amount);
    }

    pub fn deliver(&self, recipient: &mut ActorRow) {
        recipient.add_inventory(self.good, self.amount);
    }

    pub fn transfer(&self, sender: &mut ActorRow, recipient: &mut ActorRow) {
        self.dispatch(sender);
        self.deliver(recipient);
    }

    pub fn arrive(&self, buyer: &mut ActorRow) {
        buyer.sub_goods_transit(self.good, self.amount);
        self.deliver(buyer);
    }

    pub fn book(&self, buyer: &mut ActorRow) {
        buyer.add_goods_transit(self.good, self.amount);
        buyer.add_transit(self.amount);
        buyer.add_purchased(self.amount);
    }

    pub fn purchase(&self, buyer: &mut ActorRow) {
        self.deliver(buyer);
        buyer.add_purchased(self.amount);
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
    let at = each_good(good);
    actor.sub_inventory(at, amount);
    record_use(actor, at, amount);
}

#[cube]
pub fn record_use(actor: &mut ActorRow, at: At<EachGood>, amount: Ticks) {
    actor.add_goods_used(at, amount);
    actor.add_used(amount);
}

#[cube]
pub fn return_input(actor: &mut ActorRow, good: u32, amount: Ticks) {
    let at = each_good(good);
    actor.add_inventory(at, amount);
    actor.sub_goods_used(at, amount);
    actor.sub_used(amount);
}

#[cube]
pub fn consume_final(actor: &mut ActorRow, good: u32, amount: Ticks) {
    let at = each_good(good);
    actor.sub_inventory(at, amount);
    actor.add_goods_consumed(at, amount);
}

#[cube]
pub fn produce_at_home(actor: &mut ActorRow, good: u32, amount: Ticks) {
    let at = each_good(good);
    actor.add_inventory(at, amount);
    actor.add_household_output(at, amount);
}

#[cube]
pub fn finish(actor: &mut ActorRow, at: At<EachGood>, amount: Ticks) {
    actor.add_inventory(at, amount);
    actor.add_produced(amount);
}

#[cube]
pub fn open_service(actor: &mut ActorRow, at: At<EachGood>, capacity: Ticks) {
    let expired = actor.inventory(at);
    record_use(actor, at, expired);
    actor.set_inventory(at, capacity);
    actor.add_produced(capacity);
    actor.add_unscaled_produced(capacity);
}

#[cube]
pub fn cancel_service(actor: &mut ActorRow, at: At<EachGood>) {
    let idle = actor.take_inventory(at);
    actor.sub_produced(idle);
    actor.sub_unscaled_produced(idle);
}

#[cube]
pub fn offer_construction(actor: &mut ActorRow, available: Ticks) {
    actor.set_pipeline(available);
    actor.set_finished_today(available);
    actor.add_produced(available);
}

#[cube]
pub fn close_construction(actor: &mut ActorRow, at: At<EachGood>) {
    let unused = actor.take_pipeline();
    actor.add_goods_consumed(at, unused);
}
