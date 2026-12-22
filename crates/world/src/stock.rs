use crate::tables::{ActorRow, ActorView, EachGood};
use bad_econ_compute::storage::words::{CheckedTicks, Ticks, minus, plus};
use bad_econ_core::table::At;
use cubecl::prelude::*;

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
pub fn use_input(actor: &mut ActorRow, good: u32, stock: Ticks, amount: Ticks) {
    let at = each_good(good);
    actor.set_inventory(at, minus(stock, amount));
    actor.add_goods_used(at, amount);
    actor.add_used(amount);
}

#[cube]
pub fn return_input(actor: &mut ActorRow, good: u32, amount: Ticks) {
    let at = each_good(good);
    actor.add_inventory(at, amount);
    let used = actor.goods_used(at);
    actor.set_goods_used(at, minus(used, amount));
    let total = actor.used();
    actor.set_used(minus(total, amount));
}

#[cube]
pub fn consume_final(actor: &mut ActorRow, good: u32, stock: Ticks, amount: Ticks) {
    let at = each_good(good);
    actor.set_inventory(at, minus(stock, amount));
    actor.add_goods_consumed(at, amount);
}

#[cube]
pub fn produce_at_home(actor: &mut ActorRow, good: u32, amount: Ticks) {
    let at = each_good(good);
    actor.add_inventory(at, amount);
    actor.add_household_output(at, amount);
}
