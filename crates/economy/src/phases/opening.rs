use crate::*;
use bad_econ_compute::storage::words::{equal, minus, zero};
use bad_econ_core::{system, system::Clock, table::At};
use bad_econ_world::{
    host::TransitUnderflow,
    tables::{Actor, ActorRow, EachGood, RingSlot, actor},
};

#[system(over = Actor)]
#[access(reads(shipments), writes(transit))]
pub fn settle_arrivals(mut row: ActorRow, clock: Clock) {
    let slot = clock.slot::<RingSlot>();
    let mut total = row.transit();
    for good in 0..comptime!(Good::COUNT as u32) {
        total = minus(total, row.shipments(At::<EachGood>::new(good), slot));
    }
    row.set_transit(total);
}

#[system(over = Actor, per = EachGood)]
#[access(writes(shipments, inventory, goods_transit), faults(TransitUnderflow))]
pub fn land_deliveries(mut row: ActorRow, good: At<EachGood>, clock: Clock) {
    let slot = clock.slot::<RingSlot>();
    let delivery = row.shipments(good, slot);
    if !equal(delivery, zero()) {
        row.add_inventory(good, delivery);
        row.sub_goods_transit(good, delivery);
        row.set_shipments(good, slot, zero());
    }
}
