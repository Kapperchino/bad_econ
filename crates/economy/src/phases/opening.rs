use crate::*;
use bad_econ_core::{system, system::Clock, table::At};
use bad_econ_world::stock::land_delivery;
use bad_econ_world::tables::{Actor, ActorRow, EachGood, RingSlot};

#[system(over = Actor)]
pub fn land_deliveries(mut row: ActorRow, clock: Clock) {
    let slot = clock.slot::<RingSlot>();
    for good in 0..comptime!(Good::COUNT as u32) {
        land_delivery(&mut row, At::<EachGood>::new(good), slot);
    }
}
