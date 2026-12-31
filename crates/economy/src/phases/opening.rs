use crate::*;
use bad_econ_core::{model, system::Clock, table::At};
use bad_econ_world::stock::land_delivery;
use bad_econ_world::tables::{Actor, ActorRow, EachGood};

#[model]
pub fn land_deliveries(row: &mut Actor, clock: Clock) {
    for good in 0..const { Good::COUNT as u32 } {
        land_delivery(&mut row, At::<EachGood>::new(good), &clock);
    }
}
