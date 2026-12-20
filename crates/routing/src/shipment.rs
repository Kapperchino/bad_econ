use crate::modes;
use bad_econ_cartage::route_fare;
use bad_econ_world::state::EconomyView;
use bad_econ_world::transport::{Delivery, Route, Timetables};
use cubecl::prelude::*;

#[derive(CubeType)]
pub struct Shipment {
    pub route: Route,
    pub fare: u32,
}

#[cube]
impl Shipment {
    pub fn new(economy: &EconomyView<'_>, timetables: &Timetables, delivery: &Delivery) -> Self {
        let config = economy.ledger.config;
        let route = modes::route(config, timetables, delivery);
        Shipment {
            fare: route_fare(config, delivery.good, delivery.trip, &route),
            route,
        }
    }

    pub fn buyer_price(&self, price: u32) -> u32 {
        price + self.fare
    }
}
