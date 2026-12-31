use crate::modes;
use bad_econ_cartage::route_fare;
use bad_econ_core::model::prelude::*;
use bad_econ_world::configuration::EconomyConfig;
use bad_econ_world::transport::{Delivery, Route, Timetables};

#[value]
pub struct Shipment {
    pub route: Route,
    pub fare: u32,
}

#[calculation]
impl Shipment {
    pub fn new(config: &EconomyConfig, timetables: &Timetables, delivery: &Delivery) -> Self {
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
