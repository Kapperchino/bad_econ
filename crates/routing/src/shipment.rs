use crate::modes;
use bad_econ_cartage::FreightPayment;
use bad_econ_world::state::EconomyView;
use bad_econ_world::transport::{Delivery, Route};
use cubecl::prelude::*;

#[derive(CubeType)]
pub struct Shipment {
    pub route: Route,
    pub fare: u32,
}

#[cube]
impl Shipment {
    pub fn new(economy: &EconomyView<'_>, delivery: &Delivery) -> Self {
        let config = economy.ledger.config;
        let route = modes::route(config, delivery);
        Shipment {
            fare: FreightPayment::fare(config, delivery.trip, &route),
            route,
        }
    }

    pub fn buyer_price(&self, price: u32) -> u32 {
        price + self.fare
    }
}
