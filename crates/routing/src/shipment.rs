use crate::modes;
use bad_econ_cartage::FreightPayment;
use bad_econ_world::state::EconomyView;
use bad_econ_world::transport::{Delivery, Route};
use cubecl::prelude::*;

#[derive(CubeType)]
pub struct Shipment {
    pub route: Route,
    pub fare: u32,
    pub road_deposit: u32,
}

#[cube]
impl Shipment {
    pub fn new(economy: &EconomyView<'_>, delivery: &Delivery) -> Self {
        let config = economy.ledger.config;
        let route = modes::route(config, delivery);
        let road = FreightPayment::new(economy, delivery.buyer, delivery.trip);
        Shipment {
            fare: FreightPayment::fare(config, delivery.trip, &route),
            route,
            road_deposit: road.buyer_rate,
        }
    }

    pub fn buyer_price(&self, price: u32) -> u32 {
        price + self.fare
    }

    pub fn budget_price(&self, price: u32) -> u32 {
        price + max(self.road_deposit, self.fare)
    }
}
