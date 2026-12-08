use crate::modes;
use bad_econ_cartage::{FreightAllocation, FreightPayment};
use bad_econ_world::state::EconomyView;
use bad_econ_world::transport::{Delivery, Route};
use cubecl::prelude::*;

#[derive(CubeType)]
pub struct Shipment {
    pub route: Route,
    pub payment: FreightAllocation,
    pub road_deposit: u32,
}

#[cube]
impl Shipment {
    pub fn new(economy: &EconomyView<'_>, delivery: &Delivery) -> Self {
        let config = economy.ledger.config;
        let route = modes::route(config, delivery);
        let road = FreightPayment::new(economy, delivery.buyer, delivery.seller, delivery.trip);
        let payment = road.allocation(delivery.trip, config, &route);
        Shipment {
            route,
            payment,
            road_deposit: road.buyer_rate,
        }
    }

    pub fn buyer_price(&self, price: u32) -> u32 {
        price + self.payment.buyer_rate
    }

    pub fn budget_price(&self, price: u32) -> u32 {
        price + max(self.road_deposit, self.payment.buyer_rate)
    }
}
