use bad_econ_core::model::prelude::*;
use bad_econ_core::storage::words::ceildiv;
use bad_econ_core::{Ticks, record};
use bad_econ_domain::codes::word_codes;

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode { Road = 0 => ROAD, Rail = 1 => RAIL }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NetworkActivity {
    Active,
    Dormant,
}

#[record]
pub struct Consignment {
    pub buyer: u32,
    pub seller: u32,
    pub good: u32,
    pub bought: u32,
    pub amount: Ticks,
}

#[value]
#[derive(Clone, Copy)]
pub struct Delivery {
    pub buyer: u32,
    pub seller: u32,
    pub trip: u32,
    pub good: u32,
}

#[calculation]
impl Delivery {
    pub fn new(buyer: u32, seller: u32, trip: u32, good: u32) -> Delivery {
        Delivery {
            buyer,
            seller,
            trip,
            good,
        }
    }
}

#[value]
#[derive(Clone, Copy)]
pub struct Route {
    pub mode: u32,
    pub days: u32,
    pub fee: u32,
}

#[calculation]
impl Route {
    pub fn road(days: u32) -> Route {
        Route {
            mode: Mode::ROAD,
            days,
            fee: 0,
        }
    }

    pub fn networked(&self) -> bool {
        self.mode != Mode::ROAD
    }

    pub fn replace(&mut self, other: &Route) {
        self.mode = other.mode;
        self.days = other.days;
        self.fee = other.fee;
    }
}

#[calculation]
pub fn travel_days(distance: u32, speed: u32) -> u32 {
    max(ceildiv(distance, speed), 1)
}
