use crate::configuration::EconomyConfig;
use crate::state::{EconomyView, Ledger};
use bad_econ_compute::storage::words::{Ticks, ceildiv};
use bad_econ_domain::codes::word_codes;
use cubecl::prelude::*;

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode { Road = 0 => ROAD, Rail = 1 => RAIL }
}

pub const NO_OPERATOR: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteAvailability {
    Available,
    Dormant,
}

#[derive(CubeType, Clone, Copy)]
pub struct Delivery {
    pub buyer: u32,
    pub seller: u32,
    pub trip: u32,
}

#[cube]
impl Delivery {
    pub fn new(buyer: u32, seller: u32, trip: u32) -> Delivery {
        Delivery {
            buyer,
            seller,
            trip,
        }
    }
}

#[derive(CubeType, Clone, Copy)]
pub struct Route {
    pub mode: u32,
    pub operator: u32,
    pub days: u32,
    pub fee: u32,
}

#[cube]
impl Route {
    pub fn road(days: u32) -> Route {
        Route {
            mode: Mode::ROAD,
            operator: NO_OPERATOR,
            days,
            fee: 0,
        }
    }

    pub fn networked(&self) -> bool {
        self.mode != Mode::ROAD
    }

    pub fn replace(&mut self, other: &Route) {
        self.mode = other.mode;
        self.operator = other.operator;
        self.days = other.days;
        self.fee = other.fee;
    }
}

#[cube]
pub fn travel_days(distance: u32, speed: u32) -> u32 {
    max(ceildiv(distance, speed), 1)
}

#[cube]
pub trait TransportMode: Send + Sync + 'static {
    fn networked(config: &EconomyConfig) -> bool;

    fn access(config: &EconomyConfig, actor: u32) -> u32;

    fn bound_days(config: &EconomyConfig, access: u32) -> u32;

    fn offer(config: &EconomyConfig, delivery: &Delivery) -> Route;

    fn may_book(config: &EconomyConfig, delivery: &Delivery) -> bool;

    fn demand(economy: &mut EconomyView<'_>, actor: u32, good: u32) -> Ticks;

    fn crews(economy: &EconomyView<'_>, firm: u32) -> u32;

    fn workload(economy: &EconomyView<'_>, firm: u32) -> u32;

    fn revenue(ledger: &Ledger<'_>, control: &mut [u32], firm: u32) -> Ticks;
}
