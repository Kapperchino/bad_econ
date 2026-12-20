use super::{Networks, Timetables};
use crate::configuration::EconomyConfig;
use crate::state::{EconomyView, Ledger};
use bad_econ_compute::storage::words::{Ticks, ceildiv, plus, zero};
use bad_econ_domain::codes::word_codes;
use cubecl::prelude::*;

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode { Road = 0 => ROAD, Rail = 1 => RAIL }
}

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
    pub good: u32,
}

#[cube]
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

#[derive(CubeType, Clone, Copy)]
pub struct Route {
    pub mode: u32,
    pub days: u32,
    pub fee: u32,
}

#[cube]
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

#[cube]
pub fn travel_days(distance: u32, speed: u32) -> u32 {
    max(ceildiv(distance, speed), 1)
}

#[derive(CubeType, Clone, Copy)]
pub struct OperatorDemand {
    pub wanted: Ticks,
    pub needed: Ticks,
}

#[cube]
impl OperatorDemand {
    pub fn running(wanted: Ticks) -> OperatorDemand {
        OperatorDemand {
            wanted,
            needed: wanted,
        }
    }

    pub fn deferrable(wanted: Ticks) -> OperatorDemand {
        OperatorDemand {
            wanted,
            needed: zero(),
        }
    }

    pub fn and(&self, other: &OperatorDemand) -> OperatorDemand {
        OperatorDemand {
            wanted: plus(self.wanted, other.wanted).value,
            needed: plus(self.needed, other.needed).value,
        }
    }
}

#[cube]
pub trait TransportMode: Send + Sync + 'static {
    fn networked(timetables: &Timetables) -> bool;

    fn offer(config: &EconomyConfig, timetables: &Timetables, delivery: &Delivery) -> Route;

    fn demand(
        economy: &EconomyView<'_>,
        networks: &Networks,
        actor: u32,
        good: u32,
    ) -> OperatorDemand;

    fn crews(economy: &EconomyView<'_>, networks: &Networks, firm: u32) -> u32;

    fn workload(economy: &EconomyView<'_>, firm: u32) -> u32;

    fn revenue(ledger: &Ledger<'_>, control: &mut [u32], firm: u32) -> Ticks;
}
