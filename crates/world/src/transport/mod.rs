pub mod rail;
pub mod route;
pub mod runtime;

pub use route::{
    Delivery, Mode, NO_OPERATOR, Route, RouteAvailability, TransportMode, travel_days,
};
pub use runtime::{
    BookingExecution, BookingPlan, BookingProgress, BookingStorage, HaulBuffers, NetworkActivity,
    ResourceSelection, TradeBooking, TradeSession, TransportRuntime, TransportStage,
};

use bad_econ_compute::Device;
use bad_econ_domain::{Scenario, State};
use cubecl::prelude::*;

#[derive(CubeType, CubeLaunch)]
pub struct TransportTables {
    pub rail: rail::RailNetwork,
}

pub struct TransportNetworks {
    pub rail: rail::Network,
}

impl TransportNetworks {
    pub fn availability(&self) -> RouteAvailability {
        self.rail.route_availability()
    }

    pub fn launch(&self) -> TransportTablesLaunch {
        TransportTablesLaunch {
            rail: self.rail.launch(),
        }
    }
}

pub trait Transport: Sync {
    fn networks(&self, device: &Device, scenario: &Scenario, state: &State) -> TransportNetworks;

    fn updated(
        &self,
        networks: &TransportNetworks,
        device: &Device,
        scenario: &Scenario,
        state: &State,
    ) -> TransportNetworks;
}

#[cfg(test)]
pub struct NoTransport;

#[cfg(test)]
impl Transport for NoTransport {
    fn networks(&self, device: &Device, _scenario: &Scenario, _state: &State) -> TransportNetworks {
        TransportNetworks {
            rail: rail::Network::absent(device),
        }
    }

    fn updated(
        &self,
        _networks: &TransportNetworks,
        device: &Device,
        _scenario: &Scenario,
        _state: &State,
    ) -> TransportNetworks {
        TransportNetworks {
            rail: rail::Network::absent(device),
        }
    }
}
