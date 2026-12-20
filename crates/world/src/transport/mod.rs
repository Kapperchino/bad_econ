pub mod rail;
pub mod route;
pub mod runtime;

pub use rail::{Networks, Timetables};
pub use route::{
    Delivery, Mode, OperatorDemand, Route, RouteAvailability, TransportMode, travel_days,
};
pub use runtime::{
    BookingPlan, Consignment, NetworkActivity, TradeBooking, TransportRuntime, TransportStage,
    consignment,
};

use bad_econ_compute::Device;
use bad_econ_domain::{Scenario, State};

#[derive(Clone, Default)]
pub struct TransportNetworks {
    pub rail: Option<rail::Network>,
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
    fn networks(&self, _: &Device, _: &Scenario, _: &State) -> TransportNetworks {
        TransportNetworks::default()
    }

    fn updated(
        &self,
        _: &TransportNetworks,
        _: &Device,
        _: &Scenario,
        _: &State,
    ) -> TransportNetworks {
        TransportNetworks::default()
    }
}
