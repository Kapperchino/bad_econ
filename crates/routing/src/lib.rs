mod modes;
mod shipment;
mod transports;

pub use bad_econ_cartage as cartage;
pub use bad_econ_world::transport::{Delivery, Route, TransportMode, travel_days};
pub use modes::{
    Both, Modes, offer_crew_jobs, operator_demand, operator_revenue, operator_workload, route,
};
pub use shipment::Shipment;
pub use transports::Transports;

pub fn systems() -> bad_econ_compute::system::SystemSet {
    bad_econ_freight::systems().joined(bad_econ_cartage::systems())
}
