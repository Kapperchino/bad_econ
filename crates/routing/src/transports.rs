use bad_econ_compute::Device;
use bad_econ_domain::{Scenario, State};
use bad_econ_freight::transport::railway;
use bad_econ_world::transport::{Transport, TransportNetworks};

pub struct Transports;

impl Transport for Transports {
    fn networks(&self, device: &Device, scenario: &Scenario, state: &State) -> TransportNetworks {
        TransportNetworks {
            rail: railway::build(device, scenario, state),
        }
    }

    fn updated(
        &self,
        networks: &TransportNetworks,
        device: &Device,
        scenario: &Scenario,
        state: &State,
    ) -> TransportNetworks {
        TransportNetworks {
            rail: networks
                .rail
                .as_ref()
                .map(|network| railway::updated(network, device, scenario, state)),
        }
    }
}
