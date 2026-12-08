use super::buffers::{DeviceEconomy, EconomyTensors};
use super::clock::Clock;
use super::faults::FaultControl;
use super::recovery::Recovery;
use bad_econ_compute::Device;
use bad_econ_domain::{Scenario, ShopDiscovery, State};

pub struct World {
    pub scenario: Scenario,
    pub device: Device,
    pub metadata: State,
    pub clock: Clock,
    pub economy: EconomyTensors,
    pub recovery: Recovery,
}

impl World {
    pub fn gpu(&self) -> DeviceEconomy<'_> {
        self.economy.view(&self.device)
    }

    pub fn set_shop_discovery(&mut self, discovery: ShopDiscovery) {
        self.metadata.shop_discovery = discovery;
        self.economy.config.shop_discovery = discovery.per_mille();
    }

    pub fn faults(&self) -> FaultControl<'_> {
        FaultControl::new(self)
    }
}
