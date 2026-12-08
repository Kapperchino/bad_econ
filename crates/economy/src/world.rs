use super::accounting::audit::ObservationBuffers;
use super::buffers::{DeviceEconomy, EconomyTensors};
use super::clock::Clock;
use super::faults::FaultControl;
use super::recovery::Recovery;
use super::transport::railway::{self, RailStage};
use crate::trade::{
    FeedbackJournal, FeedbackStages, FreightActivity, FreightExecution, MarketClearing,
    MarketContext, MarketReplay, MarketWork,
};
use bad_econ_compute::{Device, capabilities};
use bad_econ_domain::{Scenario, ShopDiscovery, State};

#[derive(Clone, Copy)]
pub struct ExecutionModes {
    pub(crate) market_replay: MarketReplay,
    pub freight_activity: FreightActivity,
    pub freight_execution: FreightExecution,
}

impl ExecutionModes {
    pub fn initial() -> Self {
        Self {
            market_replay: MarketReplay::Reusable,
            freight_activity: FreightActivity::Active,
            freight_execution: FreightExecution::Synchronous,
        }
    }

    pub fn after_registry_growth(self, backend: capabilities::Backend) -> Self {
        Self {
            market_replay: match backend {
                capabilities::Backend::Metal => MarketReplay::Reusable,
                capabilities::Backend::Wgpu => MarketReplay::RegistryGrowth,
            },
            ..self
        }
    }
}

pub struct World {
    pub scenario: Scenario,
    pub device: Device,
    pub metadata: State,
    pub clock: Clock,
    pub modes: ExecutionModes,
    pub economy: EconomyTensors,
    pub market: MarketWork,
    pub observation: ObservationBuffers,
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

    pub fn refresh_freight_quotes(&self) {
        self.railways(RailStage::Access);
        self.railways(RailStage::Routes);
        self.railways(RailStage::Quotes);
    }

    pub fn railways(&self, stage: RailStage) {
        railway::launch(self.gpu(), &self.economy.control, stage);
    }

    pub fn markets(&self) -> MarketContext<'_> {
        MarketContext::new(self)
    }

    pub fn clearing(&mut self) -> MarketClearing<'_> {
        MarketClearing::new(self)
    }

    pub(crate) fn feedback(&self) -> FeedbackStages<'_> {
        FeedbackStages::new(self)
    }

    pub fn journal(&mut self) -> FeedbackJournal<'_> {
        FeedbackJournal::new(self)
    }

    pub fn faults(&self) -> FaultControl<'_> {
        FaultControl::new(self)
    }
}
