pub mod analytics;
pub mod bargaining;
mod demography;
mod economy;
mod enterprise;
pub mod finance;
mod gpu;
pub mod households;
mod market;
mod parallel;
mod registry;
pub(crate) mod reporting;
pub mod research;
mod runtime;
mod storage;
#[cfg(test)]
mod tests;

#[cfg(test)]
use crate::domain::Market;
use crate::domain::{ActorRows, ObservationSnapshot, Scenario, State};
use crate::runtime::{PhaseTiming, RuntimeState};
pub use bargaining::negotiation;
use burn_wgpu::CubeTensor;
#[cfg(test)]
use economy::settlement::ledger::Execution;
use economy::settlement::ledger::execute;
pub use economy::settlement::ledger::{LedgerResult, ledger};
use economy::{market::orders, settlement::scheduler, transport::railway::settlement};
use enterprise::{management, ownership};
#[cfg(test)]
use gpu::tensor;
pub use gpu::{capabilities, device::Device, memory::MemoryBudget, pass, system};
use market::{FreightActivity, FreightExecution, MarketExecution, MarketReplay, Provisioning};
use parallel::reduction;
use registry::RegistryAudit;
#[cfg(test)]
use registry::RegistryExecution;
#[cfg(test)]
use reporting::observation::AuditExecution;
use reporting::observation::ObservationBuffers;
use runtime::checkpoint::{CopyDirection, Recovery};
use runtime::clock::Clock;
#[cfg(test)]
use runtime::lifecycle::ClaimCapacityDemand;
use storage::buffers::{self, DeviceEconomy};
use storage::layout::{decode, encode};

#[derive(Clone, Copy, Debug)]
pub enum Trace {
    Record,
    Discard,
}

pub struct Simulation {
    pub scenario: Scenario,
    pub device: Device,
    pub status: RuntimeState,
    pub snapshot: ObservationSnapshot,
    pub timings: Vec<PhaseTiming>,
    metadata: State,
    clock: Clock,
    state: CubeTensor,
    recovery: Recovery,
    actors: CubeTensor,
    config: economy::configuration::Configuration,
    spatial: CubeTensor,
    work: buffers::PhaseBuffers,
    searches: orders::SearchBuffers,
    modes: ExecutionModes,
    control: CubeTensor,
    observation: ObservationBuffers,
    runtimes: Runtimes,
    procurement_profile: Option<economy::market::search::diagnostics::Procurement>,
    lanes: market::LaneStore,
}

pub(in crate::simulation) struct Runtimes {
    pub(in crate::simulation) demography: demography::DemographyRuntime,
    pub(in crate::simulation) research: Option<research::ResearchRuntime>,
    pub(in crate::simulation) finance: Option<finance::FinanceRuntime>,
    pub(in crate::simulation) ownership: Option<ownership::OwnershipRuntime>,
    pub(in crate::simulation) management: management::EnterpriseManagement,
    pub(in crate::simulation) migrations: registry::MigrationRegistry,
    pub(in crate::simulation) enterprise_requests: CubeTensor,
}

#[derive(Clone, Copy)]
pub(in crate::simulation) struct ExecutionModes {
    pub(in crate::simulation) market_replay: MarketReplay,
    pub(in crate::simulation) freight_activity: FreightActivity,
    pub(in crate::simulation) freight_execution: FreightExecution,
    pub(in crate::simulation) market_execution: MarketExecution,
    pub(in crate::simulation) provisioning: Provisioning,
    #[cfg(test)]
    pub(in crate::simulation) audit_execution: AuditExecution,
    #[cfg(test)]
    pub(in crate::simulation) registry_execution: RegistryExecution,
}

impl ExecutionModes {
    fn initial() -> Self {
        Self {
            market_replay: MarketReplay::Reusable,
            freight_activity: FreightActivity::Active,
            freight_execution: FreightExecution::Synchronous,
            market_execution: MarketExecution::Grouped,
            provisioning: Provisioning::Standard,
            #[cfg(test)]
            audit_execution: AuditExecution::Tiled,
            #[cfg(test)]
            registry_execution: RegistryExecution::Gpu,
        }
    }

    fn after_registry_growth(self, backend: capabilities::Backend) -> Self {
        Self {
            market_replay: match backend {
                capabilities::Backend::Metal => MarketReplay::Reusable,
                capabilities::Backend::Wgpu | capabilities::Backend::Other => {
                    MarketReplay::RegistryGrowth
                }
            },
            ..self
        }
    }
}
impl Simulation {
    pub fn actors(&self) -> &ActorRows {
        &self.metadata.actors
    }
    pub fn memory_usage(&self) -> cubecl::MemoryUsage {
        self.device.memory_usage()
    }
    pub fn readback_bytes(&self) -> u64 {
        self.device.readbacks.bytes()
    }
    pub fn shop_discovery(&self) -> crate::domain::ShopDiscovery {
        self.metadata.shop_discovery
    }
    pub fn set_shop_discovery(&mut self, discovery: crate::domain::ShopDiscovery) {
        self.metadata.shop_discovery = discovery;
        self.config.shop_discovery = discovery.per_mille();
    }
}
