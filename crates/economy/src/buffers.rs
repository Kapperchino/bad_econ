pub use bad_econ_world::buffers::*;

pub use crate::market::work::PhaseBuffers;
use crate::{EconomyStage, parameters::EconomyParameters};
use bad_econ_compute::storage::layout::*;
use bad_econ_compute::system::{AsBufferArg, ITEMS, System, Tiling};
use bad_econ_domain::StoreNetwork;
use burn_wgpu::CubeTensor;

pub struct EconomyBuffers<'a> {
    pub economy: DeviceEconomy<'a>,
    pub spatial: &'a CubeTensor,
    pub proposals: &'a CubeTensor,
    pub events: &'a CubeTensor,
    pub control: &'a CubeTensor,
}

impl EconomyBuffers<'_> {
    pub fn start(&self, start: crate::market::MarketStart, parameters: &EconomyParameters) {
        start.launch(self.economy, self.control, self.events, parameters);
    }

    pub(crate) fn launch_input(
        &self,
        stage: EconomyStage,
        parameters: &EconomyParameters,
    ) -> crate::EconomyInputLaunch {
        crate::EconomyInputLaunch {
            state: self.economy.state.buffer_arg(),
            actors: self.economy.actors.buffer_arg(),
            config: self.economy.config.launch(),
            tables: match (
                stage,
                parameters.phase,
                self.economy.config.commercial_networks,
            ) {
                (
                    EconomyStage::Local,
                    bad_econ_domain::Phase::Proposal,
                    bad_econ_domain::enterprise::CommercialNetworks::Enabled,
                ) => self.economy.config.commercial_tables(),
                _ => self.economy.config.tables(),
            },
            spatial: self.spatial.buffer_arg(),
            proposals: self.proposals.buffer_arg(),
            bundles: self.events.buffer_arg(),
            control: self.control.buffer_arg(),
            parameters: parameters.launch(),
            stage,
        }
    }

    pub(crate) fn run(&self, stage: EconomyStage, count: usize, parameters: &EconomyParameters) {
        let config = self.economy.config;
        if matches!(
            (stage, parameters.phase),
            (EconomyStage::Local, bad_econ_domain::Phase::WorkPayment)
        ) && config.store_network == StoreNetwork::Separate
            && config.price_response > 0
        {
            crate::EconomySystem::launch_tiled(
                self.economy.device,
                Tiling::whole(
                    ITEMS,
                    (config.actors - config.first_firm).div_ceil(WORD_BITS) as usize,
                    self.economy.device.workgroup(),
                ),
                |_| self.launch_input(EconomyStage::IndexStores, parameters),
            );
        }
        match (stage, parameters.phase) {
            (EconomyStage::Local, bad_econ_domain::Phase::Opening) => {
                crate::phases::opening::launch(
                    self.economy.device,
                    self.economy.state,
                    self.economy.config,
                    self.control,
                    parameters.day,
                )
            }
            _ => crate::EconomySystem::launch_tiled(
                self.economy.device,
                Tiling::whole(ITEMS, count, self.economy.device.workgroup()),
                |_| self.launch_input(stage, parameters),
            ),
        }
    }
}
