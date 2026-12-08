use crate::economy::{
    self, EconomyStage, configuration::Configuration, market::feedback,
    parameters::EconomyParameters,
};
use crate::economy::{layout::*, scratch};
use bad_econ_compute::storage::{flags::CONTROL_WORDS, layout::*};
use bad_econ_compute::{
    Device,
    system::{AsBufferArg, ITEMS, System, Tiling},
};
use bad_econ_domain::StoreNetwork;
use burn_wgpu::CubeTensor;

#[derive(Clone, Copy)]
pub(crate) struct DeviceEconomy<'a> {
    pub device: &'a Device,
    pub state: &'a CubeTensor,
    pub actors: &'a CubeTensor,
    pub config: &'a Configuration,
}

pub(crate) struct EconomyTensors {
    pub(crate) state: CubeTensor,
    pub(crate) actors: CubeTensor,
    pub(crate) config: Configuration,
    pub(crate) spatial: CubeTensor,
    pub(crate) control: CubeTensor,
}

impl EconomyTensors {
    pub(crate) fn view<'a>(&'a self, device: &'a Device) -> DeviceEconomy<'a> {
        DeviceEconomy {
            device,
            state: &self.state,
            actors: &self.actors,
            config: &self.config,
        }
    }
}

pub(crate) struct PhaseBuffers {
    pub proposals: CubeTensor,
    pub events: CubeTensor,
    pub scratch: CubeTensor,
    pub feedback: CubeTensor,
    pub journal: CubeTensor,
}

struct BufferSizes {
    proposals: usize,
    events: usize,
    scratch: usize,
    feedback: usize,
    journal: usize,
}

impl BufferSizes {
    fn for_actors(actors: usize, stores: StoreNetwork) -> Self {
        Self {
            proposals: actors * ProposalLayout::WORDS,
            events: (actors.div_ceil(economy::accounting::audit::TILE_ACTORS)
                * SummaryLayout::WORDS)
                .max(actors.div_ceil(WORD_BITS as usize)),
            scratch: scratch::scratch_words(actors),
            feedback: match stores {
                StoreNetwork::Separate => feedback::initial_words(actors),
                StoreNetwork::Combined => CONTROL_WORDS + actors * TICK_WORDS,
            },
            journal: feedback::journal_capacity(actors),
        }
    }
}

impl PhaseBuffers {
    pub(crate) fn new(device: &Device, actors: usize, stores: StoreNetwork) -> Self {
        let sizes = BufferSizes::for_actors(actors, stores);
        Self {
            events: device.empty(sizes.events),
            scratch: device.empty(sizes.scratch),
            proposals: device.empty(sizes.proposals),
            feedback: device.tensor(&vec![0; sizes.feedback]),
            journal: device.empty(sizes.journal),
        }
    }

    pub(crate) fn resized(&self, device: &Device, actors: usize, stores: StoreNetwork) -> Self {
        let sizes = BufferSizes::for_actors(actors, stores);
        Self {
            proposals: device.resize_scratch(&self.proposals, sizes.proposals),
            events: device.resize_scratch(&self.events, sizes.events),
            scratch: device.resize_scratch(&self.scratch, sizes.scratch),
            feedback: device.resize_scratch(
                &self.feedback,
                sizes.feedback.max(self.feedback.meta.num_elements()),
            ),
            journal: device.resize_scratch(&self.journal, sizes.journal),
        }
    }
}

pub(crate) struct EconomyBuffers<'a> {
    pub economy: DeviceEconomy<'a>,
    pub spatial: &'a CubeTensor,
    pub proposals: &'a CubeTensor,
    pub events: &'a CubeTensor,
    pub control: &'a CubeTensor,
}

impl EconomyBuffers<'_> {
    pub(crate) fn launch_input(
        &self,
        stage: EconomyStage,
        parameters: &EconomyParameters,
    ) -> economy::EconomyInputLaunch {
        economy::EconomyInputLaunch {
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
            economy::EconomySystem::launch_tiled(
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
                economy::phases::opening::launch(
                    self.economy.device,
                    self.economy.state,
                    self.economy.config,
                    self.control,
                    parameters.day,
                )
            }
            _ => economy::EconomySystem::launch_tiled(
                self.economy.device,
                Tiling::whole(ITEMS, count, self.economy.device.workgroup()),
                |_| self.launch_input(stage, parameters),
            ),
        }
    }
}
