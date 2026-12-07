use super::{flags::CONTROL_WORDS, layout::*};
use crate::simulation::{
    Device,
    economy::{
        self, EconomyStage,
        configuration::{Configuration, Feature},
        market::{feedback, orders, staple_feedback},
        parameters::{EconomyParameters, SchedulerParameters},
    },
    scheduler::{self, SchedulerStage},
    system::{AsBufferArg, ITEMS, System, Tiling},
};
use burn_wgpu::CubeTensor;

#[derive(Clone, Copy)]
pub(in crate::simulation) struct DeviceEconomy<'a> {
    pub device: &'a Device,
    pub state: &'a CubeTensor,
    pub actors: &'a CubeTensor,
    pub config: &'a Configuration,
}

pub(in crate::simulation) struct EconomyTensors {
    pub(in crate::simulation) state: CubeTensor,
    pub(in crate::simulation) actors: CubeTensor,
    pub(in crate::simulation) config: Configuration,
    pub(in crate::simulation) spatial: CubeTensor,
    pub(in crate::simulation) control: CubeTensor,
}

impl EconomyTensors {
    pub(in crate::simulation) fn view<'a>(&'a self, device: &'a Device) -> DeviceEconomy<'a> {
        DeviceEconomy {
            device,
            state: &self.state,
            actors: &self.actors,
            config: &self.config,
        }
    }
}

pub(in crate::simulation) struct PhaseBuffers {
    pub proposals: CubeTensor,
    pub events: CubeTensor,
    pub scratch: CubeTensor,
    pub feedback: CubeTensor,
    pub journal: CubeTensor,
    #[cfg(test)]
    pub links: CubeTensor,
}

struct BufferSizes {
    proposals: usize,
    events: usize,
    scratch: usize,
    feedback: usize,
    journal: usize,
    #[cfg(test)]
    links: usize,
}

impl BufferSizes {
    fn for_actors(actors: usize, batch_limit: u32, stores: Feature) -> Self {
        let batch = actors.min(batch_limit as usize);
        let mut sizes = Self {
            proposals: actors * ProposalLayout::WORDS,
            events: (actors.div_ceil(economy::accounting::audit::TILE_ACTORS)
                * SummaryLayout::WORDS)
                .max(actors.div_ceil(WORD_BITS as usize)),
            scratch: orders::scratch_words(actors),
            feedback: match stores {
                Feature::Enabled => staple_feedback::initial_words(actors),
                Feature::Disabled => CONTROL_WORDS + actors * TICK_WORDS,
            },
            journal: feedback::journal_capacity(actors),
            #[cfg(test)]
            links: batch * LinkLayout::WORDS_PER_EVENT,
        };
        if cfg!(test) {
            sizes.events = sizes.events.max(batch * EVENT_WORDS).max(
                actors.div_ceil(SummaryLayout::ACTORS_PER_GROUP as usize) * SummaryLayout::WORDS,
            );
            sizes.scratch = sizes.scratch.max(batch * ScratchLayout::WORDS_PER_EVENT);
        }
        sizes
    }
}

impl PhaseBuffers {
    pub(in crate::simulation) fn new(
        device: &Device,
        actors: usize,
        batch_limit: u32,
        stores: Feature,
    ) -> Self {
        let sizes = BufferSizes::for_actors(actors, batch_limit, stores);
        Self {
            events: device.empty(sizes.events),
            scratch: device.empty(sizes.scratch),
            #[cfg(test)]
            links: device.empty(sizes.links),
            proposals: device.empty(sizes.proposals),
            feedback: device.tensor(&vec![0; sizes.feedback]),
            journal: device.empty(sizes.journal),
        }
    }

    pub(in crate::simulation) fn resized(
        &self,
        device: &Device,
        actors: usize,
        batch_limit: u32,
        stores: Feature,
    ) -> Self {
        let sizes = BufferSizes::for_actors(actors, batch_limit, stores);
        Self {
            proposals: device.resize_scratch(&self.proposals, sizes.proposals),
            events: device.resize_scratch(&self.events, sizes.events),
            scratch: device.resize_scratch(&self.scratch, sizes.scratch),
            #[cfg(test)]
            links: device.empty(sizes.links),
            feedback: device.resize_scratch(
                &self.feedback,
                sizes.feedback.max(self.feedback.meta.num_elements()),
            ),
            journal: device.resize_scratch(&self.journal, sizes.journal),
        }
    }
}

pub(in crate::simulation) struct EconomyBuffers<'a> {
    pub economy: DeviceEconomy<'a>,
    pub spatial: &'a CubeTensor,
    pub proposals: &'a CubeTensor,
    pub events: &'a CubeTensor,
    pub control: &'a CubeTensor,
}

#[derive(Clone, Copy)]
pub(in crate::simulation) struct SchedulerBuffers<'a> {
    pub state: &'a CubeTensor,
    pub events: &'a CubeTensor,
    pub scratch: &'a CubeTensor,
    pub control: &'a CubeTensor,
    pub links: &'a CubeTensor,
}

impl EconomyBuffers<'_> {
    pub(in crate::simulation) fn launch_input(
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
                    crate::domain::Phase::Proposal,
                    crate::domain::enterprise::CommercialNetworks::Enabled,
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

    pub(in crate::simulation) fn run(
        &self,
        stage: EconomyStage,
        count: usize,
        parameters: &EconomyParameters,
    ) {
        let config = self.economy.config;
        if matches!(
            (stage, parameters.phase),
            (EconomyStage::Local, crate::domain::Phase::WorkPayment)
        ) && config.separate_stores == Feature::Enabled
            && config.price_response > 0
        {
            economy::EconomySystem::launch_tiled(
                self.economy.device,
                Tiling::whole(
                    ITEMS,
                    (config.actors - config.first_firm).div_ceil(WORD_BITS) as usize,
                    self.economy.device.workgroup,
                ),
                |_| self.launch_input(EconomyStage::IndexStores, parameters),
            );
        }
        match (stage, parameters.phase) {
            (EconomyStage::Local, crate::domain::Phase::Opening) => {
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
                Tiling::whole(ITEMS, count, self.economy.device.workgroup),
                |_| self.launch_input(stage, parameters),
            ),
        }
    }
}

impl SchedulerBuffers<'_> {
    pub(in crate::simulation) fn schedule(
        &self,
        device: &Device,
        stage: SchedulerStage,
        count: usize,
        parameters: SchedulerParameters,
    ) {
        scheduler::EventScheduling::launch_tiled(
            device,
            Tiling::whole(ITEMS, count, device.workgroup),
            |_| scheduler::ScheduleInputLaunch {
                balances: self.state.buffer_arg(),
                events: self.events.buffer_arg(),
                scratch: self.scratch.buffer_arg(),
                control: self.control.buffer_arg(),
                links: self.links.buffer_arg(),
                params: parameters.launch(),
                stage,
            },
        );
    }
}
