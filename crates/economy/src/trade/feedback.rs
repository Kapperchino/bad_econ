use super::{MatchingRound, Provisioning};
use crate::{
    EconomyStage,
    buffers::EconomyBuffers,
    flags::MarketFlag,
    market::{
        feedback::{
            FeedbackOrder, FeedbackTile, FoldFeedback, FoldFeedbackInputLaunch, FoldObservations,
            FoldObservationsInputLaunch, ObservationInputLaunch, ObservationPass,
            PublishStapleObservations, RecordFeedback, RecordFeedbackInputLaunch, StapleRequests,
            fixed_words, record_capacity,
        },
        orders::FeedbackOrigin,
    },
    parameters::EconomyParameters,
    world::World,
};
use anyhow::Result;
use bad_econ_compute::{
    gpu::{device::MAX_WORKGROUP_SIZE, tensor::word_slice},
    parallel::group::KeyGroups,
    storage::layout::WORD_BYTES,
    system::{AsBufferArg, ITEMS, System, Tiling, word_count},
};
use bad_econ_domain::{Market, Phase};

pub(super) enum FeedbackTiming {
    During,
    Terminal,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum MarketFeedback {
    Recorded,
    Skipped,
}

pub struct FeedbackStages<'a> {
    world: &'a World,
}

impl<'a> FeedbackStages<'a> {
    pub(crate) fn new(world: &'a World) -> Self {
        Self { world }
    }

    pub(crate) fn retail_feedback(
        &self,
        market: Market,
        round: MatchingRound,
        provisioning: Provisioning,
    ) -> Result<()> {
        let parameters = self.world.markets().parameters(
            Phase::ProvisionPurchase,
            market,
            self.world.metadata.actors.len(),
            round,
            provisioning,
        )?;
        self.feedback_operation(
            EconomyStage::RetailOrders,
            self.world.metadata.actors.len() - self.world.economy.config.first_firm as usize,
            &parameters,
        );
        Ok(())
    }

    pub(crate) fn feedback_operation(
        &self,
        stage: EconomyStage,
        count: usize,
        parameters: &EconomyParameters,
    ) {
        EconomyBuffers {
            control: &self.world.market.work.feedback,
            ..self.world.markets().market_buffers()
        }
        .run(stage, count, parameters)
    }

    pub(crate) fn staple_requests(&self, market: Market) -> StapleRequests {
        StapleRequests::of(
            self.world.economy.config.store_network,
            MarketFlag::from(market),
        )
    }

    pub(crate) fn clear_staple_observations(&self) {
        let actors = self.world.economy.config.actors as usize;
        let reset = word_slice(
            &self.world.market.work.feedback,
            fixed_words(actors),
            actors + 1,
        );
        self.world.device.clear(&reset);
    }

    pub(crate) fn publish_staple_observations(&self) {
        let device = &self.world.device;
        let actors = self.world.economy.config.actors;
        let records = record_capacity(
            word_count(&self.world.market.work.feedback),
            actors as usize,
        );
        let observations = KeyGroups::reusing(device, &self.world.market.work.journal, records);
        PublishStapleObservations::launch_tiled(
            device,
            Tiling::whole(ITEMS, records, device.workgroup()),
            |_| ObservationInputLaunch {
                feedback: self.world.market.work.feedback.buffer_arg(),
                keys: observations.keys.buffer_arg(),
                actors,
            },
        );
        let order = observations.sort(device, u32::BITS - actors.leading_zeros());
        [ObservationPass::Partials, ObservationPass::Totals]
            .into_iter()
            .for_each(|pass| {
                FoldObservations::launch_tiled(
                    device,
                    Tiling::whole(ITEMS, records, MAX_WORKGROUP_SIZE),
                    |_| FoldObservationsInputLaunch {
                        feedback: self.world.market.work.feedback.buffer_arg(),
                        groups: observations.buffer.buffer_arg(),
                        items: order.items,
                        region: order.region,
                        actors,
                        pass,
                    },
                )
            });
    }
}

pub struct FeedbackJournal<'a> {
    world: &'a mut World,
}

impl<'a> FeedbackJournal<'a> {
    pub(crate) fn new(world: &'a mut World) -> Self {
        Self { world }
    }

    pub fn record_feedback(
        &mut self,
        count: usize,
        parameters: &EconomyParameters,
        origin: FeedbackOrigin,
    ) -> Result<()> {
        let order = FeedbackOrder::of(parameters);
        let tile = FeedbackTile::of(order, self.world.device.workgroup());
        let tiles = tile.tiles(count);
        self.reserve_journal(tile.words(count))?;
        let device = &self.world.device;
        let config = &self.world.economy.config;
        let journal = &self.world.market.work.journal;
        let staples = StapleRequests::of(config.store_network, parameters.market);
        let tiling = || Tiling::whole(ITEMS, tiles * tile.lanes as usize, tile.lanes);
        RecordFeedback::launch_tiled(device, tiling(), |_| RecordFeedbackInputLaunch {
            state: self.world.economy.state.buffer_arg(),
            actors: self.world.economy.actors.buffer_arg(),
            config: config.launch(),
            tables: config.tables(),
            requests: self.world.market.searches.requests.buffer_arg(),
            proposals: self.world.market.work.proposals.buffer_arg(),
            outcomes: self.world.market.work.scratch.buffer_arg(),
            feedback: self.world.market.work.feedback.buffer_arg(),
            control: self.world.economy.control.buffer_arg(),
            journal: journal.buffer_arg(),
            tiles: tiles as u32,
            ids: count as u32,
            parameters: parameters.launch(),
            origin,
            order,
            tile,
            staples,
        });
        FoldFeedback::launch_tiled(device, tiling(), |_| FoldFeedbackInputLaunch {
            feedback: self.world.market.work.feedback.buffer_arg(),
            journal: journal.buffer_arg(),
            tiles: tiles as u32,
            actors: config.actors,
            origin,
            order,
            tile,
            stores: config.store_network,
            staples,
        });
        Ok(())
    }

    pub(crate) fn reserve_journal(&mut self, words: usize) -> Result<()> {
        match self.world.market.work.journal.meta.num_elements() >= words {
            true => Ok(()),
            false => {
                self.world
                    .device
                    .admit("market feedback journal", (words * WORD_BYTES) as u64)?;
                self.world.market.work.journal = self.world.device.empty(words);
                Ok(())
            }
        }
    }
}
