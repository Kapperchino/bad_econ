use super::{Markets, MarketsRef};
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
            fixed_words, record_capacity, record_start,
        },
        orders::FeedbackOrigin,
    },
    parameters::EconomyParameters,
};
use anyhow::Result;
use bad_econ_compute::{
    gpu::{device::MAX_WORKGROUP_SIZE, tensor::word_slice},
    parallel::group::KeyGroups,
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
    markets: MarketsRef<'a>,
}

impl<'a> FeedbackStages<'a> {
    pub(crate) fn new(markets: MarketsRef<'a>) -> Self {
        Self { markets }
    }

    pub(crate) fn retail_feedback(
        &self,
        market: Market,
        round: MatchingRound,
        provisioning: Provisioning,
    ) -> Result<()> {
        let parameters = self.markets.context().parameters(
            Phase::ProvisionPurchase,
            market,
            self.markets.world.metadata.actors.len(),
            round,
            provisioning,
        )?;
        self.feedback_operation(
            EconomyStage::RetailOrders,
            self.markets.world.metadata.actors.len()
                - self.markets.world.economy.config.first_firm as usize,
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
            control: &self.markets.runtime.market.work.feedback,
            ..self.markets.context().market_buffers()
        }
        .run(stage, count, parameters)
    }

    pub(crate) fn staple_requests(&self, market: Market) -> StapleRequests {
        StapleRequests::of(
            self.markets.world.economy.config.store_network,
            MarketFlag::from(market),
        )
    }

    pub(crate) fn clear_staple_observations(&self) {
        let actors = self.markets.world.economy.config.actors as usize;
        let reset = word_slice(
            &self.markets.runtime.market.work.feedback,
            fixed_words(actors),
            record_start(actors) - fixed_words(actors),
        );
        self.markets.world.device.clear(&reset);
    }

    pub(crate) fn publish_staple_observations(&self) {
        let device = &self.markets.world.device;
        let actors = self.markets.world.economy.config.actors;
        let records = record_capacity(
            word_count(&self.markets.runtime.market.work.feedback),
            actors as usize,
        );
        let observations =
            KeyGroups::reusing(device, &self.markets.runtime.market.work.journal, records);
        PublishStapleObservations::launch_tiled(
            device,
            Tiling::whole(ITEMS, records, device.workgroup()),
            |_| ObservationInputLaunch {
                feedback: self.markets.runtime.market.work.feedback.buffer_arg(),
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
                        feedback: self.markets.runtime.market.work.feedback.buffer_arg(),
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
    markets: Markets<'a>,
}

impl<'a> FeedbackJournal<'a> {
    pub(crate) fn new(markets: Markets<'a>) -> Self {
        Self { markets }
    }

    pub fn record_feedback(
        &mut self,
        count: usize,
        parameters: &EconomyParameters,
        origin: FeedbackOrigin,
    ) -> Result<()> {
        let order = FeedbackOrder::of(parameters);
        let tile = FeedbackTile::of(order, self.markets.world.device.workgroup());
        let tiles = tile.tiles(count);
        self.reserve_journal(tile.words(count))?;
        let device = &self.markets.world.device;
        let config = &self.markets.world.economy.config;
        let journal = &self.markets.runtime.market.work.journal;
        let staples = StapleRequests::of(config.store_network, parameters.market);
        let tiling = || Tiling::whole(ITEMS, tiles * tile.lanes as usize, tile.lanes);
        RecordFeedback::launch_tiled(device, tiling(), |_| RecordFeedbackInputLaunch {
            state: self.markets.world.economy.state.buffer_arg(),
            actors: self.markets.world.economy.actors.buffer_arg(),
            config: config.launch(),
            tables: config.tables(),
            requests: self.markets.runtime.market.searches.requests.buffer_arg(),
            proposals: self.markets.runtime.market.work.proposals.buffer_arg(),
            outcomes: self.markets.runtime.market.work.scratch.buffer_arg(),
            feedback: self.markets.runtime.market.work.feedback.buffer_arg(),
            control: self.markets.world.economy.control.buffer_arg(),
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
            feedback: self.markets.runtime.market.work.feedback.buffer_arg(),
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
        self.markets
            .runtime
            .market
            .reserve_journal(&self.markets.world.device, words)
    }
}
