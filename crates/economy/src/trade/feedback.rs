use super::{Markets, MarketsRef};
use super::{MatchingRound, Provisioning};
use crate::{
    EconomyStage,
    buffers::EconomyBuffers,
    flags::MarketFlag,
    market::{
        feedback::{
            FeedbackOrder, FeedbackTile, FoldFeedbackInput, FoldFeedbackInputLaunch,
            FoldObservationsInput, FoldObservationsInputLaunch, ObservationInput,
            ObservationInputLaunch, RecordFeedbackInput, RecordFeedbackInputLaunch, StapleRequests,
            carry_staple_totals, fixed_words, fold_order_feedback, fold_staple_totals,
            publish_staple_observations, record_capacity, record_order_feedback, record_start,
        },
        orders::FeedbackOrigin,
    },
    parameters::EconomyParameters,
};
use anyhow::Result;
use bad_econ_compute::{
    gpu::{device::MAX_WORKGROUP_SIZE, tensor::word_slice},
    parallel::group::KeyGroups,
    system::{AsBufferArg, ITEMS, Tiling, word_count},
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

    pub(crate) fn publish_staple_observations(&self) -> Result<()> {
        let host = self.markets.world.hosted()?;
        let device = host.device();
        let feedback = &self.markets.runtime.market.work.feedback;
        let actors = host.config().actors;
        let records = record_capacity(word_count(feedback), actors as usize);
        let observations =
            KeyGroups::reusing(device, &self.markets.runtime.market.work.journal, records);
        host.dispatch::<_, ObservationInput>(
            publish_staple_observations,
            Tiling::whole(ITEMS, records, device.workgroup()),
            |_| ObservationInputLaunch {
                feedback: feedback.buffer_arg(),
                keys: observations.keys.buffer_arg(),
                actors,
            },
        );
        let order = observations.sort(device, u32::BITS - actors.leading_zeros());
        let tiling = || Tiling::whole(ITEMS, records, MAX_WORKGROUP_SIZE);
        let input = || FoldObservationsInputLaunch {
            feedback: feedback.buffer_arg(),
            groups: observations.buffer.buffer_arg(),
            items: order.items,
            region: order.region,
            actors,
        };
        host.dispatch::<_, FoldObservationsInput>(carry_staple_totals, tiling(), |_| input());
        host.dispatch::<_, FoldObservationsInput>(fold_staple_totals, tiling(), |_| input());
        Ok(())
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
        let host = self.markets.world.hosted()?;
        let config = host.config();
        let work = &self.markets.runtime.market.work;
        let staples = StapleRequests::of(config.store_network, parameters.market);
        let tiling = || Tiling::whole(ITEMS, tiles * tile.lanes as usize, tile.lanes);
        host.dispatch::<_, RecordFeedbackInput>(record_order_feedback, tiling(), |_| {
            RecordFeedbackInputLaunch {
                tables: config.tables(),
                requests: self.markets.runtime.market.searches.requests.buffer_arg(),
                proposals: work.proposals.buffer_arg(),
                outcomes: work.scratch.buffer_arg(),
                feedback: work.feedback.buffer_arg(),
                journal: work.journal.buffer_arg(),
                tiles: tiles as u32,
                ids: count as u32,
                parameters: parameters.launch(),
                origin,
                order,
                tile,
                staples,
            }
        });
        host.dispatch::<_, FoldFeedbackInput>(fold_order_feedback, tiling(), |_| {
            FoldFeedbackInputLaunch {
                feedback: work.feedback.buffer_arg(),
                journal: work.journal.buffer_arg(),
                tiles: tiles as u32,
                actors: config.actors,
                origin,
                order,
                tile,
                stores: config.store_network,
                staples,
            }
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
