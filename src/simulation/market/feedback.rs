use super::{MarketRound, MatchingRound, Provisioning};
use crate::domain::{Market, Phase};
use crate::simulation::{
    Simulation,
    economy::{
        EconomyStage,
        buffers::EconomyBuffers,
        flags::MarketFlag,
        market::{
            feedback::{
                FeedbackOrder, FeedbackTile, FoldFeedback, FoldFeedbackInputLaunch,
                FoldObservations, FoldObservationsInputLaunch, ObservationInputLaunch,
                ObservationPass, PublishStapleObservations, RecordFeedback,
                RecordFeedbackInputLaunch, StapleRequests, fixed_words, record_capacity,
            },
            orders::{FeedbackOrigin, FeedbackSource},
        },
        parameters::{EconomyParameters, EmptyOrderMode},
        scratch::ScratchRegion,
    },
    gpu::{device::MAX_WORKGROUP_SIZE, tensor::word_slice},
    parallel::group::KeyGroups,
    storage::layout::WORD_BYTES,
    system::{AsBufferArg, ITEMS, System, Tiling, word_count},
};
use anyhow::Result;

pub(super) enum FeedbackTiming {
    During,
    Terminal,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum MarketFeedback {
    Recorded,
    Skipped,
}

impl Simulation {
    pub(super) fn retail_feedback(
        &self,
        market: Market,
        round: MatchingRound,
        provisioning: Provisioning,
    ) -> Result<()> {
        let parameters = self.parameters(
            Phase::ProvisionPurchase,
            market,
            self.metadata.actors.len(),
            round,
            provisioning,
        )?;
        self.feedback_operation(
            EconomyStage::RetailOrders,
            self.metadata.actors.len() - self.economy.config.first_firm as usize,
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
            control: &self.market.work.feedback,
            ..self.market_buffers()
        }
        .run(stage, count, parameters)
    }

    pub(crate) fn record_feedback(
        &mut self,
        count: usize,
        parameters: &EconomyParameters,
        origin: FeedbackOrigin,
    ) -> Result<()> {
        let order = FeedbackOrder::of(parameters);
        let tile = FeedbackTile::of(order, self.device.workgroup());
        let tiles = tile.tiles(count);
        self.reserve_journal(tile.words(count))?;
        let device = &self.device;
        let config = &self.economy.config;
        let journal = &self.market.work.journal;
        let staples = StapleRequests::of(config.store_network, parameters.market);
        let tiling = || Tiling::whole(ITEMS, tiles * tile.lanes as usize, tile.lanes);
        RecordFeedback::launch_tiled(device, tiling(), |_| RecordFeedbackInputLaunch {
            state: self.economy.state.buffer_arg(),
            actors: self.economy.actors.buffer_arg(),
            config: config.launch(),
            tables: config.tables(),
            requests: self.market.searches.requests.buffer_arg(),
            proposals: self.market.work.proposals.buffer_arg(),
            outcomes: self.market.work.scratch.buffer_arg(),
            feedback: self.market.work.feedback.buffer_arg(),
            control: self.economy.control.buffer_arg(),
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
            feedback: self.market.work.feedback.buffer_arg(),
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
        match self.market.work.journal.meta.num_elements() >= words {
            true => Ok(()),
            false => {
                self.device
                    .admit("market feedback journal", (words * WORD_BYTES) as u64)?;
                self.market.work.journal = self.device.empty(words);
                Ok(())
            }
        }
    }

    pub(super) fn staple_requests(&self, market: Market) -> StapleRequests {
        StapleRequests::of(self.economy.config.store_network, MarketFlag::from(market))
    }

    pub(super) fn clear_staple_observations(&self) {
        let actors = self.economy.config.actors as usize;
        let reset = word_slice(&self.market.work.feedback, fixed_words(actors), actors + 1);
        self.device.clear(&reset);
    }

    pub(super) fn publish_staple_observations(&self) {
        let device = &self.device;
        let actors = self.economy.config.actors;
        let records = record_capacity(word_count(&self.market.work.feedback), actors as usize);
        let observations = KeyGroups::reusing(device, &self.market.work.journal, records);
        PublishStapleObservations::launch_tiled(
            device,
            Tiling::whole(ITEMS, records, device.workgroup()),
            |_| ObservationInputLaunch {
                feedback: self.market.work.feedback.buffer_arg(),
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
                        feedback: self.market.work.feedback.buffer_arg(),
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

impl MarketRound {
    pub(super) fn market_feedback(&self, simulation: &Simulation) -> MarketFeedback {
        match (self.market, self.provisioning) {
            (Market::Labor | Market::Payroll, _) | (_, Provisioning::Minimum) => {
                MarketFeedback::Skipped
            }
            (Market::Household, _) | (_, Provisioning::Choice) => MarketFeedback::Recorded,
            _ if self.round.next().index() >= simulation.matching_rounds(self.market) => {
                MarketFeedback::Recorded
            }
            _ => MarketFeedback::Skipped,
        }
    }

    pub(super) fn record_feedback(
        self,
        simulation: &mut Simulation,
        timing: FeedbackTiming,
    ) -> Result<()> {
        let source = match (
            timing,
            self.market_feedback(simulation),
            simulation.staple_requests(self.market),
        ) {
            (FeedbackTiming::Terminal, MarketFeedback::Recorded, _) => {
                Some(match self.parameters.empty_orders {
                    EmptyOrderMode::Settle => FeedbackSource::Constructed,
                    EmptyOrderMode::FeedbackOnly => FeedbackSource::Searches,
                })
            }
            (_, _, StapleRequests::Observed) => Some(FeedbackSource::ObserveStaples),
            _ => None,
        };
        source.map_or(Ok(()), |source| {
            self.record_feedback_from(simulation, source)
        })
    }

    pub(super) fn record_feedback_from(
        mut self,
        simulation: &mut Simulation,
        source: FeedbackSource,
    ) -> Result<()> {
        self.parameters.status_start = ScratchRegion::Statuses.start(self.count) as u32;
        simulation.record_feedback(
            self.count,
            &self.parameters,
            FeedbackOrigin::Boundary(source),
        )
    }
}
