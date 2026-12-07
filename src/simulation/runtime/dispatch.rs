use crate::domain::{Good, Market, Phase};
use crate::simulation::{
    DeviceEconomy, Simulation,
    economy::{
        EconomyStage,
        parameters::{self, Discovery, EconomyParameters},
        policy::MATCHING_ROUNDS,
    },
    market::{MarketExecution, Provisioning},
    parallel,
    storage::buffers::EconomyBuffers,
};
use anyhow::{Context, Result};
use burn_wgpu::CubeTensor;

impl Simulation {
    pub(in crate::simulation) fn gpu(&self) -> DeviceEconomy<'_> {
        self.economy.view(&self.device)
    }

    pub(in crate::simulation) fn parameters(
        &self,
        phase: Phase,
        market: Market,
        offset: usize,
        count: usize,
    ) -> Result<EconomyParameters> {
        let day = u32::try_from(self.clock.day).context("day identity capacity exhausted")?;
        match phase {
            Phase::Audit => (),
            _ => {
                let _ = day
                    .checked_add(self.scenario.ring() as u32 + 1)
                    .context("delivery date capacity exhausted")?;
            }
        }
        Ok(EconomyParameters {
            clock: crate::simulation::economy::parameters::MarketClock::Scalars,
            commercial_metrics: crate::simulation::economy::configuration::Feature::Disabled,
            scan: parallel::ScanMode::new(&self.device),
            empty_orders: parameters::EmptyOrderMode::Settle,
            day,
            matching_round: match self.modes.provisioning {
                Provisioning::Standard | Provisioning::Nonfuel { .. } => {
                    self.clock.matching_round as u32
                }
                Provisioning::Minimum => 0,
                Provisioning::Choice => MATCHING_ROUNDS as u32 - 1,
            },
            settlement_rotation: (crate::arithmetic::DrawKey {
                seed: self.scenario.config().seed,
                day: self.clock.day,
                phase: phase as u32,
                actor: 0,
                purpose: crate::arithmetic::DrawPurpose::SettlementRotation.word(),
                index: if market != Market::Input(crate::domain::Good::Grain)
                    || self.clock.matching_round < MATCHING_ROUNDS
                {
                    u64::from(market.code()) * MATCHING_ROUNDS as u64
                        + self.clock.matching_round as u64
                } else {
                    ((u64::from(market.code()) + 1) << 32) | self.clock.matching_round as u64
                },
            }
            .draw()
                % self.metadata.actors.len().max(1) as u64) as u32,
            phase,
            market: market.into(),
            good: match market {
                Market::Input(good) | Market::Consumer(good) => good as u32,
                Market::Household => Good::Bread as u32,
                _ => 0,
            },
            discovery: match self.modes.market_execution {
                MarketExecution::Grouped => Discovery::Indexed,
                #[cfg(test)]
                MarketExecution::Original => Discovery::Original,
                #[cfg(test)]
                MarketExecution::Reference => Discovery::Linear,
            },
            offset: offset as u32,
            count: count as u32,
            status_start: 0,
            sort_source: 0,
            sort_width: 0,
            sort_count: 0,
        })
    }
    pub(in crate::simulation) fn market_buffers(&self) -> EconomyBuffers<'_> {
        EconomyBuffers {
            economy: self.gpu(),
            spatial: &self.economy.spatial,
            proposals: &self.market.work.proposals,
            events: &self.market.work.scratch,
            control: &self.economy.control,
        }
    }

    pub(in crate::simulation) fn run_stage(
        &self,
        entry: EconomyStage,
        count: usize,
        parameters: &EconomyParameters,
        output: &CubeTensor,
    ) {
        EconomyBuffers {
            proposals: output,
            events: &self.market.work.events,
            ..self.market_buffers()
        }
        .run(entry, count, parameters);
    }

    pub(in crate::simulation) fn feedback_operation(
        &self,
        stage: EconomyStage,
        count: usize,
        parameters: &EconomyParameters,
    ) {
        match stage {
            EconomyStage::RecordFeedback => self.record_feedback(
                count,
                parameters,
                crate::simulation::orders::FeedbackOrigin::Header,
            ),
            _ => EconomyBuffers {
                control: &self.market.work.feedback,
                ..self.market_buffers()
            }
            .run(stage, count, parameters),
        }
    }

    pub(in crate::simulation) fn record_feedback(
        &self,
        count: usize,
        parameters: &EconomyParameters,
        origin: crate::simulation::orders::FeedbackOrigin,
    ) {
        use crate::simulation::economy::market::feedback::{
            FeedbackOrder, FeedbackTile, FoldFeedback, FoldFeedbackInputLaunch, RecordFeedback,
            RecordFeedbackInputLaunch, staple_tracking,
        };
        use crate::simulation::system::{AsBufferArg, ITEMS, System, Tiling};
        let device = &self.device;
        let config = &self.economy.config;
        let order = FeedbackOrder::of(parameters);
        let tile = FeedbackTile::of(order, device.workgroup);
        let tiles = tile.tiles(count);
        let words = tile.words(count);
        let journal = match self.market.work.journal.meta.num_elements() >= words {
            true => self.market.work.journal.clone(),
            false => device.empty(words),
        };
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
        });
        FoldFeedback::launch_tiled(device, tiling(), |_| FoldFeedbackInputLaunch {
            feedback: self.market.work.feedback.buffer_arg(),
            journal: journal.buffer_arg(),
            tiles: tiles as u32,
            actors: config.actors,
            origin,
            order,
            tile,
            stores: config.separate_stores,
            tracking: staple_tracking(
                parameters.discovery,
                config.separate_stores,
                parameters.market,
            ),
        });
    }
}
