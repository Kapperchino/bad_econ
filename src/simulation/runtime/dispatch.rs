use crate::domain::{Good, Market, Phase};
use crate::simulation::capabilities::Backend;
use crate::simulation::system::{LaunchShape, System};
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
        DeviceEconomy {
            device: &self.device,
            state: &self.state,
            actors: &self.actors,
            config: &self.config,
        }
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
                index: match market != Market::Input(crate::domain::Good::Grain)
                    || self.clock.matching_round < MATCHING_ROUNDS
                {
                    true => {
                        u64::from(market.code()) * MATCHING_ROUNDS as u64
                            + self.clock.matching_round as u64
                    }
                    false => {
                        ((u64::from(market.code()) + 1) << 32) | self.clock.matching_round as u64
                    }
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
            spatial: &self.spatial,
            proposals: &self.market.work.proposals,
            events: &self.market.work.scratch,
            control: &self.control,
        }
    }

    pub(in crate::simulation) fn economy(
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
        let spatial = match stage {
            EconomyStage::RecordFeedback => &self.market.searches.requests,
            _ => &self.spatial,
        };
        let buffers = EconomyBuffers {
            spatial,
            control: &self.market.work.feedback,
            ..self.market_buffers()
        };
        match (
            stage,
            parameters.discovery,
            self.device.capabilities.backend,
            count,
        ) {
            (EconomyStage::RecordFeedback, Discovery::Indexed, Backend::Metal, 4096..) => {
                let groups = count.div_ceil(self.device.workgroup as usize).min(256);
                crate::simulation::economy::FeedbackBlocks::launch(
                    &self.device,
                    LaunchShape::groups(&self.device, groups as u32),
                    buffers.launch_input(stage, parameters),
                );
            }
            _ => buffers.run(stage, count, parameters),
        }
    }
}
