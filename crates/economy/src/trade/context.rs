use super::{BidRequest, MarketFreight, MarketTurn, MatchingRound, Provisioning};
use crate::{
    EconomyStage, buffers::EconomyBuffers, market::producer_bids::SellerDirectory,
    parameters::EconomyParameters, policy::MATCHING_ROUNDS, world::World,
};
use anyhow::{Context, Result};
use bad_econ_compute::parallel;
use bad_econ_domain::{Good, Market, Phase, food::FoodIncome};
use burn_wgpu::CubeTensor;

pub struct MarketContext<'a> {
    world: &'a World,
}

impl<'a> MarketContext<'a> {
    pub(crate) fn new(world: &'a World) -> Self {
        Self { world }
    }

    pub(crate) fn parameters(
        &self,
        phase: Phase,
        market: Market,
        count: usize,
        round: MatchingRound,
        provisioning: Provisioning,
    ) -> Result<EconomyParameters> {
        let day = self.world.clock.kernel_day()?;
        match phase {
            Phase::Audit => (),
            _ => {
                let _ = day
                    .checked_add(self.world.scenario.ring() as u32 + 1)
                    .context("delivery date capacity exhausted")?;
            }
        }
        Ok(EconomyParameters {
            day,
            matching_round: round.parameter(provisioning),
            settlement_rotation: (bad_econ_domain::arithmetic::DrawKey {
                seed: self.world.scenario.config().seed,
                day: self.world.clock.day,
                phase: phase as u32,
                subject: bad_econ_domain::arithmetic::DrawSubject::Market,
                purpose: bad_econ_domain::arithmetic::DrawPurpose::SettlementRotation,
                index: match (market, round.index()) {
                    (Market::Input(Good::Grain), index @ MATCHING_ROUNDS..) => {
                        ((u64::from(market.code()) + 1) << 32) | index as u64
                    }
                    (_, index) => u64::from(market.code()) * MATCHING_ROUNDS as u64 + index as u64,
                },
            }
            .draw()
                % self.world.metadata.actors.len().max(1) as u64)
                as u32,
            good: match market {
                Market::Input(good) | Market::Consumer(good) => good as u32,
                Market::Household => Good::Bread as u32,
                _ => 0,
            },
            count: count as u32,
            ..EconomyParameters::new(
                parallel::ScanMode::new(&self.world.device),
                phase,
                market.into(),
            )
        })
    }

    pub fn phase_parameters(
        &self,
        phase: Phase,
        market: Market,
        count: usize,
    ) -> Result<EconomyParameters> {
        self.parameters(
            phase,
            market,
            count,
            MatchingRound::LAST,
            Provisioning::Standard,
        )
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn first_round_parameters(
        &self,
        phase: Phase,
        market: Market,
        count: usize,
    ) -> Result<EconomyParameters> {
        self.parameters(
            phase,
            market,
            count,
            MatchingRound::FIRST,
            Provisioning::Standard,
        )
    }

    pub(super) fn turn_parameters(&self, turn: MarketTurn) -> Result<EconomyParameters> {
        self.parameters(
            turn.phase,
            turn.market,
            self.world.metadata.actors.len(),
            turn.round,
            turn.provisioning,
        )
    }

    pub fn market_buffers(&self) -> EconomyBuffers<'a> {
        EconomyBuffers {
            economy: self.world.gpu(),
            spatial: &self.world.economy.spatial,
            proposals: &self.world.market.work.proposals,
            events: &self.world.market.work.scratch,
            control: &self.world.economy.control,
        }
    }

    pub fn run_stage(
        &self,
        entry: EconomyStage,
        count: usize,
        parameters: &EconomyParameters,
        output: &CubeTensor,
    ) {
        EconomyBuffers {
            proposals: output,
            events: &self.world.market.work.events,
            ..self.market_buffers()
        }
        .run(entry, count, parameters);
    }

    pub(crate) fn collect_producer_bids(&self, market: Market, request: BidRequest) -> Result<()> {
        SellerDirectory::for_market(
            self.world.economy.config.commercial_networks,
            market,
            self.world.economy.config.home_production,
        )
        .map_or(Ok(()), |sellers| {
            let parameters = match request {
                BidRequest::Open(turn) => self.turn_parameters(turn)?,
                BidRequest::Continue(parameters) => parameters,
            };
            self.world.economy.config.producer_bids.collect(
                self.world.gpu(),
                &self.world.economy.spatial,
                &self.world.economy.control,
                &parameters,
                request.round(),
                sellers,
            );
            Ok(())
        })
    }

    pub(super) fn matching_rounds(&self, market: Market) -> usize {
        match market {
            Market::Input(Good::Grain) => self.world.economy.config.grain_rounds as usize,
            Market::Input(good) | Market::Consumer(good)
                if self.world.economy.config.food.income == FoodIncome::PurchasingPower
                    && !matches!(
                        good,
                        Good::Grain
                            | Good::Flour
                            | Good::Bread
                            | Good::Coal
                            | Good::Wood
                            | Good::Construction
                    ) =>
            {
                match market {
                    Market::Input(_) => 1,
                    _ => 2,
                }
            }
            _ => MATCHING_ROUNDS,
        }
    }

    pub(super) fn market_freight(&self, market: Market) -> MarketFreight {
        match (self.world.scenario.config().railway.companies.len(), market) {
            (0, _) | (_, Market::Input(Good::Construction)) => MarketFreight::Unrailed,
            (_, Market::Input(_)) => MarketFreight::Railed,
            _ => MarketFreight::Unrailed,
        }
    }
}
