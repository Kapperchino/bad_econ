use super::MarketsRef;
use super::{BidRequest, MarketTurn, MatchingRound, Provisioning};
use crate::{
    EconomyStage,
    buffers::EconomyBuffers,
    market::producer_bids::SellerDirectory,
    parameters::EconomyParameters,
    policy::MATCHING_ROUNDS,
    routing::Modes,
    transport::{BookingPlan, TransportRuntime},
};
use anyhow::{Context, Result};
use bad_econ_compute::parallel;
use bad_econ_domain::{Good, Market, Phase, food::FoodIncome};
use burn_wgpu::CubeTensor;

pub struct MarketContext<'a> {
    markets: MarketsRef<'a>,
}

impl<'a> MarketContext<'a> {
    pub(crate) fn new(markets: MarketsRef<'a>) -> Self {
        Self { markets }
    }

    pub(crate) fn parameters(
        &self,
        phase: Phase,
        market: Market,
        count: usize,
        round: MatchingRound,
        provisioning: Provisioning,
    ) -> Result<EconomyParameters> {
        let day = self.markets.world.clock.kernel_day()?;
        match phase {
            Phase::Audit => (),
            _ => {
                let _ = day
                    .checked_add(self.markets.world.scenario.ring() as u32 + 1)
                    .context("delivery date capacity exhausted")?;
            }
        }
        Ok(EconomyParameters {
            day,
            matching_round: round.parameter(provisioning),
            settlement_rotation: (bad_econ_domain::arithmetic::DrawKey {
                seed: self.markets.world.scenario.config().seed,
                day: self.markets.world.clock.day,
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
                % self.markets.world.metadata.actors.len().max(1) as u64)
                as u32,
            good: match market {
                Market::Input(good) | Market::Consumer(good) => good as u32,
                Market::Household => Good::Bread as u32,
                _ => 0,
            },
            count: count as u32,
            ..EconomyParameters::new(
                parallel::ScanMode::new(&self.markets.world.device),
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
            self.markets.world.metadata.actors.len(),
            turn.round,
            turn.provisioning,
        )
    }

    pub fn market_buffers(&self) -> EconomyBuffers<'a> {
        EconomyBuffers {
            economy: self.markets.world.gpu(),
            spatial: &self.markets.world.economy.spatial,
            proposals: &self.markets.runtime.market.work.proposals,
            events: &self.markets.runtime.market.work.scratch,
            control: &self.markets.world.economy.control,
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
            events: &self.markets.runtime.market.work.events,
            ..self.market_buffers()
        }
        .run(entry, count, parameters);
    }

    pub(crate) fn collect_producer_bids(&self, market: Market, request: BidRequest) -> Result<()> {
        SellerDirectory::for_market(
            self.markets.world.economy.config.commercial_networks,
            market,
            self.markets.world.economy.config.home_production,
        )
        .map_or(Ok(()), |sellers| {
            let parameters = match request {
                BidRequest::Open(turn) => self.turn_parameters(turn)?,
                BidRequest::Continue(parameters) => parameters,
            };
            crate::market::producer_bids::collect(
                &self.markets.world.economy.config.producer_bids,
                self.markets.world.gpu(),
                &self.markets.world.economy.spatial,
                &self.markets.world.economy.control,
                &parameters,
                request.round(),
                sellers,
            );
            Ok(())
        })
    }

    pub(super) fn matching_rounds(&self, market: Market) -> usize {
        match market {
            Market::Input(Good::Grain) => self.markets.world.economy.config.grain_rounds as usize,
            Market::Input(good) | Market::Consumer(good)
                if self.markets.world.economy.config.food.income == FoodIncome::PurchasingPower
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

    pub(super) fn market_booking(&self, market: Market) -> BookingPlan {
        match (Modes::booking(&self.markets.world.scenario), market) {
            (BookingPlan::Skipped, _) | (_, Market::Input(Good::Construction)) => {
                BookingPlan::Skipped
            }
            (_, Market::Input(_)) => BookingPlan::Booked,
            _ => BookingPlan::Skipped,
        }
    }
}
