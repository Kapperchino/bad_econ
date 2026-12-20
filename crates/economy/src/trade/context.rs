use super::MarketsRef;
use super::{MarketTurn, MatchingRound, Provisioning};
use crate::{
    market::producer_bids::SellerDirectory, parameters::EconomyParameters, policy::MATCHING_ROUNDS,
};
use anyhow::{Context, Result};
use bad_econ_core::stream::StreamStore;
use bad_econ_domain::{Good, Market, Phase};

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
            ..EconomyParameters::new(market.into())
        })
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn first_round_parameters(
        &self,
        phase: Phase,
        market: Market,
    ) -> Result<EconomyParameters> {
        self.parameters(phase, market, MatchingRound::FIRST, Provisioning::Standard)
    }

    pub(super) fn turn_parameters(&self, turn: MarketTurn) -> Result<EconomyParameters> {
        self.parameters(turn.phase, turn.market, turn.round, turn.provisioning)
    }

    pub(crate) fn collect_producer_bids(&self, turn: MarketTurn) -> Result<Option<StreamStore>> {
        SellerDirectory::for_market(
            self.markets.world.economy.config.commercial_networks,
            turn.market,
            self.markets.world.economy.config.home_production,
        )
        .map_or(Ok(None), |sellers| {
            let parameters = self.turn_parameters(turn)?;
            crate::market::producer_bids::collect(
                self.markets.world.hosted()?,
                super::joint::ground(self.markets),
                &parameters,
                sellers,
                self.markets.runtime.network_activity,
            )
        })
    }
}
