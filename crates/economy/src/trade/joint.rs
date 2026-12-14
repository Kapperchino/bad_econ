use super::{MarketRound, MarketTurn, Markets, MarketsRef, MatchingRound, Provisioning};
use crate::{
    market::{
        alarms::Alarms,
        assignment::{Assignment, Buyers, Introduced, JointMarkets},
        manifest::Carried,
        producer_bids::{self, BidMarket, SellerDirectory},
        purses::{BuyerRows, Purses},
    },
    parameters::EconomyParameters,
    subsystem::Trace,
    transport::NetworkActivity,
};
use anyhow::Result;
use bad_econ_core::operator::Room;
use bad_econ_domain::{Good, Market};

pub(super) struct JointProvision {
    side: Buyers,
    markets: Vec<Market>,
}

impl JointProvision {
    pub(super) fn pantry(markets: &[Market]) -> Self {
        Self::of(Buyers::Shoppers, markets, |market| {
            matches!(market, Market::Input(Good::Grain | Good::Flour))
        })
    }

    pub(super) fn inputs(markets: &[Market]) -> Self {
        Self::of(
            Buyers::Firms,
            markets,
            |market| matches!(market, Market::Input(good) if good != Good::Construction),
        )
    }

    pub(super) fn consumers(markets: &[Market]) -> Self {
        Self::of(
            Buyers::Shoppers,
            markets,
            |market| matches!(market, Market::Consumer(good) if !matches!(good, Good::Coal | Good::Wood)),
        )
    }

    fn of(side: Buyers, markets: &[Market], joins: impl Fn(Market) -> bool) -> Self {
        Self {
            side,
            markets: markets
                .iter()
                .copied()
                .filter(|&market| joins(market))
                .collect(),
        }
    }

    fn buyers(&self, markets: MarketsRef<'_>) -> BuyerRows {
        let config = &markets.world.economy.config;
        match self.side {
            Buyers::Shoppers => BuyerRows::homes(config),
            Buyers::Firms => BuyerRows::firms(config),
        }
    }

    pub(super) fn clear(&self, markets: &mut Markets<'_>, trace: Trace) -> Result<()> {
        let opening = self.parameters(markets.shared(), trace, MatchingRound::FIRST)?;
        let closing = self.parameters(markets.shared(), trace, MatchingRound::LAST)?;
        let alarms = Alarms::new(&markets.world.device, self.markets.len());
        let purses = Purses::shared(
            &markets.world.hosted()?,
            &markets.world.economy.spatial,
            self.buyers(markets.shared()),
            &opening,
            &alarms,
        );
        let assignments = self.assign(markets.shared(), trace, &opening, &purses, &alarms)?;
        self.settle(markets, trace, &closing, &purses, &assignments)?;
        self.report_unmet(markets.shared(), &closing, &assignments, &alarms)?;
        alarms.sound(&markets.world.hosted()?);
        self.restock_dealers(markets.shared(), &closing, &purses)
    }

    fn report_unmet(
        &self,
        markets: MarketsRef<'_>,
        parameters: &[EconomyParameters],
        assignments: &[Assignment],
        alarms: &Alarms,
    ) -> Result<()> {
        let host = markets.world.hosted()?;
        let purses = Assignment::purses_left(&host, assignments);
        let unmet = assignments
            .iter()
            .zip(parameters)
            .enumerate()
            .map(|(stand, (assignment, parameters))| {
                assignment.unmet(&host, parameters, &purses, &alarms.of(stand))
            })
            .collect::<Vec<_>>();
        self.markets
            .iter()
            .zip(&unmet)
            .try_for_each(|(&market, unmet)| {
                unmet.report(&host, &markets.runtime.market.work.feedback);
                record_orders(markets, market)
            })
    }

    fn parameters(
        &self,
        markets: MarketsRef<'_>,
        trace: Trace,
        round: MatchingRound,
    ) -> Result<Vec<EconomyParameters>> {
        self.markets
            .iter()
            .map(|&market| {
                markets
                    .context()
                    .turn_parameters(turn(market, trace, round))
            })
            .collect()
    }

    fn assign(
        &self,
        markets: MarketsRef<'_>,
        trace: Trace,
        parameters: &[EconomyParameters],
        purses: &Purses,
        alarms: &Alarms,
    ) -> Result<Vec<Assignment>> {
        let sellers = self
            .markets
            .iter()
            .map(|&market| {
                let turn = turn(market, trace, MatchingRound::FIRST);
                Ok(MarketRound::new(markets, turn)?
                    .preparation()
                    .sellers(markets))
            })
            .collect::<Result<Vec<_>>>()?;
        let firms = BuyerRows::firms(&markets.world.economy.config);
        let room = Room::new(
            &markets.world.device,
            firms.count,
            sellers
                .iter()
                .map(|sellers| firms.first - sellers.first)
                .collect(),
        );
        Assignment::together(
            &markets.world.hosted()?,
            &JointMarkets {
                side: self.side,
                buyers: self.buyers(markets),
                markets: parameters,
                purses,
                alarms,
                sellers: &sellers,
                room: &room,
            },
        )
    }

    fn settle(
        &self,
        markets: &mut Markets<'_>,
        trace: Trace,
        parameters: &[EconomyParameters],
        purses: &Purses,
        assignments: &[Assignment],
    ) -> Result<()> {
        let (strangers, carried) = {
            let host = markets.world.hosted()?;
            let assigned = assignments.iter().zip(parameters).collect::<Vec<_>>();
            let strangers = assigned
                .iter()
                .map(|(assignment, parameters)| assignment.strangers(&host, parameters))
                .collect::<Vec<_>>();
            let carried = match (self.side, markets.runtime.modes.network_activity) {
                (Buyers::Firms, NetworkActivity::Active) => Assignment::carried(&host, &assigned)?,
                _ => Vec::new(),
            };
            assigned.iter().zip(&self.markets).try_for_each(
                |((assignment, parameters), &market)| {
                    assignment
                        .book()
                        .iter()
                        .for_each(|book| assignment.post(&host, parameters, book));
                    record_orders(markets.shared(), market)
                },
            )?;
            (strangers, carried)
        };
        let parts = assignments
            .iter()
            .zip(parameters)
            .zip(&carried)
            .filter_map(|((assignment, parameters), carried)| {
                carried
                    .as_ref()
                    .and_then(|carried| assignment.carriage(parameters, carried))
            })
            .collect::<Vec<_>>();
        let manifest = Carried::manifest(&markets.world.hosted()?, &parts);
        self.markets
            .first()
            .zip(manifest)
            .map_or(Ok(()), |(&market, manifest)| {
                markets
                    .clearing()
                    .consign_trades(turn(market, trace, MatchingRound::LAST), &manifest)
            })?;
        let introduced = assignments
            .iter()
            .zip(parameters)
            .zip(&strangers)
            .enumerate()
            .filter_map(|(market, ((assignment, parameters), strangers))| {
                strangers.as_ref().map(|introductions| Introduced {
                    market,
                    assignment,
                    parameters,
                    introductions,
                })
            })
            .collect::<Vec<_>>();
        Assignment::introduce(&markets.world.hosted()?, purses, &introduced)
    }

    fn restock_dealers(
        &self,
        markets: MarketsRef<'_>,
        parameters: &[EconomyParameters],
        purses: &Purses,
    ) -> Result<()> {
        let config = &markets.world.economy.config;
        let bids = self
            .markets
            .iter()
            .zip(parameters)
            .enumerate()
            .filter(|(_, (market, _))| {
                self.side == Buyers::Firms && **market != Market::Input(Good::Grain)
            })
            .filter_map(|(index, (&market, parameters))| {
                SellerDirectory::for_market(
                    config.commercial_networks,
                    market,
                    config.home_production,
                )
                .map(|sellers| BidMarket {
                    market: index,
                    parameters,
                    sellers,
                })
            })
            .collect::<Vec<_>>();
        producer_bids::collect_together(
            &markets.world.hosted()?,
            &markets.world.economy.spatial,
            purses,
            &bids,
            |bid| record_orders(markets, self.markets[bid.market]),
        )
    }
}

pub(super) fn collect_grain(markets: MarketsRef<'_>, trace: Trace) -> Result<()> {
    let grain = Market::Input(Good::Grain);
    markets
        .context()
        .collect_producer_bids(turn(grain, trace, MatchingRound::FIRST))?;
    record_orders(markets, grain)
}

fn record_orders(markets: MarketsRef<'_>, market: Market) -> Result<()> {
    markets
        .feedback()
        .retail_feedback(market, MatchingRound::LAST, Provisioning::Standard)
}

fn turn(market: Market, trace: Trace, round: MatchingRound) -> MarketTurn {
    MarketTurn::provision(market, trace, round, Provisioning::Standard)
}
