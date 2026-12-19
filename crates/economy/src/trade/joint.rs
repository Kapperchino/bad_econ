use super::{MarketTurn, Markets, MarketsRef, MatchingRound, Provisioning};
use crate::{
    configuration::{Configuration, HomeProduction},
    market::{
        alarms::Alarms,
        assignment::{
            Assignment, Buyers, Homes, Introduced, JointMarkets, SellerRows, Shortfall, Unmet,
        },
        manifest::Carried,
        producer_bids::{self, BidMarket, SellerDirectory},
        purses::{Budgeted, Budgeting, BuyerRows, Purses},
    },
    parameters::EconomyParameters,
    subsystem::Trace,
    transport::NetworkActivity,
};
use anyhow::Result;
use bad_econ_core::operator::{Room, Unspent};
use bad_econ_domain::{Good, Market};

const FREEZING: u32 = 2;

fn precedence(visit: Provisioning, market: Market) -> u32 {
    match (visit, market) {
        (Provisioning::Minimum, Market::Consumer(Good::Coal | Good::Wood)) => 0,
        (_, Market::Consumer(Good::Coal | Good::Wood)) => 1,
        (_, Market::Consumer(_)) => 2,
        (_, Market::Input(Good::Construction)) => 3,
        _ => 0,
    }
}

pub(super) struct Party {
    side: Buyers,
    visit: Provisioning,
    markets: Vec<Market>,
}

struct Stalls {
    opening: Vec<EconomyParameters>,
    closing: Vec<EconomyParameters>,
    sellers: Vec<SellerRows>,
    buyers: BuyerRows,
    alarms: Alarms,
    purses: Purses,
    room: Room,
}

impl Party {
    pub(super) fn necessities(markets: &[Market], heating: u32) -> Self {
        Self::of(
            Buyers::Shoppers,
            Provisioning::Minimum,
            markets,
            |market| match market {
                Market::Consumer(Good::Coal | Good::Wood) => heating > FREEZING,
                Market::Household | Market::Input(Good::Grain | Good::Flour) => true,
                _ => false,
            },
        )
    }

    pub(super) fn comforts(markets: &[Market], heating: u32) -> Self {
        Self::of(
            Buyers::Shoppers,
            Provisioning::Choice,
            markets,
            |market| match market {
                Market::Consumer(Good::Coal | Good::Wood) => heating > 0,
                Market::Household | Market::Consumer(_) | Market::Input(Good::Construction) => true,
                _ => false,
            },
        )
    }

    pub(super) fn trade(markets: &[Market]) -> Self {
        Self::of(
            Buyers::Firms,
            Provisioning::Standard,
            markets,
            |market| matches!(market, Market::Input(good) if good != Good::Construction),
        )
    }

    pub(super) fn building(markets: &[Market]) -> Self {
        Self::of(Buyers::Firms, Provisioning::Standard, markets, |market| {
            market == Market::Input(Good::Construction)
        })
    }

    pub(super) fn of(
        side: Buyers,
        visit: Provisioning,
        markets: &[Market],
        joins: impl Fn(Market) -> bool,
    ) -> Self {
        let mut markets = markets
            .iter()
            .copied()
            .filter(|&market| joins(market))
            .collect::<Vec<_>>();
        markets.sort_by_key(|&market| precedence(visit, market));
        Self {
            side,
            visit,
            markets,
        }
    }

    pub(super) fn by_homes(self, config: &Configuration) -> Vec<Self> {
        let (circles, towns) = self
            .markets
            .into_iter()
            .partition::<Vec<_>, _>(|&market| Homes::of(config, market.into()) == Homes::Circles);
        [circles, towns]
            .into_iter()
            .filter(|markets| !markets.is_empty())
            .map(|markets| Self {
                side: self.side,
                visit: self.visit,
                markets,
            })
            .collect()
    }

    pub(super) fn clear_all(
        parties: &[Self],
        markets: &mut Markets<'_>,
        trace: Trace,
    ) -> Result<()> {
        let stalls = parties
            .iter()
            .map(|party| party.open(markets.shared(), trace))
            .collect::<Result<Vec<_>>>()?;
        let joints = parties
            .iter()
            .zip(&stalls)
            .map(|(party, stalls)| party.joint(stalls))
            .collect::<Vec<_>>();
        let assignments = Assignment::side_by_side(&markets.world.hosted()?, &joints)?;
        let settled = || parties.iter().zip(&stalls).zip(&assignments);
        settled().try_for_each(|((party, stalls), assignments)| {
            party.settle(markets, trace, stalls, assignments)
        })?;
        settled().try_for_each(|((party, stalls), assignments)| {
            party.report_unmet(markets.shared(), stalls, assignments)?;
            stalls.alarms.sound(&markets.world.hosted()?);
            party.restock_dealers(markets, trace, stalls)
        })
    }

    fn open(&self, markets: MarketsRef<'_>, trace: Trace) -> Result<Stalls> {
        let config = &markets.world.economy.config;
        let device = &markets.world.device;
        let opening = self.parameters(markets, trace, MatchingRound::FIRST)?;
        let sellers = self
            .markets
            .iter()
            .map(|&market| sellers(markets, market))
            .collect::<Vec<_>>();
        let buyers = match self.side {
            Buyers::Shoppers => BuyerRows::homes(config),
            Buyers::Firms => BuyerRows::firms(config),
        };
        let budgeted = opening
            .iter()
            .zip(self.tiers())
            .map(|(&parameters, tier)| Budgeted { parameters, tier })
            .collect::<Vec<_>>();
        let alarms = Alarms::new(device, self.markets.len());
        let purses = Purses::shared(
            &markets.world.hosted()?,
            &markets.world.economy.spatial,
            buyers,
            &budgeted,
            &alarms,
            match self.visit {
                Provisioning::Minimum => Unspent::PassedOn,
                Provisioning::Standard | Provisioning::Choice => Unspent::Kept,
            },
            match self.side {
                Buyers::Shoppers => Budgeting::ByCost,
                Buyers::Firms => Budgeting::NeedsFirst,
            },
        );
        let firms = BuyerRows::firms(config);
        let tiers = purses.tiers().to_vec();
        Ok(Stalls {
            closing: self.parameters(markets, trace, MatchingRound::LAST)?,
            opening,
            buyers,
            alarms,
            purses,
            room: Room::new(
                device,
                firms.count,
                sellers
                    .iter()
                    .map(|sellers| firms.first - sellers.first)
                    .collect(),
                &tiers,
            ),
            sellers,
        })
    }

    fn tiers(&self) -> Vec<u32> {
        let mut ranks = self
            .markets
            .iter()
            .map(|&market| precedence(self.visit, market))
            .collect::<Vec<_>>();
        let order = ranks.clone();
        ranks.dedup();
        order
            .iter()
            .map(|rank| ranks.partition_point(|other| other < rank) as u32)
            .collect()
    }

    fn joint<'a>(&self, stalls: &'a Stalls) -> JointMarkets<'a> {
        JointMarkets {
            side: self.side,
            buyers: stalls.buyers,
            markets: &stalls.opening,
            purses: &stalls.purses,
            alarms: &stalls.alarms,
            sellers: &stalls.sellers,
            room: &stalls.room,
        }
    }

    fn turn(&self, market: Market, trace: Trace, round: MatchingRound) -> MarketTurn {
        MarketTurn::provision(market, trace, round, self.visit)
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
                    .turn_parameters(self.turn(market, trace, round))
            })
            .collect()
    }

    fn returns(&self, market: Market) -> bool {
        self.visit == Provisioning::Minimum
            && matches!(
                market,
                Market::Household | Market::Consumer(Good::Coal | Good::Wood)
            )
    }

    fn report_unmet(
        &self,
        markets: MarketsRef<'_>,
        stalls: &Stalls,
        assignments: &[Assignment],
    ) -> Result<()> {
        let host = markets.world.hosted()?;
        let shortfalls = self
            .markets
            .iter()
            .zip(assignments.iter().zip(&stalls.closing))
            .enumerate()
            .filter(|(_, (market, _))| !self.returns(**market))
            .map(|(stand, (_, (assignment, parameters)))| Shortfall {
                assignment,
                parameters,
                alarm: stalls.alarms.of(stand),
            })
            .collect::<Vec<_>>();
        if !shortfalls.is_empty() {
            Unmet::of(&host, &shortfalls).report(&host, &markets.runtime.market.work.feedback);
        }
        Ok(())
    }

    fn settle(
        &self,
        markets: &mut Markets<'_>,
        trace: Trace,
        stalls: &Stalls,
        assignments: &[Assignment],
    ) -> Result<()> {
        let (strangers, carried) = {
            let host = markets.world.hosted()?;
            let assigned = assignments.iter().zip(&stalls.closing).collect::<Vec<_>>();
            let strangers = assigned
                .iter()
                .map(|(assignment, parameters)| assignment.strangers(&host, parameters))
                .collect::<Vec<_>>();
            let carried = match (self.side, markets.runtime.modes.network_activity) {
                (Buyers::Firms, NetworkActivity::Active) => Assignment::carried(&host, &assigned)?,
                _ => Vec::new(),
            };
            assigned
                .iter()
                .zip(&self.markets)
                .take(1)
                .filter(|((assignment, _), _)| assignment.book().is_none())
                .try_for_each(|(_, &market)| record_orders(markets.shared(), market))?;
            let feedback = &markets.runtime.market.work.feedback;
            assigned
                .iter()
                .filter_map(|(assignment, parameters)| {
                    Some((assignment, parameters, assignment.book()?))
                })
                .for_each(|(assignment, parameters, book)| {
                    assignment.post(&host, parameters, book, feedback);
                });
            (strangers, carried)
        };
        let parts = assignments
            .iter()
            .zip(&stalls.closing)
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
                    .consign_trades(self.turn(market, trace, MatchingRound::LAST), &manifest)
            })?;
        let introduced = assignments
            .iter()
            .zip(&stalls.closing)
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
        Assignment::introduce(&markets.world.hosted()?, &stalls.purses, &introduced)
    }

    fn restock_dealers(
        &self,
        markets: &mut Markets<'_>,
        trace: Trace,
        stalls: &Stalls,
    ) -> Result<()> {
        let config = &markets.world.economy.config;
        let bids = self
            .markets
            .iter()
            .zip(&stalls.closing)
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
        let manifests = producer_bids::collect_together(
            &markets.world.hosted()?,
            &markets.world.economy.spatial,
            &stalls.purses,
            &bids,
            markets.runtime.modes.network_activity,
            &markets.runtime.market.work.feedback,
            |bid| record_orders(markets.shared(), self.markets[bid.market]),
        )?;
        bids.iter()
            .zip(manifests)
            .filter_map(|(bid, manifest)| Some((self.markets[bid.market], manifest?)))
            .try_for_each(|(market, manifest)| {
                markets
                    .clearing()
                    .consign_trades(self.turn(market, trace, MatchingRound::LAST), &manifest)
            })
    }
}

fn sellers(markets: MarketsRef<'_>, market: Market) -> SellerRows {
    let config = &markets.world.economy.config;
    let first = match (market, config.home_production) {
        (
            Market::Household | Market::Consumer(Good::Bread) | Market::Input(Good::Bread),
            HomeProduction::Unavailable,
        ) => 0,
        _ => config.first_firm as usize,
    };
    SellerRows {
        first,
        count: markets.world.metadata.actors.len() - first,
    }
}

pub(super) fn collect_grain(markets: &mut Markets<'_>, trace: Trace) -> Result<()> {
    let grain = Market::Input(Good::Grain);
    let turn = MarketTurn::provision(grain, trace, MatchingRound::FIRST, Provisioning::Standard);
    let manifest = markets.context().collect_producer_bids(turn)?;
    record_orders(markets.shared(), grain)?;
    manifest.map_or(Ok(()), |manifest| {
        markets.clearing().consign_trades(turn, &manifest)
    })
}

fn record_orders(markets: MarketsRef<'_>, market: Market) -> Result<()> {
    markets
        .feedback()
        .retail_feedback(market, MatchingRound::LAST, Provisioning::Standard)
}
