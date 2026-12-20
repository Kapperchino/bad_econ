use super::{MarketTurn, Markets, MarketsRef, MatchingRound, Provisioning};
use crate::{
    configuration::{Configuration, HomeProduction},
    market::{
        assignment::{Assignment, Buyers, Homes, Joint},
        exchange::brokerage::IntroductionStand,
        feedback,
        manifest::{Shipped, consign_deals, manifest},
        posting::{Deals, SupplierMemory, Trades, strike_deals},
        producer_bids::{BidMarket, SellerDirectory},
        purses::{Budgeting, BuyerRows, PurseRule, Purses},
        stall::{Booth, Ground, Stall},
        unmet::Shortfall,
    },
    parameters::EconomyParameters,
    transport::NetworkActivity,
};
use anyhow::Result;
use bad_econ_core::{
    operator::{Room, Unspent},
    play::Play,
    stream::StreamStore,
};
use bad_econ_domain::{Good, Market, Phase};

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
    stalls: Vec<Stall>,
    opening: Vec<EconomyParameters>,
    closing: Vec<EconomyParameters>,
    purses: Purses,
    room: Room,
}

struct Sale {
    deals: StreamStore,
    strangers: Option<StreamStore>,
}

impl Stalls {
    fn booths<'w>(
        &self,
        markets: MarketsRef<'w>,
        parameters: &[EconomyParameters],
    ) -> Result<Vec<Booth<'w>>> {
        let host = markets.world.hosted()?;
        Ok(self
            .stalls
            .iter()
            .zip(parameters)
            .map(|(&stall, &parameters)| {
                Booth::open(&host, ground(markets), &self.purses, stall, parameters)
            })
            .collect())
    }
}

pub(super) fn ground(markets: MarketsRef<'_>) -> Ground<'_> {
    Ground {
        spatial: &markets.world.economy.spatial,
        feedback: &markets.runtime.feedback,
    }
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

    pub(super) fn clear_all(parties: &[Self], markets: &mut Markets<'_>) -> Result<()> {
        let stalls = parties
            .iter()
            .map(|party| party.open(markets.shared()))
            .collect::<Result<Vec<_>>>()?;
        let assignments = assign(markets.shared(), &stalls)?;
        let assigned = || parties.iter().zip(&stalls).zip(&assignments);
        let sales = assigned()
            .map(|((party, stalls), assignments)| party.settle(markets, stalls, assignments))
            .collect::<Result<Vec<_>>>()?;
        assigned()
            .zip(&sales)
            .try_for_each(|(((party, stalls), assignments), sales)| {
                party.report_unmet(markets.shared(), stalls, assignments, sales)?;
                party.restock_dealers(markets, stalls)
            })
    }

    fn open(&self, markets: MarketsRef<'_>) -> Result<Stalls> {
        let config = &markets.world.economy.config;
        let device = &markets.world.device;
        let tiers = self.tiers();
        let opening = self.parameters(markets, MatchingRound::FIRST)?;
        let firms = BuyerRows::firms(config);
        let buyers = match self.side {
            Buyers::Shoppers => BuyerRows::homes(config),
            Buyers::Firms => firms,
        };
        let stalls = self.stalls(config, buyers, &opening, &tiers);
        let room = Room::new(
            device,
            firms.count,
            stalls
                .iter()
                .map(|stall| firms.first - stall.first_seller as usize)
                .collect(),
            &tiers,
        );
        let unspent = match self.visit {
            Provisioning::Minimum => Unspent::PassedOn,
            Provisioning::Standard | Provisioning::Choice => Unspent::Kept,
        };
        let stalls = Stalls {
            stalls,
            closing: self.parameters(markets, MatchingRound::LAST)?,
            purses: Purses::new(device, buyers, tiers, unspent),
            opening,
            room,
        };
        stalls.purses.fill(
            &stalls.booths(markets, &stalls.opening)?,
            match self.side {
                Buyers::Shoppers => Budgeting::ByCost,
                Buyers::Firms => Budgeting::NeedsFirst,
            },
        );
        Ok(stalls)
    }

    fn stalls(
        &self,
        config: &Configuration,
        buyers: BuyerRows,
        opening: &[EconomyParameters],
        tiers: &[u32],
    ) -> Vec<Stall> {
        let goods = |tier: u32| {
            opening
                .iter()
                .zip(tiers)
                .filter(|&(_, &other)| other == tier)
                .fold(0, |goods, (market, _)| goods | 1 << market.good)
        };
        self.markets
            .iter()
            .zip(tiers)
            .enumerate()
            .map(|(errand, (&market, &tier))| Stall {
                side: self.side,
                purse: PurseRule::Shared,
                errand: errand as u32,
                tier,
                goods: goods(tier),
                first_buyer: buyers.first as u32,
                first_seller: first_seller(config, market),
            })
            .collect()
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

    fn turn(&self, market: Market, round: MatchingRound) -> MarketTurn {
        MarketTurn::provision(market, round, self.visit)
    }

    fn parameters(
        &self,
        markets: MarketsRef<'_>,
        round: MatchingRound,
    ) -> Result<Vec<EconomyParameters>> {
        self.markets
            .iter()
            .map(|&market| markets.context().turn_parameters(self.turn(market, round)))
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
        sales: &[Sale],
    ) -> Result<()> {
        let booths = stalls.booths(markets, &stalls.closing)?;
        let shortfalls = self
            .markets
            .iter()
            .zip(&booths)
            .zip(assignments.iter().zip(sales))
            .filter(|((market, _), _)| !self.returns(**market))
            .map(|((_, booth), (assignment, sale))| Shortfall {
                booth,
                assignment,
                deals: sale.deals.clone(),
            })
            .collect::<Vec<_>>();
        Shortfall::report(&shortfalls);
        Ok(())
    }

    fn settle(
        &self,
        markets: &mut Markets<'_>,
        stalls: &Stalls,
        assignments: &[Assignment],
    ) -> Result<Vec<Sale>> {
        let (sales, manifest) = self.post(markets.shared(), stalls, assignments)?;
        self.markets
            .first()
            .zip(manifest)
            .map_or(Ok(()), |(&market, manifest)| {
                markets
                    .clearing()
                    .consign_trades(self.turn(market, MatchingRound::LAST), &manifest)
            })?;
        let booths = stalls.booths(markets.shared(), &stalls.closing)?;
        let stands = booths
            .iter()
            .zip(&sales)
            .filter_map(|(booth, sale)| {
                sale.strangers.as_ref().map(|strangers| IntroductionStand {
                    booth,
                    deals: sale.deals.clone(),
                    strangers: strangers.clone(),
                })
            })
            .collect::<Vec<_>>();
        match stands.is_empty() {
            true => Ok(()),
            false => IntroductionStand::settle_together(&markets.world.hosted()?, &stands),
        }?;
        Ok(sales)
    }

    fn post(
        &self,
        markets: MarketsRef<'_>,
        stalls: &Stalls,
        assignments: &[Assignment],
    ) -> Result<(Vec<Sale>, Option<StreamStore>)> {
        let booths = stalls.booths(markets, &stalls.closing)?;
        let traded = |assignment: &Assignment| assignment.trades.capacity > 0;
        let days = booths
            .iter()
            .zip(assignments)
            .map(|(booth, assignment)| {
                traded(assignment).then(|| {
                    let day = booth.day();
                    day.hand_over::<Trades>(assignment.trades.clone());
                    day
                })
            })
            .collect::<Vec<_>>();
        Play::together(days.iter().flatten()).run(strike_deals);
        let strangers = match self.side {
            Buyers::Shoppers => booths.iter().map(|_| None).collect(),
            Buyers::Firms => Booth::strangers(&booths, &days),
        };
        let sales = days
            .iter()
            .zip(assignments)
            .zip(strangers)
            .map(|((day, assignment), strangers)| Sale {
                deals: day
                    .as_ref()
                    .map_or_else(|| assignment.trades.clone(), |day| day.list::<Deals>()),
                strangers,
            })
            .collect::<Vec<_>>();
        let shipping = self
            .markets
            .iter()
            .zip(&days)
            .filter(|&(&market, _)| market != Market::Input(Good::Construction))
            .filter_map(|(_, day)| day.as_ref());
        let shipped = match (self.side, markets.runtime.network_activity) {
            (Buyers::Firms, NetworkActivity::Active) => Play::together(shipping)
                .run(consign_deals)
                .list::<Shipped>(),
            _ => Vec::new(),
        };
        let manifest = manifest(&markets.world.hosted()?, &shipped)?;
        self.markets
            .iter()
            .zip(assignments)
            .take(1)
            .filter(|(_, assignment)| !traded(assignment))
            .try_for_each(|(&market, _)| record_orders(markets, market))?;
        booths
            .iter()
            .zip(&days)
            .filter_map(|(booth, day)| day.as_ref().map(|day| (booth, day)))
            .for_each(|(booth, day)| booth.settle(day, SupplierMemory::Kept));
        Ok((sales, manifest))
    }

    fn restock_dealers(&self, markets: &mut Markets<'_>, stalls: &Stalls) -> Result<()> {
        let bids = self.bids(&markets.world.economy.config, stalls);
        let manifests = collect(markets.shared(), &stalls.purses, &bids)?;
        bids.iter()
            .zip(manifests)
            .filter_map(|(bid, manifest)| Some((bid.market, manifest?)))
            .try_for_each(|(market, manifest)| {
                markets
                    .clearing()
                    .consign_trades(self.turn(market, MatchingRound::LAST), &manifest)
            })
    }

    fn bids(&self, config: &Configuration, stalls: &Stalls) -> Vec<Bid> {
        self.markets
            .iter()
            .zip(stalls.stalls.iter().zip(&stalls.closing))
            .filter(|&(&market, _)| {
                self.side == Buyers::Firms && market != Market::Input(Good::Grain)
            })
            .filter_map(|(&market, (&stall, &parameters))| {
                SellerDirectory::for_market(
                    config.commercial_networks,
                    market,
                    config.home_production,
                )
                .map(|sellers| Bid {
                    market,
                    stall: Stall {
                        first_seller: sellers.first(config),
                        ..stall
                    },
                    parameters,
                })
            })
            .collect()
    }
}

struct Bid {
    market: Market,
    stall: Stall,
    parameters: EconomyParameters,
}

fn assign(markets: MarketsRef<'_>, stalls: &[Stalls]) -> Result<Vec<Vec<Assignment>>> {
    let joints = stalls
        .iter()
        .map(|stalls| {
            Ok(Joint {
                booths: stalls.booths(markets, &stalls.opening)?,
                purses: &stalls.purses,
                room: &stalls.room,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Assignment::side_by_side(&markets.world.hosted()?, &joints)
}

fn collect(
    markets: MarketsRef<'_>,
    purses: &Purses,
    bids: &[Bid],
) -> Result<Vec<Option<StreamStore>>> {
    let host = markets.world.hosted()?;
    let ground = ground(markets);
    let sites = bids
        .iter()
        .map(|bid| BidMarket {
            booth: Booth::open(&host, ground, purses, bid.stall, bid.parameters),
            network: markets.runtime.network_activity,
        })
        .collect::<Vec<_>>();
    let collected = BidMarket::clear(&sites)?;
    bids.iter()
        .zip(&collected)
        .take(1)
        .filter(|(_, collected)| collected.is_empty())
        .try_for_each(|(bid, _)| record_orders(markets, bid.market))?;
    sites
        .iter()
        .zip(&collected)
        .map(|(site, collected)| site.post(collected))
        .collect()
}

fn first_seller(config: &Configuration, market: Market) -> u32 {
    match (market, config.home_production) {
        (
            Market::Household | Market::Consumer(Good::Bread) | Market::Input(Good::Bread),
            HomeProduction::Unavailable,
        ) => 0,
        _ => config.first_firm,
    }
}

pub(super) fn collect_grain(markets: &mut Markets<'_>) -> Result<()> {
    let grain = Market::Input(Good::Grain);
    let turn = MarketTurn::provision(grain, MatchingRound::FIRST, Provisioning::Standard);
    let manifest = markets.context().collect_producer_bids(turn)?;
    record_orders(markets.shared(), grain)?;
    manifest.map_or(Ok(()), |manifest| {
        markets.clearing().consign_trades(turn, &manifest)
    })
}

fn record_orders(markets: MarketsRef<'_>, market: Market) -> Result<()> {
    let parameters = markets.context().parameters(
        Phase::ProvisionPurchase,
        market,
        MatchingRound::LAST,
        Provisioning::Standard,
    )?;
    feedback::record_orders(
        &markets.world.hosted()?,
        &markets.runtime.feedback,
        &parameters,
    );
    Ok(())
}
