use super::{MarketTurn, Markets, MatchingRound, Provisioning};
use crate::{
    configuration::{Configuration, HomeProduction},
    market::{
        assignment::{Assignment, Buyers, Homes, Joint, Outstanding},
        exchange::brokerage::IntroductionStand,
        feedback,
        manifest::{Shipped, consign_deals, manifest},
        posting::{Deals, SupplierMemory, Till},
        producer_bids::{self, BidMarket},
        purses::{Budgeting, BuyerRows, Lent, Need, PurseRule, Purses, Shopping},
        stall::{Booth, Stall},
        unmet::Shortfall,
    },
    parameters::EconomyParameters,
    transport::NetworkActivity,
};
use anyhow::Result;
use bad_econ_compute::gpu::ledger::Scope;
use bad_econ_core::groups::Groups;
use bad_econ_core::{
    operator::{Room, Unspent},
    play::Play,
    settlement::Invoice,
    stream::StreamStore,
};
use bad_econ_domain::{Good, Market, enterprise::CommercialNetworks};

const FREEZING: u32 = 2;
const NAMED_MARKETS: usize = 3;

fn precedence(visit: Provisioning, market: Market) -> u32 {
    match (visit, market) {
        (Provisioning::Minimum, Market::Consumer(Good::Coal | Good::Wood)) => 0,
        (_, Market::Consumer(Good::Coal | Good::Wood)) => 1,
        (_, Market::Consumer(Good::LuxuryClothes | Good::LuxuryFurniture)) => 3,
        (_, Market::Consumer(_)) => 2,
        (_, Market::Input(Good::Construction)) => 4,
        _ => 0,
    }
}

pub(super) struct Party {
    side: Buyers,
    visit: Provisioning,
    markets: Vec<Market>,
}

struct Stalls<P> {
    stalls: Vec<Stall>,
    opening: Vec<EconomyParameters>,
    closing: Vec<EconomyParameters>,
    purses: P,
    room: Room,
}

struct Sale {
    outstanding: Outstanding,
    deals: StreamStore,
    strangers: Option<StreamStore>,
}

impl<P: Lent> Stalls<P> {
    fn booths<'w>(
        &self,
        markets: &'w Markets<'_>,
        parameters: &[EconomyParameters],
    ) -> Vec<Booth<'w>> {
        self.stalls
            .iter()
            .zip(parameters)
            .map(|(&stall, &parameters)| {
                Booth::open(markets.world, &self.purses, stall, parameters)
            })
            .collect()
    }
}

impl Stalls<Shopping> {
    fn fund(
        self,
        markets: &Markets<'_>,
        customers: Vec<StreamStore>,
        budgeting: Budgeting,
    ) -> Stalls<Purses> {
        let device = &markets.world.device;
        let stalls = Stalls {
            stalls: self.stalls,
            opening: self.opening,
            closing: self.closing,
            purses: self.purses.with_customers(device, customers),
            room: self.room,
        };
        stalls
            .purses
            .fill(&stalls.booths(markets, &stalls.opening), budgeting);
        stalls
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

    fn name(&self) -> String {
        let goods = self.markets.iter().take(NAMED_MARKETS);
        let goods = goods.map(|market| match market {
            Market::Labor => "labor".to_string(),
            Market::Payroll => "payroll".to_string(),
            Market::Household => "food".to_string(),
            Market::Input(good) | Market::Consumer(good) => format!("{good:?}").to_lowercase(),
        });
        let goods = goods.collect::<Vec<_>>().join(", ");
        let others = match self.markets.len().saturating_sub(NAMED_MARKETS) {
            0 => String::new(),
            others => format!(" and {others} more"),
        };
        let purpose = match (self.side, self.visit) {
            (Buyers::Shoppers, Provisioning::Minimum) => "necessities",
            (Buyers::Shoppers, _) => "shopping",
            (Buyers::Firms, _) => "firms",
        };
        format!("{purpose}: {goods}{others}")
    }

    pub(super) fn clear_all(
        parties: &[Self],
        crowds: &Groups,
        markets: &mut Markets<'_>,
    ) -> Result<()> {
        let meter = markets.world.device.meter.clone();
        let names = || parties.iter().map(Self::name).collect::<Vec<_>>();
        meter.within(
            Scope::Market,
            || names().join(" + "),
            || Self::clear_together(parties, crowds, markets),
        )
    }

    fn clear_together(parties: &[Self], crowds: &Groups, markets: &mut Markets<'_>) -> Result<()> {
        let meter = markets.world.device.meter.clone();
        let step = |name: &'static str| move || name.to_string();
        let opened = meter.within(Scope::Step, step("open the stalls"), || {
            parties
                .iter()
                .map(|party| party.open(crowds, markets))
                .collect::<Result<Vec<_>>>()
        })?;
        let stalls = meter.within(Scope::Step, step("fill the purses"), || {
            let shoppings = opened.iter().map(|stalls| &stalls.purses);
            let shoppings = shoppings.collect::<Vec<_>>();
            let customers = Shopping::customers(&markets.world.device, &shoppings)?;
            let stalls = parties.iter().zip(opened).zip(customers);
            let funded = stalls.map(|((party, stalls), customers)| {
                stalls.fund(markets, customers, party.budgeting())
            });
            anyhow::Ok(funded.collect::<Vec<_>>())
        })?;
        let assignments = meter.within(Scope::Step, step("match buyers and sellers"), || {
            assign(markets, &stalls)
        })?;
        let prepared = || parties.iter().zip(&stalls);
        let sales = meter.within(Scope::Step, step("settle the trades"), || {
            prepared()
                .zip(assignments)
                .map(|((party, stalls), assignments)| party.settle(markets, stalls, assignments))
                .collect::<Result<Vec<_>>>()
        })?;
        meter.within(Scope::Step, step("report and restock"), || {
            prepared()
                .zip(&sales)
                .try_for_each(|((party, stalls), sales)| {
                    party.report_unmet(markets, stalls, sales);
                    party.restock_dealers(markets, stalls)
                })
        })
    }

    fn budgeting(&self) -> Budgeting {
        match self.side {
            Buyers::Shoppers => Budgeting::ByCost,
            Buyers::Firms => Budgeting::NeedsFirst,
        }
    }

    fn open(&self, crowds: &Groups, markets: &Markets<'_>) -> Result<Stalls<Shopping>> {
        let config = markets.world.config();
        let device = &markets.world.device;
        let tiers = self.tiers();
        let opening = self.parameters(markets, MatchingRound::FIRST)?;
        let firms = BuyerRows::firms(config);
        let buyers = match self.side {
            Buyers::Shoppers => BuyerRows::homes(crowds),
            Buyers::Firms => firms.clone(),
        };
        let purse = PurseRule::of(self.side, markets.world);
        let stalls = self.stalls(config, &buyers, &opening, &tiers, purse);
        let needs = tiers
            .iter()
            .zip(&opening)
            .map(|(&tier, parameters)| Need::new(tier, parameters))
            .collect::<Vec<_>>();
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
            purses: Shopping::new(device, config, buyers, &needs, unspent),
            opening,
            room,
        };
        stalls
            .purses
            .find_customers(&stalls.booths(markets, &stalls.opening));
        Ok(stalls)
    }

    fn stalls(
        &self,
        config: &Configuration,
        buyers: &BuyerRows,
        opening: &[EconomyParameters],
        tiers: &[u32],
        purse: PurseRule,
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
                purse,
                errand: errand as u32,
                tier,
                urgent: tiers.partition_point(|&other| other < tier) as u32,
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
        markets: &Markets<'_>,
        round: MatchingRound,
    ) -> Result<Vec<EconomyParameters>> {
        self.markets
            .iter()
            .map(|&market| markets.parameters(self.turn(market, round)))
            .collect()
    }

    fn returns(&self, market: Market) -> bool {
        self.visit == Provisioning::Minimum
            && matches!(
                market,
                Market::Household | Market::Consumer(Good::Coal | Good::Wood)
            )
    }

    fn report_unmet(&self, markets: &Markets<'_>, stalls: &Stalls<Purses>, sales: &[Sale]) {
        let booths = stalls.booths(markets, &stalls.closing);
        let shortfalls = self
            .markets
            .iter()
            .zip(&booths)
            .zip(sales)
            .filter(|((market, _), _)| !self.returns(**market))
            .map(|((_, booth), sale)| Shortfall {
                booth,
                assignment: &sale.outstanding,
                deals: sale.deals.clone(),
            })
            .collect::<Vec<_>>();
        Shortfall::report(&shortfalls);
    }

    fn settle(
        &self,
        markets: &mut Markets<'_>,
        stalls: &Stalls<Purses>,
        assignments: Vec<Assignment>,
    ) -> Result<Vec<Sale>> {
        let (sales, manifest) = self.post(markets, stalls, assignments)?;
        self.markets
            .first()
            .zip(manifest)
            .map_or(Ok(()), |(&market, manifest)| {
                markets.consign_trades(self.turn(market, MatchingRound::LAST), &manifest)
            })?;
        let booths = stalls.booths(markets, &stalls.closing);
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
            false => IntroductionStand::settle_together(markets.world, &stands),
        }?;
        Ok(sales)
    }

    fn post(
        &self,
        markets: &Markets<'_>,
        stalls: &Stalls<Purses>,
        assignments: Vec<Assignment>,
    ) -> Result<(Vec<Sale>, Option<StreamStore>)> {
        let booths = stalls.booths(markets, &stalls.closing);
        let days = booths
            .iter()
            .zip(&assignments)
            .map(|(booth, assignment)| (!assignment.trades.is_empty()).then(|| booth.day()))
            .collect::<Vec<_>>();
        let (trades, outstanding): (Vec<_>, Vec<_>) = assignments
            .into_iter()
            .map(|assignment| (assignment.trades, assignment.outstanding))
            .unzip();
        let tills = booths
            .iter()
            .zip(&days)
            .zip(trades)
            .filter_map(|((booth, day), trades)| {
                day.as_ref().map(|day| Till {
                    trades,
                    booth,
                    day,
                    memory: SupplierMemory::Kept,
                })
            })
            .collect::<Vec<_>>();
        Till::settle_all(tills, || {
            let strangers = match self.side {
                Buyers::Shoppers => booths.iter().map(|_| None).collect(),
                Buyers::Firms => Booth::strangers(&booths, &days),
            };
            let sales = days
                .iter()
                .zip(outstanding)
                .zip(strangers)
                .map(|((day, outstanding), strangers)| Sale {
                    outstanding,
                    deals: day.as_ref().map_or_else(
                        || StreamStore::vacant::<Invoice>(&markets.world.device),
                        |day| day.list::<Deals>(),
                    ),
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
            let manifest = manifest(markets.world, &shipped)?;
            self.markets
                .iter()
                .zip(&days)
                .take(1)
                .filter(|(_, day)| day.is_none())
                .try_for_each(|(&market, _)| record_orders(markets, market))?;

            Ok((sales, manifest))
        })
    }

    fn restock_dealers(&self, markets: &mut Markets<'_>, stalls: &Stalls<Purses>) -> Result<()> {
        let bids = self.bids(markets.world.config(), stalls);
        let manifest = collect(markets, &stalls.purses, &bids)?;
        bids.first()
            .zip(manifest)
            .map_or(Ok(()), |(bid, manifest)| {
                markets.consign_trades(self.turn(bid.market, MatchingRound::LAST), &manifest)
            })
    }

    fn bids(&self, config: &Configuration, stalls: &Stalls<Purses>) -> Vec<Bid> {
        self.markets
            .iter()
            .zip(stalls.stalls.iter().zip(&stalls.closing))
            .filter(|_| self.side == Buyers::Firms)
            .filter_map(|(&market, (&stall, &parameters))| {
                first_supplier(config, market).map(|first_seller| Bid {
                    market,
                    stall: Stall {
                        first_seller,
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

fn assign(markets: &Markets<'_>, stalls: &[Stalls<Purses>]) -> Result<Vec<Vec<Assignment>>> {
    let joints = stalls
        .iter()
        .map(|stalls| Joint {
            booths: stalls.booths(markets, &stalls.opening),
            purses: &stalls.purses,
            room: &stalls.room,
        })
        .collect::<Vec<_>>();
    Assignment::side_by_side(markets.world, &joints)
}

fn collect(markets: &Markets<'_>, purses: &Purses, bids: &[Bid]) -> Result<Option<StreamStore>> {
    let sites = bids
        .iter()
        .map(|bid| BidMarket {
            booth: Booth::open(markets.world, purses, bid.stall, bid.parameters),
            network: markets.runtime.network_activity,
        })
        .collect::<Vec<_>>();
    let collected = BidMarket::clear(&sites)?;
    bids.iter()
        .zip(&collected)
        .take(1)
        .filter(|(_, trades)| trades.is_empty())
        .try_for_each(|(bid, _)| record_orders(markets, bid.market))?;
    BidMarket::post(&sites, collected)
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

fn first_supplier(config: &Configuration, market: Market) -> Option<u32> {
    match (market, config.home_production, config.commercial_networks) {
        (Market::Input(Good::Fodder), _, _)
        | (Market::Input(Good::Bread), HomeProduction::Available, _) => Some(0),
        (Market::Input(Good::Grain | Good::Construction | Good::Housing | Good::Railway), _, _) => {
            None
        }
        (Market::Input(_), _, CommercialNetworks::Enabled) => Some(config.first_firm),
        _ => None,
    }
}

pub(super) fn collect_grain(markets: &mut Markets<'_>) -> Result<()> {
    let grain = Market::Input(Good::Grain);
    let turn = MarketTurn::provision(grain, MatchingRound::FIRST, Provisioning::Standard);
    let manifest = producer_bids::collect(
        markets.world,
        &markets.parameters(turn)?,
        0,
        markets.runtime.network_activity,
    )?;
    record_orders(markets, grain)?;
    manifest.map_or(Ok(()), |manifest| markets.consign_trades(turn, &manifest))
}

fn record_orders(markets: &Markets<'_>, market: Market) -> Result<()> {
    let turn = MarketTurn::provision(market, MatchingRound::LAST, Provisioning::Standard);
    feedback::record_orders(markets.world, &markets.parameters(turn)?);
    Ok(())
}
