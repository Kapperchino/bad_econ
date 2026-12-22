use super::{
    assignment::Buyers,
    demand::Sources,
    distribution,
    manifest::{Shipped, consign_deals, manifest},
    posting::{Deals, SupplierMemory, Trades, strike_dealers_deals},
    purses::{Budgets, BuyerRows, PurseRule, Purses, spendable},
    search::quotes::{ShopQuotes, Shops},
    stall::{Booth, Seller, Stall, whole},
};
use crate::market::eligibility::{Marketplace, Trader};
use crate::{configuration::Configuration, *};
use anyhow::Result;
use bad_econ_compute::gpu::random::mix;
use bad_econ_core::table::Reading;
use bad_econ_core::{
    list::{List, Listed, Listing},
    operator::{Fare, Ladder, PriceOrder, Sharing, Stand, Supply, TradeBook, Unspent, Want},
    play::Play,
    stream::StreamStore,
    system,
    system::{Config, RowId},
    table::{Ref, Unique},
};
use bad_econ_domain::{
    Market,
    enterprise::{CommercialNetworks, EnterpriseState},
};
use bad_econ_world::{
    business::{distributor, merchant},
    columns::TradeCells,
    host::Control,
    sidelines::sells_on_the_side,
    tables::{ActorView, Actors, BidTray, BidTrayRow, BidTrays, Dealer, DealerRow, Firms},
    towns::HomeTowns,
    transport::NetworkActivity,
    world::World,
};

const VALUE_LIMIT: u32 = u32::MAX / 2;
const PRICE_BITS: u32 = 17;
const LOT_BITS: u32 = 8;

struct Orders;
struct Urgent;
struct Spare;

impl List for Orders {
    type Row = Want;
}

impl List for Urgent {
    type Row = Supply;
}

impl List for Spare {
    type Row = Supply;
}

#[derive(Clone, Copy)]
pub enum SellerDirectory {
    FarmsAndFirms,
    Firms,
}

impl SellerDirectory {
    pub fn first(self, config: &Configuration) -> u32 {
        match self {
            Self::FarmsAndFirms => 0,
            Self::Firms => config.first_firm,
        }
    }

    pub fn for_market(
        networks: CommercialNetworks,
        market: Market,
        home: HomeProduction,
    ) -> Option<Self> {
        match (market, home, networks) {
            (Market::Input(Good::Grain | Good::Fodder), _, _)
            | (Market::Input(Good::Bread), HomeProduction::Available, _) => {
                Some(Self::FarmsAndFirms)
            }
            (Market::Input(good), _, CommercialNetworks::Enabled)
                if !matches!(good, Good::Construction | Good::Housing | Good::Railway) =>
            {
                Some(Self::Firms)
            }
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mailbox {
    Kept,
    Unused,
}

impl Mailbox {
    fn of(market: MarketFlag) -> Self {
        match market {
            MarketFlag::Input(InputMarket::Grain) => Self::Kept,
            _ => Self::Unused,
        }
    }
}

pub struct BidMarket<'a> {
    pub booth: Booth<'a>,
    pub network: NetworkActivity,
}

struct Bids {
    orders: StreamStore,
    urgent: StreamStore,
    spare: StreamStore,
}

impl Bids {
    fn of(day: &Play<'_>) -> Self {
        Self {
            orders: day.list::<Orders>(),
            urgent: day.list::<Urgent>(),
            spare: day.list::<Spare>(),
        }
    }
}

pub struct Collected {
    trades: StreamStore,
}

impl Collected {
    pub fn is_empty(&self) -> bool {
        self.trades.capacity == 0
    }
}

pub fn collect(
    world: &World,
    parameters: &EconomyParameters,
    sellers: SellerDirectory,
    network: NetworkActivity,
) -> Result<Option<StreamStore>> {
    world.play().run(empty_trays);
    let buyers = BuyerRows::firms(world.config());
    let purses = Purses::new(
        &world.device,
        world.config(),
        BuyerRows { count: 0, ..buyers },
        vec![0],
        Unspent::Kept,
    );
    let stall = Stall {
        side: Buyers::Firms,
        purse: PurseRule::Earmarked,
        errand: 0,
        tier: 0,
        goods: 0,
        first_buyer: buyers.first as u32,
        first_seller: sellers.first(world.config()),
    };
    let market = BidMarket {
        booth: Booth::open(world, &purses, stall, *parameters),
        network,
    };
    let collected = BidMarket::clear(std::slice::from_ref(&market))?;
    Ok(collected
        .iter()
        .map(|collected| market.post(collected))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flatten()
        .next())
}

impl BidMarket<'_> {
    pub fn clear(markets: &[Self]) -> Result<Vec<Collected>> {
        markets.first().map_or(Ok(Vec::new()), |market| {
            let world = market.booth.world;
            match world.rows::<Dealer>() {
                0 => Ok(Vec::new()),
                _ => Self::clear_at(world, markets),
            }
        })
    }

    fn clear_at(world: &World, markets: &[Self]) -> Result<Vec<Collected>> {
        let device = &world.device;
        let days = markets
            .iter()
            .map(|market| market.booth.day())
            .collect::<Vec<_>>();
        Play::together(&days)
            .run_apart(list_orders)
            .run(list_surplus);
        let bids = days.iter().map(Bids::of).collect::<Vec<_>>();
        let stands = bids
            .iter()
            .map(|bids| Stand {
                wants: &bids.orders,
                supplies: vec![&bids.urgent, &bids.spare],
            })
            .collect::<Vec<_>>();
        let cleared = collection(world.config()).clear_together(device, &stands, None)?;
        let claimed = cleared
            .iter()
            .zip(&bids)
            .map(|(cleared, bids)| cleared.claimed(bids.orders.capacity))
            .collect::<Vec<_>>();
        Ok(TradeBook::lists(device, &claimed)
            .into_iter()
            .map(|trades| Collected { trades })
            .collect())
    }

    pub fn post(&self, collected: &Collected) -> Result<Option<StreamStore>> {
        match collected.is_empty() {
            true => Ok(None),
            false => self.post_trades(collected),
        }
    }

    fn post_trades(&self, collected: &Collected) -> Result<Option<StreamStore>> {
        let day = self.booth.day();
        day.hand_over::<Trades>(collected.trades.clone())
            .run(strike_dealers_deals);
        let shipped = match self.network {
            NetworkActivity::Active => {
                let shipped = day.run(consign_deals).list::<Shipped>();
                manifest(self.booth.world, &[shipped])?
            }
            NetworkActivity::Dormant => None,
        };
        match Mailbox::of(self.booth.parameters.market) {
            Mailbox::Kept => {
                self.booth.settle(&day, SupplierMemory::Unused);
                day.run(mark_collected);
            }
            Mailbox::Unused => self.booth.settle(&day, SupplierMemory::Kept),
        }
        Ok(shipped)
    }
}

fn collection(config: &Configuration) -> Ladder<'_> {
    Ladder {
        levels: &config.towns.markets,
        want_bits: PRICE_BITS + LOT_BITS,
        supply_bits: PRICE_BITS + LOT_BITS,
        wants: Sharing::ProRata,
        supplies: Sharing::ProRata,
        prices: PriceOrder::DearestFirst,
        fare: Fare {
            speed: config.shipment_speed,
            reach: config.search_radius,
        },
    }
}

#[cube]
fn dearest_first(price: u32, seed: u32) -> u32 {
    let highest = comptime!((1u32 << PRICE_BITS) - 1);
    (highest - min(price, highest)) << comptime!(LOT_BITS)
        | mix(seed) >> comptime!(u32::BITS - LOT_BITS)
}

#[system(over = Seller)]
fn list_surplus(
    id: RowId,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    mut control: Control,
    tables: MarketTables,
    towns: HomeTowns,
    stall: Stall,
    terms: Config<EconomyParameters>,
    mut urgent: Listing<Urgent>,
    mut spare: Listing<Spare>,
) {
    let seller = stall.first_seller + id.row;
    let market = Marketplace::new(&tables, &config, &profiles);
    let trader = Trader::at(&actors, &firms, seller);
    let surplus = surplus_offer(&market, &trader, &terms.value);
    if surplus.eligible {
        let ask = Ask::for_seller(&market, &trader, terms.value.traded_good());
        if ask.price > 0 && !equal(ask.stock, zero()) {
            let need = surplus.need(&config, &trader.actor, &terms.value, &mut control.words);
            let stock = min(whole(ask.stock), comptime!(VALUE_LIMIT) / ask.price);
            let pressing = min(whole(need), stock);
            let home = towns.of(profiles.at(Ref::new(seller)).location());
            let rank = dearest_first(ask.price, seller ^ terms.value.settlement_rotation);
            if pressing > 0 {
                urgent.list(ask.offer(&profiles, id.row, home, rank, pressing));
            }
            if stock > pressing {
                spare.list(ask.offer(&profiles, id.row, home, rank, stock - pressing));
            }
        }
    }
}

#[system(over = Dealer)]
fn list_orders(
    dealer: DealerRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    mut control: Control,
    tables: MarketTables,
    places: FirmsByCell,
    quotes: ShopQuotes,
    trays: BidTrays,
    networks: routing::Networks,
    towns: HomeTowns,
    budgets: Budgets,
    stall: Stall,
    terms: Config<EconomyParameters>,
    mut orders: Listing<Orders>,
) {
    let buyer = dealer.firm().row();
    let purchaser = Trader::at(&actors, &firms, buyer);
    if distributor(&purchaser.actor)
        && purchaser
            .actor
            .code::<EnterpriseState>()
            .is(EnterpriseState::Operating)
    {
        let market = Marketplace::new(&tables, &config, &profiles);
        let shops = Shops::new(&places, &quotes, &trays, &actors, &firms);
        let order = PurchaseRequest::new(
            &Sources::new(&market, &shops, &networks),
            &terms.value,
            &purchaser,
            comptime!(stall.purse),
            &mut control.words,
        );
        if order.search {
            let power = spendable(&stall, &budgets, buyer, order.purchasing_power);
            let good = terms.value.traded_good();
            let price = pricing::posted_price(&profiles, &purchaser, good);
            let limit = select(
                price > 0,
                distribution::resale_ceiling(&profiles, &purchaser, good),
                tables.opening_price(good - 1),
            );
            let amount = min(
                min(whole(order.wanted), whole(divide(power, max(limit, 1)))),
                comptime!(VALUE_LIMIT) / max(limit, 1),
            );
            if limit > 0 && amount > 0 {
                let place = profiles.at(Ref::new(buyer)).location();
                orders.list(Want {
                    owner: dealer.id().row(),
                    home: towns.of(place),
                    node: 0u32,
                    rank: dearest_first(limit, buyer),
                    access: 1u32,
                    limit,
                    rate: cartage::rate(&config, good, 1),
                    x: place.x,
                    y: place.y,
                    amount: ticks(amount, 0),
                    budget: times32(amount, limit),
                });
            }
        }
    }
}

#[derive(CubeType)]
struct Ask {
    seller: u32,
    price: u32,
    stock: Ticks,
}

#[cube]
impl Ask {
    fn for_seller(market: &Marketplace<'_>, seller: &Trader, good: u32) -> Ask {
        let cells = TradeCells::of(market.profiles, &seller.actor, &seller.retail, good);
        Ask {
            seller: seller.row(),
            price: cells.price(),
            stock: positive(
                cells.stock.get::<Ticks>(),
                eligibility::reserve(market, seller, good),
            ),
        }
    }

    fn offer(
        &self,
        profiles: &Profiles<Reading>,
        owner: u32,
        home: u32,
        rank: u32,
        units: u32,
    ) -> Supply {
        let place = profiles.at(Ref::new(self.seller)).location();
        Supply {
            owner,
            kind: 0u32,
            home,
            node: 0u32,
            rank,
            price: self.price,
            x: place.x,
            y: place.y,
            amount: ticks(units, 0),
        }
    }
}

#[cube]
fn surplus_offer(
    market: &Marketplace<'_>,
    seller: &Trader,
    parameters: &EconomyParameters,
) -> SurplusOffer {
    let actor = &seller.actor;
    let output = market.profiles.at(Ref::beside(actor.id())).kind().bits();
    let good = parameters.traded_good();
    let household = output == 0 && actor.land_plots().extract(LOW_WORD) > 0;
    let producer = (good == good_word(Good::Grain)
        || comptime!(matches!(
            market.config.commercial_networks,
            CommercialNetworks::Enabled
        )))
        && (output == good || sells_on_the_side(market.profiles, actor, good))
        && !merchant(actor);
    SurplusOffer {
        household,
        eligible: (household || producer) && eligibility::offers(market, seller, good),
    }
}

#[derive(CubeType)]
struct SurplusOffer {
    household: bool,
    eligible: bool,
}

#[cube]
impl SurplusOffer {
    fn need(
        &self,
        config: &EconomyConfig,
        seller: &ActorView,
        parameters: &EconomyParameters,
        control: &mut [u32],
    ) -> Ticks {
        let mut need = zero();
        if self.household && parameters.traded_good() == good_word(Good::Grain) {
            let meals = times32(
                seller.nutrition_need().extract(LOW_WORD),
                food::HouseholdRation::shopping_days(config) + 1,
            );
            need = home_production::HomeFarm::on(config, parameters.day)
                .grain_to_fund_meals(config, seller, meals, control);
        }
        need
    }
}

#[system(over = BidTray)]
fn empty_trays(mut tray: BidTrayRow) {
    tray.set_collected(0u32);
}

#[system(over = Listed<Deals>)]
fn mark_collected(id: RowId, trays: BidTrays, deals: Listed<Deals>) {
    let deals = deals.trades();
    if deals.leads(id.row) {
        let buyer = Ref::<BidTray>::new(deals.trade(id.row).claim);
        let mut tray = trays.claim(Unique::<BidTray>::assume(buyer));
        tray.set_collected(1u32);
    }
}
