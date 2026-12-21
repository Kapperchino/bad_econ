use super::{
    eligibility::{Stock, discoverable},
    handling::{self, Counter},
    purses::{Budget, BudgetRow, Errand, Purses, opening_budget},
    stall::{Booth, Pitch, Seller, Stall, whole},
};
use crate::{configuration::Configuration, *};
use anyhow::Result;
use bad_econ_compute::gpu::random::mix;
use bad_econ_core::table::Reading;
use bad_econ_core::{
    list::{List, Listing},
    operator::{
        Bazaar, Claimed, Cleared, Fare, LOT_BITS, Ladder, Level, Places, PriceOrder, Room,
        RoomView, Sharing, Stand, Supply, TradeBook, Want, Welcome,
    },
    play::Play,
    stream::StreamStore,
    system,
    system::{Config, ResMut, RowId},
    table::At,
};
use bad_econ_domain::{Economy, Market, codes::word_codes, enterprise::EnterpriseModel};
use bad_econ_world::{
    host::{Books, Control},
    towns::HomeTowns,
    world::World,
};

const LIMITLESS: u32 = u32::MAX / 2;
const PRICE_BITS: u32 = 24;
const HIGHEST_PRICE: u32 = (1 << PRICE_BITS) - 1;
const _: () = assert!(PRICE_LIMIT <= HIGHEST_PRICE);
const TURN_BITS: u32 = 8;
const BROWSING_ROUNDS: usize = 2;
const EVERY_SHOP: usize = 1_000;
const KIND_BITS: u32 = 3;

pub struct Wants;
pub struct Shelves;
struct Counters;

impl List for Wants {
    type Row = Want;
}

impl List for Shelves {
    type Row = Supply;
}

impl List for Counters {
    type Row = Supply;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Buyers {
    Shoppers,
    Firms,
}

impl Buyers {
    pub fn of(market: Market) -> &'static [Self] {
        match market {
            Market::Household | Market::Consumer(_) => &[Self::Shoppers],
            Market::Input(Good::Grain | Good::Flour) => &[Self::Shoppers, Self::Firms],
            _ => &[Self::Firms],
        }
    }

    fn counter(self) -> Counter {
        match self {
            Self::Shoppers => Counter::Shop,
            Self::Firms => Counter::Warehouse,
        }
    }

    fn levels(self, config: &Configuration, homes: Homes) -> Vec<Level> {
        match self {
            Self::Shoppers => homes.levels(config),
            Self::Firms => config.towns.nationwide(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Homes {
    Towns,
    Circles,
}

impl Homes {
    pub fn of(config: &Configuration, market: MarketFlag) -> Self {
        match (market, config.shop_discovery as usize) {
            (MarketFlag::Household, 0..EVERY_SHOP) => Self::Circles,
            _ => Self::Towns,
        }
    }

    fn levels(self, config: &Configuration) -> Vec<Level> {
        match self {
            Self::Towns => config.towns.markets.clone(),
            Self::Circles => std::iter::once(Level {
                places: Places::Circles {
                    per_mille: config.shop_discovery as usize,
                },
                shortest_trip: 0,
            })
            .chain(config.towns.markets.last().cloned())
            .collect(),
        }
    }
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SellerKind {
    Dealer = 0,
    Direct = 1,
    Factory = 2,
    Store = 3,
    Home = 4,
}
}

impl SellerKind {
    const DEALERS: u32 = 1 << Self::Dealer as u32;
    const OUTLETS: u32 = Self::DEALERS | 1 << Self::Direct as u32;
    const PRODUCERS: u32 = 1 << Self::Direct as u32 | 1 << Self::Factory as u32;
    const FIRMS: u32 = Self::DEALERS | Self::PRODUCERS | 1 << Self::Store as u32;
    const EVERYONE: u32 = Self::FIRMS | 1 << Self::Home as u32;
}

#[cube]
fn seller_kind(economy: &EconomyView<'_>, seller: u32) -> u32 {
    let mut kind = Code::<SellerKind>::of(SellerKind::Factory);
    if economy.profiles.at(Ref::new(seller)).kind().is_household() {
        kind.set(SellerKind::Home);
    } else if pricing::distributor(&economy.ledger, seller) {
        kind.set(SellerKind::Dealer);
    } else if pricing::merchant(&economy.ledger, seller) {
        kind.set(SellerKind::Store);
    } else if production::outlets::sells_direct(&economy.ledger, economy.profiles, seller) {
        kind.set(SellerKind::Direct);
    }
    kind.bits()
}

#[derive(CubeType)]
pub struct BuyerTerms {
    pub access: u32,
    pub limit: u32,
    pub rate: u32,
    keenness: u32,
}

#[cube]
impl BuyerTerms {
    pub fn new(
        economy: &EconomyView<'_>,
        control: &mut [u32],
        parameters: &EconomyParameters,
        buyer: u32,
        #[comptime] buyers: Buyers,
    ) -> BuyerTerms {
        match comptime!(buyers) {
            Buyers::Shoppers => BuyerTerms {
                access: comptime!(SellerKind::EVERYONE),
                limit: comptime!(LIMITLESS),
                rate: 0u32,
                keenness: 0u32,
            },
            Buyers::Firms => BuyerTerms::for_firm(economy, control, parameters, buyer),
        }
    }

    fn for_firm(
        economy: &EconomyView<'_>,
        control: &mut [u32],
        parameters: &EconomyParameters,
        buyer: u32,
    ) -> BuyerTerms {
        let config = economy.ledger.config;
        let good = parameters.traded_good();
        let mut terms = BuyerTerms {
            access: permitted(economy, buyer, good),
            limit: comptime!(LIMITLESS),
            rate: cartage::rate(config, good, 1),
            keenness: 0u32,
        };
        if good == good_word(Good::Construction) {
            terms.access = comptime!(SellerKind::PRODUCERS);
            terms.rate = 0;
        } else if pricing::merchant(&economy.ledger, buyer) {
            let ceiling = market::distribution::resale_ceiling(economy, buyer, good);
            terms.limit = ceiling - min(ceiling, 1);
            terms.access |= select(
                pricing::distributor(&economy.ledger, buyer),
                comptime!(Welcome::exempt(SellerKind::EVERYONE & !SellerKind::DEALERS)),
                0u32,
            );
        } else {
            terms.limit = processing_limit(economy, control, parameters, buyer);
        }
        terms.keenness = min(terms.limit, comptime!(HIGHEST_PRICE));
        terms
    }
}

fn listed_kinds(
    side: Buyers,
    market: MarketFlag,
    stores: StoreNetwork,
    home: HomeProduction,
) -> u32 {
    let anyone = match home {
        HomeProduction::Unavailable => SellerKind::EVERYONE,
        HomeProduction::Available => SellerKind::FIRMS,
    };
    match (side, market, stores) {
        (_, MarketFlag::Input(InputMarket::Construction), _) => SellerKind::PRODUCERS,
        (Buyers::Shoppers, MarketFlag::Household | MarketFlag::Consumer(_), _) => {
            SellerKind::EVERYONE
        }
        (Buyers::Shoppers, _, StoreNetwork::Separate) => 1 << SellerKind::Store as u32,
        (Buyers::Shoppers, MarketFlag::Input(InputMarket::Grain), _) => SellerKind::DEALERS,
        (Buyers::Firms, _, StoreNetwork::Separate) => SellerKind::DEALERS | SellerKind::PRODUCERS,
        _ => anyone,
    }
}

#[cube]
fn permitted(economy: &EconomyView<'_>, buyer: u32, good: u32) -> u32 {
    let config = economy.ledger.config;
    let dealer = pricing::distributor(&economy.ledger, buyer);
    let grain = good == good_word(Good::Grain);
    match comptime!(config.store_network) {
        StoreNetwork::Separate => {
            let large = pricing::shop(&economy.ledger, buyer)
                && economy.profiles.at(Ref::new(buyer)).capacity()
                    >= comptime!(EnterpriseModel::FACTORY_PURCHASE_CAPACITY);
            let restocking = select(
                grain,
                comptime!(SellerKind::DEALERS),
                comptime!(SellerKind::DEALERS | SellerKind::PRODUCERS),
            );
            let using = select(
                large,
                comptime!(SellerKind::DEALERS | SellerKind::PRODUCERS),
                comptime!(SellerKind::OUTLETS),
            );
            select(dealer, restocking, using)
        }
        StoreNetwork::Combined => {
            let anyone = comptime!(match config.home_production {
                HomeProduction::Unavailable => SellerKind::EVERYONE,
                HomeProduction::Available => SellerKind::FIRMS,
            });
            let milling =
                economy.profiles.at(Ref::new(buyer)).kind().bits() == good_word(Good::Flour);
            let grain_sellers = select(
                milling,
                comptime!(SellerKind::OUTLETS),
                comptime!(SellerKind::DEALERS),
            );
            let restocking = select(grain, 0u32, anyone & comptime!(!SellerKind::DEALERS));
            select(dealer, restocking, select(grain, grain_sellers, anyone))
        }
    }
}

#[cube]
fn processing_limit(
    economy: &EconomyView<'_>,
    control: &mut [u32],
    parameters: &EconomyParameters,
    buyer: u32,
) -> u32 {
    let ledger = &economy.ledger;
    let config = ledger.config;
    let output = economy.profiles.at(Ref::new(buyer)).kind().bits();
    let processor = output == good_word(Good::Flour) || output == good_word(Good::Bread);
    let mut limit = u32::new(comptime!(LIMITLESS as i64));
    if comptime!(config.economy == Economy::Industrial)
        && config.price_response > 0
        && processor
        && ledger
            .code::<EnterpriseModel>(buyer)
            .is(EnterpriseModel::Producer)
        && ledger.number(Field::FirstInput, buyer) == parameters.traded_good()
    {
        let inputs = ledger.number(Field::FirstInputTicks, buyer);
        let stock = ledger
            .stock_with_transit(parameters.traded_good(), buyer)
            .record(control);
        if !lt(stock, ticks(inputs, 0)) {
            let labor = firms::batch_payroll(ledger, buyer);
            let revenue = times32(
                ledger.number(Field::Price, buyer),
                ledger.number(Field::OutputTicks, buyer),
            );
            limit = min(
                whole(divide(positive(revenue, labor), max(inputs, 1))),
                comptime!(LIMITLESS),
            );
        }
    }
    limit
}

struct Rules {
    levels: Vec<Level>,
    side: Buyers,
}

impl Rules {
    fn of(config: &Configuration, side: Buyers, homes: Homes) -> Self {
        Self {
            levels: side
                .levels(config, homes)
                .into_iter()
                .chain([Level {
                    places: Places::Shelves {
                        side: config.map_size,
                        rounds: BROWSING_ROUNDS,
                    },
                    shortest_trip: 0,
                }])
                .collect(),
            side,
        }
    }

    fn ladder(&self, config: &Configuration) -> Ladder<'_> {
        Ladder {
            levels: &self.levels,
            want_bits: TURN_BITS
                + match self.side {
                    Buyers::Shoppers => 0,
                    Buyers::Firms => PRICE_BITS,
                },
            supply_bits: TURN_BITS + PRICE_BITS,
            wants: Sharing::ProRata,
            supplies: Sharing::CheapestFirst,
            prices: PriceOrder::CheapestFirst,
            fare: Fare {
                speed: config.shipment_speed,
                reach: config.search_radius,
            },
        }
    }
}

pub struct Joint<'a> {
    pub booths: Vec<Booth<'a>>,
    pub purses: &'a Purses,
    pub room: &'a Room,
}

impl Joint<'_> {
    fn rules(&self) -> Option<Rules> {
        self.booths
            .first()
            .map(|booth| Rules::of(booth.world.config(), booth.stall.side, booth.pitch().homes))
    }

    fn days(&self) -> Vec<Play<'_>> {
        self.booths
            .iter()
            .enumerate()
            .map(|(place, booth)| {
                booth
                    .day()
                    .supply::<RoomView>(move || self.room.view(place))
            })
            .collect()
    }
}

struct Listings {
    wants: StreamStore,
    stock: StreamStore,
    shelves: StreamStore,
}

impl Listings {
    fn of(day: &Play<'_>) -> Self {
        Self {
            wants: day.list::<Wants>(),
            stock: day.list::<Counters>(),
            shelves: day.list::<Shelves>(),
        }
    }

    fn stand(&self) -> Stand<'_> {
        Stand {
            wants: &self.wants,
            supplies: vec![&self.stock],
        }
    }

    fn claimed<'a>(&self, cleared: &'a Cleared) -> Claimed<'a> {
        cleared.claimed(self.wants.capacity)
    }
}

pub struct Assignment {
    pub wants: StreamStore,
    pub shelves: StreamStore,
    pub trades: StreamStore,
    pub cleared: Cleared,
}

impl Assignment {
    pub fn side_by_side(world: &World, joints: &[Joint<'_>]) -> Result<Vec<Vec<Self>>> {
        let device = &world.device;
        let config = world.config();
        let days = joints.iter().map(Joint::days).collect::<Vec<_>>();
        Play::together(days.iter().flatten())
            .run(list_buyers)
            .run(list_shops);
        let listings = days
            .iter()
            .map(|days| days.iter().map(Listings::of).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let rules = joints.iter().filter_map(Joint::rules).collect::<Vec<_>>();
        let ladders = rules
            .iter()
            .map(|rules| rules.ladder(config))
            .collect::<Vec<_>>();
        let stands = listings
            .iter()
            .map(|listings| listings.iter().map(Listings::stand).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let pools = joints
            .iter()
            .map(|joint| joint.purses.pool(joint.room))
            .collect::<Vec<_>>();
        let bazaars = ladders
            .iter()
            .zip(&stands)
            .zip(&pools)
            .map(|((ladder, stands), pool)| Bazaar {
                ladder,
                stands,
                pool: Some(pool),
            })
            .collect::<Vec<_>>();
        let cleared = Bazaar::clear_all(device, &bazaars)?;
        let claimed = listings
            .iter()
            .flatten()
            .zip(cleared.iter().flatten())
            .map(|(listings, cleared)| listings.claimed(cleared))
            .collect::<Vec<_>>();
        let mut trades = TradeBook::lists(device, &claimed).into_iter();
        drop(stands);
        Ok(listings
            .into_iter()
            .zip(cleared)
            .map(|(listings, cleared)| {
                listings
                    .into_iter()
                    .zip(cleared)
                    .zip(trades.by_ref())
                    .map(|((listings, cleared), trades)| Self {
                        wants: listings.wants,
                        shelves: listings.shelves,
                        trades,
                        cleared,
                    })
                    .collect()
            })
            .collect())
    }
}

#[cube]
fn place_in_line(actor: u32, parameters: &EconomyParameters) -> u32 {
    mix(actor ^ mix(parameters.settlement_rotation)) >> comptime!(u32::BITS - TURN_BITS)
}

#[cube]
fn circle(actor: u32, parameters: &EconomyParameters) -> u32 {
    mix(actor ^ mix(parameters.day ^ mix(parameters.traded_good())))
        >> comptime!(u32::BITS - LOT_BITS)
}

#[cube]
fn home(
    pitch: &Pitch,
    towns: &HomeTowns,
    profiles: &Profiles<Reading>,
    parameters: &EconomyParameters,
    actor: u32,
    regular: u32,
) -> u32 {
    match comptime!(pitch.homes) {
        Homes::Towns => towns.of(profiles.at(Ref::new(actor)).location()),
        Homes::Circles => circle(regular, parameters),
    }
}

#[system(over = Budget)]
fn list_buyers(
    budget: BudgetRow,
    books: Books,
    mut control: Control,
    towns: HomeTowns,
    stall: Stall,
    pitch: Pitch,
    terms: Config<EconomyParameters>,
    mut wants: Listing<Wants>,
) {
    let errand = At::<Errand>::new(stall.errand);
    if !equal(budget.power(errand), zero()) {
        let row = budget.id().row();
        let buyer = stall.first_buyer + row;
        let economy = EconomyView::of(&books);
        let buying = BuyerTerms::new(
            &economy,
            &mut control.words,
            &terms.value,
            buyer,
            comptime!(stall.side),
        );
        let shop = economy.ledger.number(Field::BreadShop, buyer);
        let regular = select(shop > 0, shop - 1, buyer);
        let place = books.profiles.at(Ref::new(buyer)).location();
        wants.list(Want {
            owner: row,
            home: home(
                &pitch,
                &towns,
                &books.profiles,
                &terms.value,
                buyer,
                regular,
            ),
            node: 0u32,
            rank: buying.keenness << comptime!(TURN_BITS) | place_in_line(buyer, &terms.value),
            access: buying.access,
            limit: buying.limit,
            rate: buying.rate,
            x: place.x,
            y: place.y,
            amount: ticks(whole(budget.wanted(errand)), 0),
            budget: opening_budget(&stall, &budget),
        });
    }
}

#[derive(CubeType)]
struct Shop {
    row: u32,
    seller: u32,
    kind: u32,
    home: u32,
    quote: u32,
}

#[cube]
impl Shop {
    fn offer(
        &self,
        profiles: &Profiles<Reading>,
        parameters: &EconomyParameters,
        amount: Ticks,
    ) -> Supply {
        let place = profiles.at(Ref::new(self.seller)).location();
        Supply {
            owner: self.row,
            kind: self.kind,
            home: self.home,
            node: 0u32,
            rank: min(self.quote, comptime!(HIGHEST_PRICE)) << comptime!(TURN_BITS)
                | self.kind << comptime!(TURN_BITS - KIND_BITS)
                | place_in_line(self.seller, parameters) >> comptime!(KIND_BITS),
            price: self.quote,
            x: place.x,
            y: place.y,
            amount: ticks(whole(amount), 0),
        }
    }
}

#[system(over = Seller)]
fn list_shops(
    id: RowId,
    books: Books,
    tables: MarketTables,
    towns: HomeTowns,
    stall: Stall,
    pitch: Pitch,
    terms: Config<EconomyParameters>,
    mut room: ResMut<RoomView>,
    mut counters: Listing<Counters>,
    mut shelves: Listing<Shelves>,
) {
    let seller = stall.first_seller + id.row;
    let tables = &tables;
    let economy = EconomyView::of(&books);
    if discoverable(tables, &economy, &terms.value, seller) {
        let good = terms.value.traded_good();
        let stock = Stock::new(tables, &economy, seller, good);
        let kind = seller_kind(&economy, seller);
        let listed = comptime!(listed_kinds(
            stall.side,
            terms.value.market,
            books.config.store_network,
            books.config.home_production,
        ));
        if stock.quote > 0 && (listed >> kind) & 1 == 1 {
            let shop = Shop {
                row: id.row,
                seller,
                kind,
                home: home(
                    &pitch,
                    &towns,
                    &books.profiles,
                    &terms.value,
                    seller,
                    seller,
                ),
                quote: stock.quote,
            };
            shelves.list(shop.offer(&books.profiles, &terms.value, stock.available));
            let opening = handling::opening(
                &economy,
                seller,
                good,
                stall.goods,
                stock.available,
                comptime!(stall.side.counter()),
                comptime!(pitch.start),
            );
            if stock.offered && !equal(minimum(opening.stock, opening.capacity), zero()) {
                counters.list(shop.offer(&books.profiles, &terms.value, opening.offered));
                room.value.open(id.row, &opening);
            }
        }
    }
}
