use super::{
    crew::Crew,
    eligibility::{Stock, discoverable},
    handling,
    purses::{Budgets, Customers, Purses, Shoppers, cell_of},
    stall::{Booth, Pitch, Seller, Stall, whole},
};
use crate::market::eligibility::{Marketplace, Trader};
use crate::{configuration::Configuration, *};
use anyhow::Result;
use bad_econ_core::gpu::random::mix;
use bad_econ_core::table::Reading;
use bad_econ_core::{
    list::{List, Listed, Listing},
    model,
    operator::{
        Bazaar, Fare, LOT_BITS, Ladder, Level, MatchedTrades, Places, PriceOrder, Purchases, Room,
        RoomView, Sharing, Stand, Supply, Want, Welcome,
    },
    play::Play,
    stream::StreamStore,
    system::{Config, ResMut, RowId},
};
use bad_econ_domain::{Economy, Market, codes::word_codes, enterprise::EnterpriseModel};
use bad_econ_world::{
    business::{batch_payroll, distributor, merchant, shop},
    host::Control,
    stock::stock_with_transit,
    tables::{ActorView, Actors, Firms},
    towns::HomeTowns,
    world::World,
};

pub(super) const LIMITLESS: u32 = u32::MAX / 2;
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

#[calculation]
fn seller_kind(profiles: &Profiles<Reading>, seller: &ActorView) -> u32 {
    let mut kind = Code::<SellerKind>::of(SellerKind::Factory);
    if profiles.at(Ref::beside(seller.id())).kind().is_household() {
        kind.set(SellerKind::Home);
    } else if distributor(seller) {
        kind.set(SellerKind::Dealer);
    } else if merchant(seller) {
        kind.set(SellerKind::Store);
    } else if production::outlets::sells_direct(profiles, seller) {
        kind.set(SellerKind::Direct);
    }
    kind.bits()
}

#[value]
pub struct BuyerTerms {
    pub access: u32,
    pub limit: u32,
    pub rate: u32,
    keenness: u32,
}

#[calculation]
impl BuyerTerms {
    pub fn new(
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        buyer: &Trader,
        parameters: &EconomyParameters,
        #[fixed] buyers: Buyers,
        control: &mut [u32],
    ) -> BuyerTerms {
        match const { buyers } {
            Buyers::Shoppers => BuyerTerms {
                access: const { SellerKind::EVERYONE },
                limit: const { LIMITLESS },
                rate: 0u32,
                keenness: 0u32,
            },
            Buyers::Firms => BuyerTerms::for_firm(config, profiles, buyer, parameters, control),
        }
    }

    fn for_firm(
        config: &EconomyConfig,
        profiles: &Profiles<Reading>,
        buyer: &Trader,
        parameters: &EconomyParameters,
        control: &mut [u32],
    ) -> BuyerTerms {
        let good = parameters.traded_good();
        let mut terms = BuyerTerms {
            access: permitted(config, profiles, &buyer.actor, good),
            limit: const { LIMITLESS },
            rate: cartage::rate(config, good, 1),
            keenness: 0u32,
        };
        if good == good_word(Good::Construction) {
            terms.access = const { SellerKind::PRODUCERS };
            terms.rate = 0;
        } else if merchant(&buyer.actor) {
            let ceiling = market::distribution::resale_ceiling(profiles, buyer, good);
            terms.limit = ceiling - min(ceiling, 1);
            terms.access |= select(
                distributor(&buyer.actor),
                const { Welcome::exempt(SellerKind::EVERYONE & !SellerKind::DEALERS) },
                0u32,
            );
        } else {
            terms.limit = processing_limit(config, profiles, &buyer.actor, parameters, control);
        }
        terms.keenness = min(terms.limit, const { HIGHEST_PRICE });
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

#[calculation]
fn permitted(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    buyer: &ActorView,
    good: u32,
) -> u32 {
    let dealer = distributor(buyer);
    let grain = good == good_word(Good::Grain);
    match const { config.store_network } {
        StoreNetwork::Separate => {
            let large = shop(buyer)
                && profiles.at(Ref::beside(buyer.id())).typical_capacity()
                    >= const { EnterpriseModel::FACTORY_PURCHASE_CAPACITY };
            let restocking = select(
                grain,
                const { SellerKind::DEALERS },
                const { SellerKind::DEALERS | SellerKind::PRODUCERS },
            );
            let using = select(
                large,
                const { SellerKind::DEALERS | SellerKind::PRODUCERS },
                const { SellerKind::OUTLETS },
            );
            select(dealer, restocking, using)
        }
        StoreNetwork::Combined => {
            let anyone = const {
                match config.home_production {
                    HomeProduction::Unavailable => SellerKind::EVERYONE,
                    HomeProduction::Available => SellerKind::FIRMS,
                }
            };
            let milling =
                profiles.at(Ref::beside(buyer.id())).kind().bits() == good_word(Good::Flour);
            let grain_sellers = select(
                milling,
                const { SellerKind::OUTLETS },
                const { SellerKind::DEALERS },
            );
            let restocking = select(grain, 0u32, anyone & const { !SellerKind::DEALERS });
            select(dealer, restocking, select(grain, grain_sellers, anyone))
        }
    }
}

#[calculation]
fn processing_limit(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    buyer: &ActorView,
    parameters: &EconomyParameters,
    control: &mut [u32],
) -> u32 {
    let output = profiles.at(Ref::beside(buyer.id())).kind().bits();
    let processor = output == good_word(Good::Flour) || output == good_word(Good::Bread);
    let mut limit = const { LIMITLESS };
    if (const { config.economy == Economy::Industrial })
        && config.price_response > 0
        && processor
        && buyer
            .code::<EnterpriseModel>()
            .is(EnterpriseModel::Producer)
        && buyer.first_input.extract(LOW_WORD) == parameters.traded_good()
    {
        let inputs = buyer.first_input_ticks.extract(LOW_WORD);
        let stock = stock_with_transit(buyer, parameters.traded_good()).record(control);
        if !lt(stock, ticks(inputs, 0)) {
            let labor = batch_payroll(buyer);
            let revenue = times32(
                buyer.price.extract(LOW_WORD),
                buyer.output_ticks.extract(LOW_WORD),
            );
            limit = min(
                whole(divide(positive(revenue, labor), max(inputs, 1))),
                const { LIMITLESS },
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
            fare: Fare::new(config.shipment_speed, config.search_radius),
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
    buyers: usize,
    wants: StreamStore,
    stock: StreamStore,
    shelves: StreamStore,
}

impl Listings {
    fn of(joint: &Joint<'_>, day: &Play<'_>) -> Self {
        Self {
            buyers: joint.purses.buyers(),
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
}

pub struct Assignment {
    pub trades: MatchedTrades,
    pub outstanding: Outstanding,
}

pub struct Outstanding {
    pub shelves: StreamStore,
    pub unmet: StreamStore,
}

impl Assignment {
    pub fn side_by_side(world: &World, joints: &[Joint<'_>]) -> Result<Vec<Vec<Self>>> {
        let device = &world.device;
        let config = world.config();
        let days = joints.iter().map(Joint::days).collect::<Vec<_>>();
        joints.iter().zip(&days).for_each(|(joint, days)| {
            days.iter()
                .zip(joint.purses.customers())
                .for_each(|(day, customers)| {
                    day.hand_over::<Customers>(customers.clone());
                });
        });
        Play::together(days.iter().flatten())
            .run(list_buyers)
            .run(list_shops);
        let listings = joints
            .iter()
            .zip(&days)
            .map(|(joint, days)| {
                let listings = days.iter().map(|day| Listings::of(joint, day));
                listings.collect::<Vec<_>>()
            })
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
        drop(stands);
        let mut purchases = Vec::new();
        let outstanding = listings
            .into_iter()
            .zip(cleared)
            .map(|(listings, cleared)| {
                listings
                    .into_iter()
                    .zip(cleared)
                    .map(|(listing, cleared)| {
                        let unmet = cleared.unmet(device);
                        purchases.push(cleared.for_buyers(listing.buyers));
                        Outstanding {
                            shelves: listing.shelves,
                            unmet,
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut trades = Purchases::sort(device, purchases).into_iter();
        Ok(outstanding
            .into_iter()
            .map(|group| {
                group
                    .into_iter()
                    .zip(trades.by_ref())
                    .map(|(outstanding, trades)| Self {
                        trades,
                        outstanding,
                    })
                    .collect()
            })
            .collect())
    }
}

#[calculation]
fn place_in_line(actor: u32, parameters: &EconomyParameters) -> u32 {
    mix(actor ^ mix(parameters.market_lot)) >> const { u32::BITS - TURN_BITS }
}

#[calculation]
fn circle(actor: u32, parameters: &EconomyParameters) -> u32 {
    mix(actor ^ mix(parameters.day ^ mix(parameters.traded_good())))
        >> const { u32::BITS - LOT_BITS }
}

#[calculation]
fn home(
    pitch: &Pitch,
    towns: &HomeTowns,
    profiles: &Profiles<Reading>,
    parameters: &EconomyParameters,
    actor: u32,
    regular: u32,
) -> u32 {
    match const { pitch.homes } {
        Homes::Towns => towns.of(profiles.at(Ref::new(actor)).location()),
        Homes::Circles => circle(profiles.at(Ref::new(regular)).sequence(), parameters),
    }
}

#[model(Listed<Customers>)]
fn list_buyers(
    id: RowId,
    customers: Listed<Customers>,
    shoppers: Shoppers,
    budgets: Budgets,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    mut control: Control,
    towns: HomeTowns,
    crew: Crew,
    pitch: Pitch,
    terms: Config<EconomyParameters>,
    mut wants: Listing<Wants>,
) {
    if customers.holds(id.row) && funded(&crew.stall, &shoppers, &budgets, &customers, id.row) {
        let row = customers.at(id.row).row;
        let cell = cell_of(&crew.stall, &shoppers, crew.stall.first_buyer + row);
        let budget = budgets.at(cell.target());
        let buyer = crew.leader(row);
        let shopper = Trader::at(&actors, &firms, buyer);
        let buying = BuyerTerms::new(
            &config,
            &profiles,
            &shopper,
            &terms.value,
            const { crew.stall.side },
            &mut control.words,
        );
        let shop = shopper.actor.bread_shop().extract(LOW_WORD);
        let regular = select(shop > 0, shop - 1, buyer);
        let place = profiles.at(Ref::new(buyer)).location();
        wants.list(Want {
            owner: row,
            home: home(&pitch, &towns, &profiles, &terms.value, buyer, regular),
            node: 0u32,
            rank: buying.keenness << const { TURN_BITS }
                | place_in_line(profiles.at(Ref::new(buyer)).sequence(), &terms.value),
            access: buying.access,
            limit: min(buying.limit, budget.limit()),
            rate: buying.rate,
            x: place.x,
            y: place.y,
            amount: ticks(whole(budget.wanted()), 0),
            budget: budget.opening(),
        });
    }
}

#[calculation]
fn funded(
    stall: &Stall,
    shoppers: &Shoppers,
    budgets: &Budgets,
    customers: &Listed<Customers>,
    at: u32,
) -> bool {
    let buyer = stall.first_buyer + customers.at(at).row;
    let cell = cell_of(stall, shoppers, buyer);
    !equal(budgets.at(cell.target()).power(), zero())
}

#[value]
struct Shop {
    row: u32,
    seller: u32,
    kind: u32,
    home: u32,
    quote: u32,
}

#[calculation]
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
            rank: min(self.quote, const { HIGHEST_PRICE }) << const { TURN_BITS }
                | self.kind << const { TURN_BITS - KIND_BITS }
                | place_in_line(profiles.at(Ref::new(self.seller)).sequence(), parameters)
                    >> const { KIND_BITS },
            price: self.quote,
            x: place.x,
            y: place.y,
            amount: ticks(whole(amount), 0),
        }
    }
}

#[model(Seller)]
fn list_shops(
    id: RowId,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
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
    let market = Marketplace::new(&tables, &config, &profiles);
    let trader = Trader::at(&actors, &firms, seller);
    if discoverable(&market, &terms.value, &trader) {
        let good = terms.value.traded_good();
        let stock = Stock::new(&market, &trader, good);
        let kind = seller_kind(&profiles, &trader.actor);
        let listed = const {
            listed_kinds(
                stall.side,
                terms.value.market,
                config.store_network,
                config.home_production,
            )
        };
        if stock.quote > 0 && (listed >> kind) & 1 == 1 {
            let shop = Shop {
                row: id.row,
                seller,
                kind,
                home: home(&pitch, &towns, &profiles, &terms.value, seller, seller),
                quote: stock.quote,
            };
            shelves.list(shop.offer(&profiles, &terms.value, stock.available));
            let opening = handling::opening(
                &market,
                &trader,
                good,
                stall.goods,
                stock.available,
                const { stall.side },
                const { pitch.start },
            );
            if stock.offered && !equal(minimum(opening.stock, opening.capacity), zero()) {
                counters.list(shop.offer(&profiles, &terms.value, opening.offered));
                room.value.open(id.row, &opening);
            }
        }
    }
}
