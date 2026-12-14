use super::{
    alarms::Alarms,
    demand::FoodSearchResult,
    eligibility::{Stock, discoverable},
    exchange::brokerage::{IntroductionStand, Introductions},
    feedback::unfilled_offset,
    handling,
    manifest::Carried,
    posting::{Postings, SupplierMemory},
    proposals::MarketProposal,
    purses::{BuyerRows, Estimates, Purse, Purses},
    search::{BuyerDemand, SearchColumn, mark_order},
    work::MarketWork,
};
use crate::{configuration::Configuration, *};
use anyhow::{Context, Result};
use bad_econ_compute::{
    Device,
    gpu::{control::ControlWords, random::mix},
    parallel::{
        ScanMode,
        crew::Chunk,
        scan_minimum,
        scatter::{ScatterGroups, ScatterSlots},
    },
    storage::rows::{Columns, ColumnsMut},
    system::Tiling,
};
use bad_econ_core::{
    operator::{
        Cleared, Fare, LOT_BITS, Ladder, Level, Places, Pool, PriceOrder, Room, RoomView, Sharing,
        Stand, Supply, TradeBook, TradeRows, Want, Welcome, compact, supply,
    },
    stream::{Counts, FieldSpan, RecordLoad, StreamStore},
};
use bad_econ_core::{record, system, system::Config};
use bad_econ_domain::{Economy, Market, codes::word_codes, enterprise::EnterpriseModel};
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    tables::{actor, firm},
    transport::NetworkActivity,
};
use burn_wgpu::CubeTensor;

const LIMITLESS: u32 = u32::MAX / 2;
const PRICE_BITS: u32 = 20;
const HIGHEST_PRICE: u32 = (1 << PRICE_BITS) - 1;
const TURN_BITS: u32 = 8;
const COMPARED_SHOPS: u32 = 8;
const SHELF_WINDOW: u32 = 128;
const BROWSING_ROUNDS: usize = 2;
const EVERY_SHOP: usize = 1_000;
const KIND_BITS: u32 = 3;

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
    if economy.actors.kind(seller).is_household() {
        kind.set(SellerKind::Home);
    } else if pricing::distributor(&economy.ledger, seller) {
        kind.set(SellerKind::Dealer);
    } else if pricing::merchant(&economy.ledger, seller) {
        kind.set(SellerKind::Store);
    } else if production::outlets::sells_direct(&economy.ledger, &economy.actors, seller) {
        kind.set(SellerKind::Direct);
    }
    kind.bits()
}

#[derive(CubeType)]
struct BuyerTerms {
    access: u32,
    limit: u32,
    rate: u32,
    keenness: u32,
}

#[derive(CubeType)]
struct Place {
    x: u32,
    y: u32,
    home: u32,
}

#[derive(CubeType)]
struct Claim {
    row: u32,
    turn: u32,
    wanted: Ticks,
    budget: Ticks,
}

#[cube]
impl BuyerTerms {
    fn store_want(&self, records: &mut Words, capacity: u32, place: &Place, claim: Claim) {
        Want::store(
            records,
            capacity,
            claim.row,
            Want {
                owner: claim.row,
                home: place.home,
                node: 0u32,
                rank: self.keenness << comptime!(TURN_BITS) | claim.turn,
                access: self.access,
                limit: self.limit,
                rate: self.rate,
                x: place.x,
                y: place.y,
                amount: ticks(whole(claim.wanted), 0),
                budget: claim.budget,
            },
        );
    }

    fn new(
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
            rate: cartage::rate(config, 1),
            keenness: 0u32,
        };
        if good == good_word(Good::Construction) {
            terms.access = comptime!(SellerKind::PRODUCERS);
            terms.rate = 0;
        } else if pricing::distributor(&economy.ledger, buyer) {
            let ceiling = market::distribution::resale_ceiling(economy, buyer, good);
            terms.limit = ceiling - min(ceiling, 1);
            terms.access |= comptime!(Welcome::exempt(SellerKind::EVERYONE & !SellerKind::DEALERS));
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
fn serves(
    actors: &ActorTable,
    parameters: &EconomyParameters,
    buyer: u32,
    #[comptime] side: Buyers,
) -> bool {
    let household = actors.kind(buyer).is_household();
    match comptime!(side) {
        Buyers::Shoppers => household,
        Buyers::Firms => !household || parameters.traded_good() == good_word(Good::Construction),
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
                && economy.actors.capacity(buyer)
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
            let milling = economy.actors.kind(buyer).bits() == good_word(Good::Flour);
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
    let output = economy.actors.kind(buyer).bits();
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
        let inputs = ledger.number(Field::InputTicks, buyer);
        let stock = ledger
            .stock_with_transit(parameters.traded_good(), buyer)
            .record(control);
        if !lt(stock, ticks(inputs, 0)) {
            let labor = times32(
                ledger.number(Field::Wage, buyer),
                ledger.number(Field::LaborMinutes, buyer),
            );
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

#[derive(Default)]
pub struct Settlement {
    pub posted: Option<TradeBook>,
    pub railed: Option<TradeBook>,
    pub waved: Option<TradeBook>,
}

#[derive(Clone, Copy)]
pub struct SellerRows {
    pub first: usize,
    pub count: usize,
}

struct Shelves {
    counts: Counts,
    rows: StreamStore,
    sellers: SellerRows,
}

struct Shops {
    stock: StreamStore,
    shelves: StreamStore,
    sellers: SellerRows,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Handling {
    Whole,
    Shared,
}

#[derive(Clone, Copy)]
struct Stalls<'a> {
    side: Buyers,
    homes: Homes,
    handling: Handling,
    goods: u32,
    room: &'a Room,
    stand: usize,
}

impl Shops {
    fn list(
        host: &EconomyHost<'_>,
        parameters: &EconomyParameters,
        sellers: SellerRows,
        stalls: Stalls<'_>,
    ) -> Self {
        let device = host.device();
        let config = host.config();
        let [stock, shelves] = ["stock", "shelves"]
            .map(|label| StreamStore::new::<Supply>(device, label, sellers.count, 0));
        host.dispatch::<_, ShopInput>(
            list_shops,
            Tiling::whole(ITEMS, sellers.count, device.workgroup()),
            |_| ShopInputLaunch {
                side: stalls.side,
                towns: config.towns.towns.buffer_arg(),
                grid: config.towns.grid().launch(),
                homes: stalls.homes,
                tables: config.commercial_tables(),
                first_seller: sellers.first as u32,
                stock_flags: stock.flags().buffer_arg(),
                stock: stock.records().buffer_arg(),
                shelf_flags: shelves.flags().buffer_arg(),
                shelves: shelves.records().buffer_arg(),
                capacity: sellers.count as u32,
                parameters: parameters.launch(),
                handling: stalls.handling,
                goods: stalls.goods,
                room: stalls.room.view(stalls.stand),
            },
        );
        Self {
            stock,
            shelves,
            sellers,
        }
    }
}

struct Listing {
    buyers: CubeTensor,
    wanted: CubeTensor,
    wants: StreamStore,
    jobs: usize,
    shops: Shops,
}

struct Rules {
    levels: Vec<Level>,
    side: Buyers,
}

impl Rules {
    fn alone(config: &Configuration, market: MarketFlag, side: Buyers) -> Self {
        Self {
            levels: side.levels(config, Homes::of(config, market)),
            side,
        }
    }

    fn joint(config: &Configuration, side: Buyers) -> Self {
        Self {
            levels: side
                .levels(config, Homes::Towns)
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

impl Listing {
    fn queued(
        host: &EconomyHost<'_>,
        market: &MarketWork,
        parameters: &EconomyParameters,
        sellers: SellerRows,
        side: Buyers,
    ) -> Result<Self> {
        let device = host.device();
        let config = host.config();
        let homes = Homes::of(config, parameters.market);
        let jobs = ControlWords::single(device, host.control(), flags::SEARCHES_WORD)? as usize;
        let rows = jobs.max(1);
        let buyers = device.empty(rows);
        let wanted = device.empty(rows * TICK_WORDS);
        let wants = StreamStore::new::<Want>(device, "wants", rows, 0);
        host.dispatch::<_, BuyerInput>(
            list_buyers,
            Tiling::whole(ITEMS, rows, device.workgroup()),
            |_| BuyerInputLaunch {
                side,
                towns: config.towns.towns.buffer_arg(),
                grid: config.towns.grid().launch(),
                homes,
                requests: market.searches.requests.buffer_arg(),
                buyers: buyers.buffer_arg(),
                wants: wanted.buffer_arg(),
                flags: wants.flags().buffer_arg(),
                records: wants.records().buffer_arg(),
                jobs: jobs as u32,
                capacity: rows as u32,
                parameters: parameters.launch(),
            },
        );
        let stalls = Stalls {
            side,
            homes,
            handling: Handling::Whole,
            goods: 0,
            room: &Room::new(device, 1, vec![0]),
            stand: 0,
        };
        Ok(Self {
            buyers,
            wanted,
            wants,
            jobs,
            shops: Shops::list(host, parameters, sellers, stalls),
        })
    }

    fn joint(host: &EconomyHost<'_>, joint: &JointMarkets<'_>, index: usize) -> Self {
        let device = host.device();
        let config = host.config();
        let parameters = &joint.markets[index];
        let rows = joint.buyers.count;
        let buyers = device.empty(rows);
        let wanted = device.empty(rows * TICK_WORDS);
        let wants = StreamStore::new::<Want>(device, "wants", rows, 0);
        host.dispatch::<_, JointInput>(
            list_joint_buyers,
            Tiling::whole(ITEMS, rows, device.workgroup()),
            |_| JointInputLaunch {
                side: joint.side,
                first_buyer: joint.buyers.first as u32,
                towns: config.towns.towns.buffer_arg(),
                grid: config.towns.grid().launch(),
                alarm: joint.alarms.of(index).buffer_arg(),
                purse: joint.purses.purse(index),
                estimates: joint.purses.estimates(index),
                buyers: buyers.buffer_arg(),
                wants: wanted.buffer_arg(),
                flags: wants.flags().buffer_arg(),
                records: wants.records().buffer_arg(),
                capacity: rows as u32,
                parameters: parameters.launch(),
            },
        );
        let stalls = Stalls {
            side: joint.side,
            homes: Homes::Towns,
            handling: Handling::Shared,
            goods: joint
                .markets
                .iter()
                .fold(0, |goods, market| goods | 1 << market.good),
            room: joint.room,
            stand: index,
        };
        Self {
            buyers,
            wanted,
            wants,
            jobs: rows,
            shops: Shops::list(host, parameters, joint.sellers[index], stalls),
        }
    }

    fn clear(
        host: &EconomyHost<'_>,
        rules: &Rules,
        listings: Vec<Self>,
        pool: Option<&Pool<'_>>,
    ) -> Result<Vec<Assignment>> {
        let device = host.device();
        let stands = listings
            .iter()
            .map(|listing| Stand {
                wants: &listing.wants,
                supplies: vec![&listing.shops.stock],
            })
            .collect::<Vec<_>>();
        let cleared = rules
            .ladder(host.config())
            .clear_together(device, &stands, pool)?;
        Ok(listings
            .into_iter()
            .zip(cleared)
            .map(|(listing, cleared)| Assignment {
                book: cleared.by_claim(device, listing.wants.capacity),
                stock_left: cleared.supplies_left(device, 0),
                cleared,
                shelves: Shelves::new(host, &listing.shops.shelves, listing.shops.sellers),
                buyers: listing.buyers,
                wants: listing.wanted,
                jobs: listing.jobs,
                side: rules.side,
            })
            .collect())
    }
}

pub struct JointMarkets<'a> {
    pub side: Buyers,
    pub buyers: BuyerRows,
    pub markets: &'a [EconomyParameters],
    pub purses: &'a Purses,
    pub alarms: &'a Alarms,
    pub sellers: &'a [SellerRows],
    pub room: &'a Room,
}

pub struct Assignment {
    buyers: CubeTensor,
    wants: CubeTensor,
    jobs: usize,
    book: Option<TradeBook>,
    cleared: Cleared,
    stock_left: CubeTensor,
    shelves: Shelves,
    side: Buyers,
}

pub struct Introduced<'a> {
    pub market: usize,
    pub assignment: &'a Assignment,
    pub parameters: &'a EconomyParameters,
    pub introductions: &'a Introductions,
}

impl Assignment {
    pub fn new(
        host: &EconomyHost<'_>,
        market: &MarketWork,
        parameters: &EconomyParameters,
        sellers: SellerRows,
        side: Buyers,
    ) -> Result<Self> {
        let listing = Listing::queued(host, market, parameters, sellers, side)?;
        let rules = Rules::alone(host.config(), parameters.market, side);
        Listing::clear(host, &rules, vec![listing], None)?
            .pop()
            .context("the only listing clears")
    }

    pub fn together(host: &EconomyHost<'_>, joint: &JointMarkets<'_>) -> Result<Vec<Self>> {
        let listings = (0..joint.markets.len())
            .map(|index| Listing::joint(host, joint, index))
            .collect();
        let rules = Rules::joint(host.config(), joint.side);
        Listing::clear(host, &rules, listings, Some(&joint.purses.pool(joint.room)))
    }

    pub fn book(&self) -> Option<&TradeBook> {
        self.book.as_ref()
    }

    pub fn settlement(
        &self,
        host: &EconomyHost<'_>,
        parameters: &EconomyParameters,
        market: Market,
        activity: NetworkActivity,
    ) -> Result<Settlement> {
        match (&self.book, self.side, market) {
            (None, ..) => Ok(Settlement::default()),
            (Some(book), Buyers::Firms, Market::Input(good)) if good != Good::Construction => {
                Ok(Settlement {
                    posted: Some(book.clone()),
                    railed: match activity {
                        NetworkActivity::Active => {
                            Self::carried(host, &[(self, parameters)])?.pop().flatten()
                        }
                        NetworkActivity::Dormant => None,
                    },
                    ..Settlement::default()
                })
            }
            (Some(book), ..) => Ok(Settlement {
                waved: Some(book.clone()),
                ..Settlement::default()
            }),
        }
    }

    pub fn carried(
        host: &EconomyHost<'_>,
        assigned: &[(&Self, &EconomyParameters)],
    ) -> Result<Vec<Option<TradeBook>>> {
        let device = host.device();
        assigned
            .iter()
            .filter_map(|(assignment, parameters)| {
                assignment.book().map(|book| (assignment, parameters, book))
            })
            .for_each(|(assignment, parameters, book)| {
                host.dispatch::<_, CarriageInput>(
                    flag_carriage,
                    Tiling::whole(ITEMS, book.trades.capacity, device.workgroup()),
                    |_| CarriageInputLaunch {
                        buyers: assignment.buyers.buffer_arg(),
                        first_seller: assignment.shelves.sellers.first as u32,
                        trades: book.trades.records().buffer_arg(),
                        trade_count: book.trades.capacity as u32,
                        flags: book.trades.flags().buffer_arg(),
                        parameters: parameters.launch(),
                    },
                );
            });
        let books = assigned
            .iter()
            .filter_map(|(assignment, _)| assignment.book());
        let mut flagged = TradeBook::flagged(device, &books.collect::<Vec<_>>())?.into_iter();
        Ok(assigned
            .iter()
            .map(|(assignment, _)| assignment.book().and_then(|_| flagged.next()).flatten())
            .collect())
    }

    pub fn orders(&self) -> usize {
        self.jobs
    }

    fn postings(&self) -> Option<Postings<'_>> {
        self.book.as_ref().map(|book| Postings {
            buyers: &self.buyers,
            claims: self.jobs,
            sellers: self.shelves.sellers,
            book,
            memory: SupplierMemory::Kept,
        })
    }

    pub fn carriage<'a>(
        &'a self,
        parameters: &EconomyParameters,
        carried: &'a TradeBook,
    ) -> Option<Carried<'a>> {
        self.book.as_ref().map(|book| Carried {
            good: parameters.good,
            buyers: &self.buyers,
            first_seller: self.shelves.sellers.first,
            book,
            carried,
        })
    }

    pub fn post(&self, host: &EconomyHost<'_>, parameters: &EconomyParameters, book: &TradeBook) {
        let postings = Postings {
            buyers: &self.buyers,
            claims: self.jobs,
            sellers: self.shelves.sellers,
            book,
            memory: SupplierMemory::Kept,
        };
        match self.side {
            Buyers::Shoppers => postings.post_purchases(host, parameters),
            Buyers::Firms => postings.post(host, parameters),
        }
    }

    pub fn purses_left(host: &EconomyHost<'_>, assignments: &[Self]) -> CubeTensor {
        let device = host.device();
        let buyers = assignments
            .iter()
            .map(Self::orders)
            .max()
            .unwrap_or(0)
            .max(1);
        let purses = device.empty(buyers * TICK_WORDS);
        device.clear(&purses);
        assignments.iter().for_each(|assignment| {
            let budgets = assignment.cleared.budgets_left(device);
            host.dispatch::<_, PurseInput>(
                gather_purses,
                Tiling::whole(ITEMS, buyers, device.workgroup()),
                |_| PurseInputLaunch {
                    budgets: budgets.buffer_arg(),
                    purses: purses.buffer_arg(),
                    buyers: assignment.orders() as u32,
                },
            );
        });
        purses
    }

    pub fn unmet(
        &self,
        host: &EconomyHost<'_>,
        parameters: &EconomyParameters,
        purses: &CubeTensor,
        alarm: &CubeTensor,
    ) -> Unmet {
        let device = host.device();
        let buyers = self.jobs;
        let sellers = self.shelves.sellers;
        let missed = ScatterGroups::new(device, buyers, sellers.count);
        let wanted = self.cleared.wants_left(device);
        let displays = self.shelves.display(host, parameters);
        host.dispatch::<_, UnmetInput>(
            name_unmet,
            Tiling::whole(ITEMS, buyers, device.workgroup()),
            |_| UnmetInputLaunch {
                window: self
                    .shelves
                    .window(&displays, parameters, self.side, Browsing::Alone),
                alarm: alarm.buffer_arg(),
                buyers: self.buyers.buffer_arg(),
                wanted: wanted.buffer_arg(),
                purses: purses.buffer_arg(),
                rows: buyers as u32,
                missed: missed.buffer.buffer_arg(),
            },
        );
        Unmet {
            units: missed.sums(device),
            sellers,
        }
    }

    pub fn strangers(
        &self,
        host: &EconomyHost<'_>,
        parameters: &EconomyParameters,
    ) -> Option<Introductions> {
        match self.side {
            Buyers::Shoppers => None,
            Buyers::Firms => self
                .postings()
                .and_then(|postings| Introductions::sought(host, parameters, &postings)),
        }
    }

    pub fn introduce(
        host: &EconomyHost<'_>,
        purses: &Purses,
        introduced: &[Introduced<'_>],
    ) -> Result<()> {
        let stands = introduced
            .iter()
            .filter_map(|introduced| {
                introduced
                    .assignment
                    .postings()
                    .map(|postings| IntroductionStand {
                        market: introduced.market,
                        purses,
                        parameters: introduced.parameters,
                        postings,
                        introductions: introduced.introductions,
                    })
            })
            .collect::<Vec<_>>();
        IntroductionStand::settle_together(host, &stands)
    }

    pub fn load(
        &self,
        host: &EconomyHost<'_>,
        market: &MarketWork,
        parameters: &EconomyParameters,
        book: &TradeBook,
        wave: usize,
    ) {
        host.dispatch::<_, WaveInput>(
            load_wave,
            Tiling::whole(ITEMS, self.jobs, host.device().workgroup()),
            |_| WaveInputLaunch {
                buyers: self.buyers.buffer_arg(),
                wants: self.wants.buffer_arg(),
                jobs: self.jobs as u32,
                wave: wave as u32,
                trades: book.trades.records().buffer_arg(),
                trade_count: book.trades.capacity as u32,
                stock_left: self.stock_left.buffer_arg(),
                first_seller: self.shelves.sellers.first as u32,
                requests: market.searches.requests.buffer_arg(),
                proposals: market.work.proposals.buffer_arg(),
                successes: market.searches.successes.buffer_arg(),
                parameters: parameters.launch(),
            },
        );
    }

    pub fn name_shortfalls(
        &self,
        host: &EconomyHost<'_>,
        market: &MarketWork,
        parameters: &EconomyParameters,
    ) -> Result<usize> {
        let device = host.device();
        let jobs = ControlWords::single(device, host.control(), flags::SEARCHES_WORD)? as usize;
        let displays = self.shelves.display(host, parameters);
        let browsing = Browsing::new(device, jobs, compared_shops(self.side, parameters.market));
        if jobs > 0 {
            host.dispatch::<_, ShortfallInput>(
                name_sellers,
                Tiling::whole(ITEMS, jobs * browsing.lanes(device), device.workgroup()),
                |_| ShortfallInputLaunch {
                    window: self
                        .shelves
                        .window(&displays, parameters, self.side, browsing),
                    jobs: jobs as u32,
                    requests: market.searches.requests.buffer_arg(),
                    proposals: market.work.proposals.buffer_arg(),
                    successes: market.searches.successes.buffer_arg(),
                },
            );
        }
        Ok(jobs)
    }
}

impl Shelves {
    fn new(host: &EconomyHost<'_>, listed: &StreamStore, sellers: SellerRows) -> Self {
        let device = host.device();
        let counts = Counts::new(device, 1);
        let rows = StreamStore::new::<Supply>(device, "dense shelves", listed.capacity, 0);
        compact::<Supply>(device, &counts, listed, &rows);
        Self {
            counts,
            rows,
            sellers,
        }
    }

    fn display(&self, host: &EconomyHost<'_>, parameters: &EconomyParameters) -> StreamStore {
        let device = host.device();
        let displays = StreamStore::new::<Display>(device, "displays", self.rows.capacity, 0);
        host.dispatch::<_, DisplayInput>(
            arrange_displays,
            Tiling::whole(ITEMS, self.rows.capacity, device.workgroup()),
            |_| DisplayInputLaunch {
                tables: host.config().commercial_tables(),
                first_seller: self.sellers.first as u32,
                shelves: self.rows.records().buffer_arg(),
                shelf_counts: self.counts.words.buffer_arg(),
                shelf_count: Counts::count_word(self.rows.slot) as u32,
                capacity: self.rows.capacity as u32,
                displays: displays.records().buffer_arg(),
                parameters: parameters.launch(),
            },
        );
        displays
    }

    fn window(
        &self,
        displays: &StreamStore,
        parameters: &EconomyParameters,
        side: Buyers,
        browsing: Browsing,
    ) -> ShelfWindowLaunch {
        ShelfWindowLaunch {
            side,
            browsing,
            first_seller: self.sellers.first as u32,
            displays: displays.records().buffer_arg(),
            shelves: self.rows.records().buffer_arg(),
            shelf_counts: self.counts.words.buffer_arg(),
            shelf_count: Counts::count_word(self.rows.slot) as u32,
            capacity: self.rows.capacity as u32,
            parameters: parameters.launch(),
        }
    }
}

#[cube]
fn whole(amount: Ticks) -> u32 {
    select(
        amount.extract(HIGH_WORD) > 0,
        u32::MAX,
        amount.extract(LOW_WORD),
    )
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

fn compared_shops(side: Buyers, market: MarketFlag) -> u32 {
    match (side, market) {
        (Buyers::Firms, _) | (_, MarketFlag::Household) => SHELF_WINDOW,
        _ => COMPARED_SHOPS,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Homes {
    Towns,
    Circles,
}

impl Homes {
    fn of(config: &Configuration, market: MarketFlag) -> Self {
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

#[derive(CubeType, CubeLaunch)]
struct BuyerInput {
    #[cube(comptime)]
    side: Buyers,
    towns: Words,
    grid: SpatialGrid,
    requests: Words,
    buyers: Words,
    wants: Words,
    flags: Words,
    records: Words,
    jobs: u32,
    capacity: u32,
    parameters: EconomyParameters,
    #[cube(comptime)]
    homes: Homes,
}

#[system(threads)]
#[access(reads(
    Actor::basic_labor_minutes,
    Actor::basic_output_ticks,
    Actor::bread_shop,
    Actor::enterprise_model,
    Actor::first_input,
    Actor::goods_transit,
    Actor::grain_quote,
    Actor::input_ticks,
    Actor::inventory,
    Actor::labor_minutes,
    Actor::output_ticks,
    Actor::price,
    Actor::wage,
    Firm::retail_quote
))]
fn list_buyers(
    mut books: Books,
    mut control: Control,
    mut input: Config<BuyerInput>,
    members: Members,
) {
    input.value.parameters.refresh(&mut books.config);
    let job = members.item;
    if job < input.value.capacity {
        let mut listed = false;
        if job < input.value.jobs {
            let actors = books.config.actors;
            let buyer = Columns::<SearchColumn>::new(&input.value.requests, actors)
                .get(SearchColumn::Jobs, job);
            let demand = BuyerDemand::load(&input.value.requests, actors, buyer);
            let x = books.actors.x(buyer);
            let y = books.actors.y(buyer);
            let home = match comptime!(input.value.homes) {
                Homes::Towns => input.value.towns.get(input.value.grid.cell_at(x, y)),
                Homes::Circles => {
                    let regular = EconomyView::of(&books)
                        .ledger
                        .number(Field::BreadShop, buyer);
                    circle(
                        select(regular > 0, regular - 1, buyer),
                        &input.value.parameters,
                    )
                }
            };
            let side = comptime!(input.value.side);
            listed = !equal(demand.wanted, zero())
                && !equal(demand.purchasing_power, zero())
                && serves(&books.actors, &input.value.parameters, buyer, side);
            let terms = BuyerTerms::new(
                &EconomyView::of(&books),
                &mut control.words,
                &input.value.parameters,
                buyer,
                side,
            );
            input.value.buyers.set(job, buyer);
            input
                .value
                .wants
                .set_amount(job * comptime!(TICK_WORDS as u32), demand.wanted);
            terms.store_want(
                &mut input.value.records,
                input.value.capacity,
                &Place { x, y, home },
                Claim {
                    row: job,
                    turn: place_in_line(buyer, &input.value.parameters),
                    wanted: demand.wanted,
                    budget: demand.purchasing_power,
                },
            );
        }
        input.value.flags.set(job, u32::cast_from(listed));
    }
}

#[derive(CubeType, CubeLaunch)]
struct JointInput {
    #[cube(comptime)]
    side: Buyers,
    first_buyer: u32,
    towns: Words,
    grid: SpatialGrid,
    alarm: Box<[u32]>,
    purse: Purse,
    estimates: Estimates,
    buyers: Words,
    wants: Words,
    flags: Words,
    records: Words,
    capacity: u32,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(reads(
    Actor::basic_labor_minutes,
    Actor::basic_output_ticks,
    Actor::enterprise_model,
    Actor::first_input,
    Actor::goods_transit,
    Actor::grain_quote,
    Actor::input_ticks,
    Actor::inventory,
    Actor::labor_minutes,
    Actor::output_ticks,
    Actor::price,
    Firm::retail_quote,
    Actor::wage
))]
fn list_joint_buyers(mut books: Books, mut input: Config<JointInput>, members: Members) {
    input.value.parameters.refresh(&mut books.config);
    let row = members.item;
    if row < input.value.capacity {
        let buyer = input.value.first_buyer + row;
        let wanted = input.value.estimates.wanted(row);
        let budget = input
            .value
            .purse
            .spendable(buyer, input.value.estimates.power(row));
        let listed = !equal(budget, zero());
        input.value.buyers.set(row, buyer);
        input.value.flags.set(row, u32::cast_from(listed));
        input
            .value
            .wants
            .set_amount(row * comptime!(TICK_WORDS as u32), wanted);
        if listed {
            let economy = EconomyView::of(&books);
            let terms = BuyerTerms::new(
                &economy,
                &mut input.value.alarm,
                &input.value.parameters,
                buyer,
                comptime!(input.value.side),
            );
            let x = books.actors.x(buyer);
            let y = books.actors.y(buyer);
            let home = input.value.towns.get(input.value.grid.cell_at(x, y));
            terms.store_want(
                &mut input.value.records,
                input.value.capacity,
                &Place { x, y, home },
                Claim {
                    row,
                    turn: place_in_line(buyer, &input.value.parameters),
                    wanted,
                    budget,
                },
            );
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct ShopInput {
    #[cube(comptime)]
    side: Buyers,
    towns: Words,
    grid: SpatialGrid,
    tables: MarketTables,
    first_seller: u32,
    stock_flags: Words,
    stock: Words,
    shelf_flags: Words,
    shelves: Words,
    capacity: u32,
    parameters: EconomyParameters,
    #[cube(comptime)]
    homes: Homes,
    #[cube(comptime)]
    handling: Handling,
    goods: u32,
    room: RoomView,
}

#[system(threads)]
#[access(reads(
    Actor::basic_output_ticks,
    Firm::brokerage,
    Actor::demand,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::farm_hectares,
    Actor::food_need,
    Actor::grain_quote,
    Actor::grain_reserve,
    Actor::inventory,
    Actor::labor_minutes,
    Actor::living_members,
    Actor::occupied_plots,
    Actor::output_ticks,
    Actor::pipeline,
    Actor::price,
    Actor::replacement_cost,
    Firm::retail_cost,
    Firm::retail_demand,
    Actor::retail_open,
    Firm::retail_quote,
    Actor::sales,
    Actor::stock_coverage,
    Actor::wage
))]
fn list_shops(mut books: Books, mut input: Config<ShopInput>, members: Members) {
    input.value.parameters.refresh(&mut books.config);
    let row = members.item;
    let seller = input.value.first_seller + row;
    if row < input.value.capacity {
        let mut shown = false;
        let mut stocked = false;
        let economy = EconomyView::of(&books);
        if discoverable(
            &input.value.tables,
            &economy,
            &input.value.parameters,
            seller,
        ) {
            let good = input.value.parameters.traded_good();
            let offer = Stock::new(&input.value.tables, &economy, seller, good);
            let x = books.actors.x(seller);
            let y = books.actors.y(seller);
            let home = match comptime!(input.value.homes) {
                Homes::Towns => input.value.towns.get(input.value.grid.cell_at(x, y)),
                Homes::Circles => circle(seller, &input.value.parameters),
            };
            let kind = seller_kind(&economy, seller);
            let listing = Supply {
                owner: row,
                kind,
                home,
                node: 0u32,
                rank: min(offer.quote, comptime!(HIGHEST_PRICE)) << comptime!(TURN_BITS)
                    | kind << comptime!(TURN_BITS - KIND_BITS)
                    | place_in_line(seller, &input.value.parameters) >> comptime!(KIND_BITS),
                price: offer.quote,
                x,
                y,
                amount: ticks(whole(offer.available), 0),
            };
            let listed = comptime!(listed_kinds(
                input.value.side,
                input.value.parameters.market,
                books.config.store_network,
                books.config.home_production,
            ));
            shown = offer.quote > 0 && (listed >> kind) & 1 == 1;
            let mut amount = offer.available;
            if comptime!(input.value.handling == Handling::Shared)
                && pricing::merchant(&economy.ledger, seller)
            {
                let handled = handling::handled(&economy, seller, good, input.value.goods);
                amount = minimum(amount, handled);
            }
            stocked = shown && offer.offered && !equal(amount, zero());
            if comptime!(input.value.handling == Handling::Shared) && stocked {
                input.value.room.open(
                    row,
                    handling::room(&economy, seller),
                    offer.available,
                    amount,
                );
            }
            let capacity = input.value.capacity;
            Supply::store(&mut input.value.shelves, capacity, row, listing);
            Supply::store(&mut input.value.stock, capacity, row, listing);
            input.value.stock.set_amount(
                comptime!(FieldSpan::of::<supply::amount>().start) * capacity
                    + row * comptime!(TICK_WORDS as u32),
                ticks(whole(amount), 0),
            );
        }
        input.value.shelf_flags.set(row, u32::cast_from(shown));
        input.value.stock_flags.set(row, u32::cast_from(stocked));
    }
}

#[derive(CubeType, CubeLaunch)]
struct CarriageInput {
    buyers: Words,
    first_seller: u32,
    trades: Words,
    trade_count: u32,
    flags: Words,
    parameters: EconomyParameters,
}

#[system(threads)]
fn flag_carriage(mut books: Books, mut input: Config<CarriageInput>, members: Members) {
    input.value.parameters.refresh(&mut books.config);
    let row = members.item;
    if row < input.value.trade_count {
        let trade = TradeRows::new(&input.value.trades, input.value.trade_count).trade(row);
        let buyer = input.value.buyers.get(trade.claim);
        let seller = input.value.first_seller + trade.offer;
        let delivery = routing::Delivery::new(buyer, seller, books.actors.distance(buyer, seller));
        let networked = routing::route(&books.config, &delivery).networked();
        input.value.flags.set(row, u32::cast_from(networked));
    }
}

#[derive(CubeType, CubeLaunch)]
struct WaveInput {
    buyers: Words,
    wants: Words,
    jobs: u32,
    wave: u32,
    trades: Words,
    trade_count: u32,
    stock_left: Words,
    first_seller: u32,
    requests: Words,
    proposals: Words,
    successes: Box<[u32]>,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(writes(Actor::bread_shop, Actor::food_access))]
fn load_wave(
    mut books: Books,
    mut control: Control,
    mut input: Config<WaveInput>,
    members: Members,
) {
    input.value.parameters.refresh(&mut books.config);
    let job = members.item;
    if job == 0 {
        control.words[flags::SEARCHES_WORD] = input.value.jobs;
    }
    if job < input.value.jobs {
        let actors = books.config.actors;
        let buyer = input.value.buyers.get(job);
        let trades = TradeRows::new(&input.value.trades, input.value.trade_count);
        let row = trades.first(job) + input.value.wave;
        let mut order = MarketProposal::none();
        if trades.holds(row, job) {
            let trade = trades.trade(row);
            let seller = input.value.first_seller + trade.offer;
            let sold_out = equal(
                input
                    .value
                    .stock_left
                    .amount(trade.offer * comptime!(TICK_WORDS as u32)),
                zero(),
            );
            let mut bought = zero();
            let first = row - input.value.wave;
            for earlier in first..row {
                bought = plus(bought, trades.trade(earlier).amount).value;
            }
            let demand = BuyerDemand::load(&input.value.requests, actors, buyer);
            let asked = select(
                sold_out,
                positive(
                    input.value.wants.amount(job * comptime!(TICK_WORDS as u32)),
                    bought,
                ),
                trade.amount,
            );
            BuyerDemand::new(asked, demand.purchasing_power).store(
                &mut input.value.requests,
                actors,
                buyer,
            );
            order.peer = select(seller == buyer, no_actor(), seller);
            order.quantity = trade.amount;
            order.trip = books.actors.distance(buyer, seller);
            if comptime!(input.value.parameters.market == MarketFlag::Household) {
                let demand = BuyerDemand::load(&input.value.requests, actors, buyer);
                let mut economy = EconomyView::of(&books);
                FoodSearchResult {
                    seller,
                    seen_supply: true,
                    used_fallback: false,
                }
                .record(
                    &mut economy.ledger,
                    buyer,
                    demand.wanted,
                    demand.purchasing_power,
                );
            }
        }
        ColumnsMut::<SearchColumn>::new(&input.value.requests, actors).set(
            SearchColumn::Jobs,
            job,
            buyer,
        );
        place_order(
            &mut input.value.proposals,
            &input.value.requests,
            &mut input.value.successes,
            &input.value.parameters,
            books.config.actors,
            buyer,
            &order,
        );
    }
}

#[cube]
fn place_order(
    proposals: &mut Words,
    requests: &Words,
    successes: &mut [u32],
    parameters: &EconomyParameters,
    actors: u32,
    buyer: u32,
    order: &MarketProposal,
) {
    order.store(proposals, buyer);
    mark_order(
        actors,
        requests,
        successes,
        parameters,
        buyer,
        u32::cast_from(order.peer != NO_ACTOR),
    );
}

const CROWD: usize = 1 << 14;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Browsing {
    Alone,
    Together(ScanMode),
}

impl Browsing {
    fn new(device: &Device, buyers: usize, compared: u32) -> Self {
        match (buyers, compared) {
            (..=CROWD, SHELF_WINDOW) => Self::Together(ScanMode::new(device)),
            _ => Self::Alone,
        }
    }

    fn lanes(self, device: &Device) -> usize {
        match self {
            Self::Alone => 1,
            Self::Together(_) => device.workgroup() as usize,
        }
    }
}

#[record]
pub struct Display {
    pub quote: u32,
    pub available: Ticks,
}

#[derive(CubeType, CubeLaunch)]
struct DisplayInput {
    tables: MarketTables,
    first_seller: u32,
    shelves: Words,
    shelf_counts: Words,
    shelf_count: u32,
    capacity: u32,
    displays: Words,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(reads(
    Actor::basic_output_ticks,
    Firm::brokerage,
    Actor::demand,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::farm_hectares,
    Actor::food_need,
    Actor::grain_quote,
    Actor::grain_reserve,
    Actor::inventory,
    Actor::labor_minutes,
    Actor::living_members,
    Actor::occupied_plots,
    Actor::output_ticks,
    Actor::pipeline,
    Actor::price,
    Actor::replacement_cost,
    Firm::retail_cost,
    Firm::retail_demand,
    Actor::retail_open,
    Firm::retail_quote,
    Actor::sales,
    Actor::stock_coverage,
    Actor::wage
))]
fn arrange_displays(mut books: Books, mut input: Config<DisplayInput>, members: Members) {
    input.value.parameters.refresh(&mut books.config);
    let shelf = members.item;
    if shelf < input.value.shelf_counts.get(input.value.shelf_count) {
        let listing = Supply::load(&input.value.shelves, input.value.capacity, shelf);
        let offer = Stock::new(
            &input.value.tables,
            &EconomyView::of(&books),
            input.value.first_seller + listing.owner,
            input.value.parameters.traded_good(),
        );
        Display::store(
            &mut input.value.displays,
            input.value.capacity,
            shelf,
            Display {
                quote: offer.quote,
                available: select(offer.offered, offer.available, zero()),
            },
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct ShelfWindow {
    #[cube(comptime)]
    side: Buyers,
    #[cube(comptime)]
    browsing: Browsing,
    first_seller: u32,
    displays: Words,
    shelves: Words,
    shelf_counts: Words,
    shelf_count: u32,
    capacity: u32,
    parameters: EconomyParameters,
}

#[derive(CubeType, CubeLaunch)]
struct ShortfallInput {
    window: ShelfWindow,
    jobs: u32,
    requests: Words,
    proposals: Words,
    successes: Box<[u32]>,
}

#[derive(CubeType, CubeLaunch)]
struct UnmetInput {
    window: ShelfWindow,
    alarm: Box<[u32]>,
    buyers: Words,
    wanted: Words,
    purses: Words,
    rows: u32,
    missed: Words,
}

#[derive(CubeType, CubeLaunch)]
struct PurseInput {
    budgets: Words,
    purses: Words,
    buyers: u32,
}

#[system(threads)]
fn gather_purses(mut input: Config<PurseInput>, members: Members) {
    if members.item < input.value.buyers {
        let at = members.item * comptime!(TICK_WORDS as u32);
        let gathered = plus(
            input.value.purses.amount(at),
            input.value.budgets.amount(at),
        )
        .value;
        input.value.purses.set_amount(at, gathered);
    }
}

pub struct Unmet {
    units: CubeTensor,
    sellers: SellerRows,
}

impl Unmet {
    pub fn report(&self, host: &EconomyHost<'_>, feedback: &CubeTensor) {
        host.dispatch::<_, ReportInput>(
            report_unmet,
            Tiling::whole(ITEMS, self.sellers.count, host.device().workgroup()),
            |_| ReportInputLaunch {
                units: self.units.buffer_arg(),
                first_seller: self.sellers.first as u32,
                sellers: self.sellers.count as u32,
                feedback: feedback.buffer_arg(),
            },
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct ReportInput {
    units: Words,
    first_seller: u32,
    sellers: u32,
    feedback: Words,
}

#[system(threads)]
fn report_unmet(mut input: Config<ReportInput>, members: Members) {
    let row = members.item;
    if row < input.value.sellers {
        let units = input.value.units.get(2 * row);
        if units > 0 {
            let at = unfilled_offset(input.value.first_seller + row);
            let reported = plus(input.value.feedback.amount(at), ticks(units, 0)).value;
            input.value.feedback.set_amount(at, reported);
        }
    }
}

#[derive(CubeType)]
struct NamedSeller {
    step: u32,
    seller: u32,
    shelf: u32,
    cost: u32,
    trip: u32,
    available: Ticks,
    compared: u32,
    seen_supply: bool,
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shelf {
    Stocked = 0,
    SoldOut = 1,
    Empty = 2,
    Unseen = 3,
}
}

#[cube]
impl NamedSeller {
    fn unseen() -> NamedSeller {
        NamedSeller {
            step: max_word(),
            seller: no_actor(),
            shelf: Code::<Shelf>::of(Shelf::Unseen).bits(),
            cost: max_word(),
            trip: 0u32,
            available: zero(),
            compared: 0u32,
            seen_supply: false,
        }
    }

    fn agree(&mut self, members: &Members, #[comptime] mode: ScanMode) {
        let shelf = scan_minimum(self.shelf, mode, members);
        let cost = scan_minimum(
            select(self.shelf == shelf, self.cost, max_word()),
            mode,
            members,
        );
        let leads = self.shelf == shelf && self.cost == cost;
        self.step = scan_minimum(select(leads, self.step, max_word()), mode, members);
        self.seen_supply = scan_minimum(u32::cast_from(!self.seen_supply), mode, members) == 0;
    }

    fn compare(
        &mut self,
        step: u32,
        seller: u32,
        trip: u32,
        shelf: Code<Shelf>,
        cost: u32,
        available: Ticks,
    ) {
        if shelf.bits() < self.shelf || (shelf.bits() == self.shelf && cost < self.cost) {
            self.step = step;
            self.seller = seller;
            self.shelf = shelf.bits();
            self.cost = cost;
            self.trip = trip;
            self.available = available;
        }
    }
}

#[cube]
impl ShelfWindow {
    fn look(
        &self,
        economy: &EconomyView<'_>,
        terms: &BuyerTerms,
        buyer: u32,
        power: Ticks,
        step: u32,
        named: &mut NamedSeller,
    ) {
        let length = self.shelf_counts.get(self.shelf_count);
        let start = mix(buyer ^ mix(self.parameters.settlement_rotation)) % max(length, 1);
        let listing = Supply::load(
            &self.shelves,
            self.capacity,
            (start + step) % max(length, 1),
        );
        let seller = self.first_seller + listing.owner;
        let offer = Display::load(
            &self.displays,
            self.capacity,
            (start + step) % max(length, 1),
        );
        let offered = !equal(offer.available, zero());
        let trip = economy.actors.distance(buyer, seller);
        if seller != buyer && trip <= economy.ledger.config.search_radius {
            named.seen_supply = named.seen_supply || offered;
            let cost =
                offer.quote + ceildiv(trip, economy.ledger.config.shipment_speed) * terms.rate;
            if offer.quote > 0
                && (terms.access >> listing.kind) & 1 == 1
                && cost <= terms.limit
                && !lt(power, ticks(cost, 0))
            {
                let opened = !equal(listing.amount, zero());
                let sold_out = Code::select(
                    opened,
                    Code::<Shelf>::of(Shelf::SoldOut),
                    Code::<Shelf>::of(Shelf::Empty),
                );
                let shelf = Code::select(offered, Code::<Shelf>::of(Shelf::Stocked), sold_out);
                named.compared += u32::cast_from(opened);
                named.compare(step, seller, trip, shelf, cost, offer.available);
            }
        }
    }

    fn consider(
        &self,
        economy: &EconomyView<'_>,
        terms: &BuyerTerms,
        buyer: u32,
        power: Ticks,
        members: &Members,
    ) -> NamedSeller {
        let mut named = NamedSeller::unseen();
        let window = min(
            self.shelf_counts.get(self.shelf_count),
            comptime!(SHELF_WINDOW),
        );
        match comptime!(self.browsing) {
            Browsing::Alone => {
                let compared = comptime!(compared_shops(self.side, self.parameters.market));
                let mut step = 0u32;
                while step < window && named.compared < compared {
                    self.look(economy, terms, buyer, power, step, &mut named);
                    step += 1;
                }
                named
            }
            Browsing::Together(mode) => {
                let chunk = Chunk::of(window, members);
                for step in chunk.start..chunk.end {
                    self.look(economy, terms, buyer, power, step, &mut named);
                }
                named.agree(members, mode);
                let mut chosen = NamedSeller::unseen();
                if named.step != max_word() {
                    self.look(economy, terms, buyer, power, named.step, &mut chosen);
                }
                chosen.seen_supply = named.seen_supply;
                chosen
            }
        }
    }
}

#[system(threads)]
#[access(
    reads(
        Actor::basic_labor_minutes,
        Actor::basic_output_ticks,
        Firm::brokerage,
        Actor::enterprise_model,
        Actor::enterprise_status,
        Actor::first_input,
        Actor::food_need,
        Actor::goods_transit,
        Actor::grain_quote,
        Actor::grain_reserve,
        Actor::input_ticks,
        Actor::inventory,
        Actor::labor_minutes,
        Actor::living_members,
        Actor::output_ticks,
        Actor::pipeline,
        Actor::price,
        Actor::replacement_cost,
        Firm::retail_cost,
        Firm::retail_demand,
        Actor::retail_open,
        Firm::retail_quote,
        Actor::sales,
        Actor::stock_coverage,
        Actor::wage
    ),
    writes(Actor::bread_shop, Actor::food_access)
)]
fn name_sellers(
    mut books: Books,
    mut control: Control,
    mut input: Config<ShortfallInput>,
    members: Members,
) {
    input.value.window.parameters.refresh(&mut books.config);
    let job = match comptime!(input.value.window.browsing) {
        Browsing::Alone => members.item,
        Browsing::Together(_) => members.group,
    };
    let side = comptime!(input.value.window.side);
    let mut buyer = no_actor();
    if job < input.value.jobs {
        buyer = Columns::<SearchColumn>::new(&input.value.requests, books.config.actors)
            .get(SearchColumn::Jobs, job);
    }
    if buyer < books.config.actors
        && serves(
            &books.actors,
            &input.value.window.parameters,
            min(buyer, books.config.actors - 1),
            side,
        )
    {
        let actors = books.config.actors;
        let demand = BuyerDemand::load(&input.value.requests, actors, buyer);
        let mut economy = EconomyView::of(&books);
        let terms = BuyerTerms::new(
            &economy,
            &mut control.words,
            &input.value.window.parameters,
            buyer,
            side,
        );
        let named =
            input
                .value
                .window
                .consider(&economy, &terms, buyer, demand.purchasing_power, &members);
        let stocked = Code::<Shelf>::load(named.shelf).is(Shelf::Stocked);
        let mut order = MarketProposal::none();
        if named.seller != NO_ACTOR {
            let affordable = minimum(
                demand.wanted,
                divide(demand.purchasing_power, max(named.cost, 1)),
            );
            order.peer = named.seller;
            order.trip = named.trip;
            order.quantity = select(stocked, minimum(affordable, named.available), affordable);
        }
        let speaks = match comptime!(input.value.window.browsing) {
            Browsing::Alone => true,
            Browsing::Together(_) => members.unit == 0,
        };
        if speaks {
            if comptime!(input.value.window.parameters.market == MarketFlag::Household) {
                FoodSearchResult {
                    seller: named.seller,
                    seen_supply: named.seen_supply,
                    used_fallback: named.seller != NO_ACTOR && !stocked,
                }
                .record(
                    &mut economy.ledger,
                    buyer,
                    demand.wanted,
                    demand.purchasing_power,
                );
            }
            place_order(
                &mut input.value.proposals,
                &input.value.requests,
                &mut input.value.successes,
                &input.value.window.parameters,
                books.config.actors,
                buyer,
                &order,
            );
        }
    }
}

#[system(threads)]
#[access(reads(
    Actor::basic_labor_minutes,
    Actor::basic_output_ticks,
    Firm::brokerage,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::first_input,
    Actor::food_need,
    Actor::goods_transit,
    Actor::grain_quote,
    Actor::grain_reserve,
    Actor::input_ticks,
    Actor::inventory,
    Actor::labor_minutes,
    Actor::living_members,
    Actor::output_ticks,
    Actor::pipeline,
    Actor::price,
    Actor::replacement_cost,
    Firm::retail_cost,
    Firm::retail_demand,
    Actor::retail_open,
    Firm::retail_quote,
    Actor::sales,
    Actor::stock_coverage,
    Actor::wage
))]
fn name_unmet(mut books: Books, mut input: Config<UnmetInput>, members: Members) {
    input.value.window.parameters.refresh(&mut books.config);
    let row = members.item;
    if row < input.value.rows {
        let at = row * comptime!(TICK_WORDS as u32);
        let wanted = input.value.wanted.amount(at);
        let purse = input.value.purses.amount(at);
        let slots = ScatterSlots::new(input.value.rows);
        slots.clear(&mut input.value.missed, row);
        if !equal(wanted, zero()) && !equal(purse, zero()) {
            let buyer = input.value.buyers.get(row);
            let economy = EconomyView::of(&books);
            let terms = BuyerTerms::new(
                &economy,
                &mut input.value.alarm,
                &input.value.window.parameters,
                buyer,
                comptime!(input.value.window.side),
            );
            let named = input
                .value
                .window
                .consider(&economy, &terms, buyer, purse, &members);
            let affordable = minimum(wanted, divide(purse, max(named.cost, 1)));
            if named.seller != NO_ACTOR && !equal(affordable, zero()) {
                slots.store(
                    &mut input.value.missed,
                    row,
                    named.seller - input.value.window.first_seller,
                    whole(affordable),
                    1u32,
                );
            }
        }
    }
}
