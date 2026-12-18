use super::{
    alarms::Alarms,
    eligibility::{Stock, discoverable},
    exchange::brokerage::{IntroductionStand, Introductions},
    feedback::{StapleRequests, unfilled_offset},
    handling::{self, Counter, Start},
    manifest::Carried,
    posting::{Postings, SupplierMemory},
    purses::{BuyerRows, Estimates, Purse, Purses},
};
use crate::{configuration::Configuration, *};
use anyhow::Result;
use bad_econ_compute::{
    gpu::random::mix,
    parallel::scatter::{ScatterGroups, ScatterSlots},
    system::Tiling,
};
use bad_econ_core::{
    operator::{
        Bazaar, Cleared, Fare, LOT_BITS, Ladder, Level, Places, PriceOrder, Room, RoomView,
        Sharing, Stand, Supply, TradeBook, TradeRows, Want, Welcome, compact, supply,
    },
    stream::{Counts, FieldSpan, RecordLoad, StreamStore},
};
use bad_econ_core::{record, system, system::Config};
use bad_econ_domain::{
    Economy, Market,
    codes::word_codes,
    enterprise::{EnterpriseModel, FoodAccess},
};
use bad_econ_world::{
    host::{Books, EconomyHost},
    tables::{actor, firm},
};
use burn_wgpu::CubeTensor;

const LIMITLESS: u32 = u32::MAX / 2;
const PRICE_BITS: u32 = 24;
const HIGHEST_PRICE: u32 = (1 << PRICE_BITS) - 1;
const _: () = assert!(PRICE_LIMIT <= HIGHEST_PRICE);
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

#[derive(Clone, Copy)]
struct Stalls<'a> {
    side: Buyers,
    homes: Homes,
    goods: u32,
    start: Start,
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
                goods: stalls.goods,
                counter: stalls.side.counter(),
                start: stalls.start,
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
    wants: StreamStore,
    shops: Shops,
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

impl Listing {
    fn joint(host: &EconomyHost<'_>, joint: &JointMarkets<'_>, index: usize) -> Self {
        let device = host.device();
        let config = host.config();
        let parameters = &joint.markets[index];
        let rows = joint.buyers.count;
        let tiers = joint.purses.tiers();
        let tier = tiers[index];
        let start = match tier {
            0 => Start::Now,
            _ => Start::Later,
        };
        let homes = Homes::of(config, parameters.market);
        let buyers = device.empty(rows);
        let wants = StreamStore::new::<Want>(device, "wants", rows, 0);
        host.dispatch::<_, JointInput>(
            list_joint_buyers,
            Tiling::whole(ITEMS, rows, device.workgroup()),
            |_| JointInputLaunch {
                side: joint.side,
                homes,
                first_buyer: joint.buyers.first as u32,
                towns: config.towns.towns.buffer_arg(),
                grid: config.towns.grid().launch(),
                alarm: joint.alarms.of(index).buffer_arg(),
                purse: joint.purses.purse(index),
                estimates: joint.purses.estimates(index),
                buyers: buyers.buffer_arg(),
                flags: wants.flags().buffer_arg(),
                records: wants.records().buffer_arg(),
                capacity: rows as u32,
                parameters: parameters.launch(),
            },
        );
        let stalls = Stalls {
            side: joint.side,
            homes,
            goods: joint
                .markets
                .iter()
                .zip(tiers)
                .filter(|&(_, &other)| other == tier)
                .fold(0, |goods, (market, _)| goods | 1 << market.good),
            start,
            room: joint.room,
            stand: index,
        };
        Self {
            buyers,
            wants,
            shops: Shops::list(host, parameters, joint.sellers[index], stalls),
        }
    }

    fn stand(&self) -> Stand<'_> {
        Stand {
            wants: &self.wants,
            supplies: vec![&self.shops.stock],
        }
    }

    fn assign(self, host: &EconomyHost<'_>, side: Buyers, cleared: Cleared) -> Assignment {
        let jobs = self.wants.capacity;
        Assignment {
            book: cleared.by_claim(host.device(), jobs),
            wants: self.wants,
            cleared,
            shelves: Shelves::new(host, &self.shops.shelves, self.shops.sellers),
            buyers: self.buyers,
            jobs,
            side,
        }
    }
}

impl JointMarkets<'_> {
    fn homes(&self, config: &Configuration) -> Homes {
        self.markets.first().map_or(Homes::Towns, |parameters| {
            Homes::of(config, parameters.market)
        })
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
    wants: StreamStore,
    jobs: usize,
    book: Option<TradeBook>,
    cleared: Cleared,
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
    pub fn side_by_side(
        host: &EconomyHost<'_>,
        joints: &[JointMarkets<'_>],
    ) -> Result<Vec<Vec<Self>>> {
        let config = host.config();
        let listings = joints
            .iter()
            .map(|joint| {
                (0..joint.markets.len())
                    .map(|index| Listing::joint(host, joint, index))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let rules = joints
            .iter()
            .map(|joint| Rules::of(config, joint.side, joint.homes(config)))
            .collect::<Vec<_>>();
        let ladders = rules
            .iter()
            .map(|rules| rules.ladder(config))
            .collect::<Vec<_>>();
        let stands = listings
            .iter()
            .map(|listings| listings.iter().map(Listing::stand).collect::<Vec<_>>())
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
        let cleared = Bazaar::clear_all(host.device(), &bazaars)?;
        Ok(listings
            .into_iter()
            .zip(cleared)
            .zip(joints)
            .map(|((listings, cleared), joint)| {
                listings
                    .into_iter()
                    .zip(cleared)
                    .map(|(listing, cleared)| listing.assign(host, joint.side, cleared))
                    .collect()
            })
            .collect())
    }

    pub fn book(&self) -> Option<&TradeBook> {
        self.book.as_ref()
    }

    fn shipped(&self, parameters: &EconomyParameters) -> Option<&TradeBook> {
        match parameters.market {
            MarketFlag::Input(InputMarket::Construction) => None,
            _ => self.book(),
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
                assignment
                    .shipped(parameters)
                    .map(|book| (assignment, parameters, book))
            })
            .for_each(|(assignment, parameters, book)| {
                Carriage {
                    buyers: &assignment.buyers,
                    first_seller: assignment.shelves.sellers.first,
                    book,
                    parameters,
                }
                .flag(host)
            });
        let books = assigned
            .iter()
            .filter_map(|(assignment, parameters)| assignment.shipped(parameters));
        let mut flagged = TradeBook::flagged(device, &books.collect::<Vec<_>>())?.into_iter();
        Ok(assigned
            .iter()
            .map(|(assignment, parameters)| {
                assignment
                    .shipped(parameters)
                    .and_then(|_| flagged.next())
                    .flatten()
            })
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
        match (self.side, parameters.market) {
            (Buyers::Shoppers, _) | (_, MarketFlag::Input(InputMarket::Construction)) => {
                postings.post_purchases(host, parameters)
            }
            (Buyers::Firms, _) => postings.post(host, parameters),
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
        let staples = match self.side {
            Buyers::Shoppers => StapleRequests::of(host.config().store_network, parameters.market),
            Buyers::Firms => StapleRequests::Unobserved,
        };
        let missed = ScatterGroups::new(device, buyers, sellers.count);
        let wanted = self.cleared.wants_left(device);
        let displays = self.shelves.display(host, parameters);
        let access = device.empty(buyers);
        let (trades, trade_count) = self.book.as_ref().map_or_else(
            || (device.empty(1), 0),
            |book| (book.trades.records(), book.trades.capacity),
        );
        host.dispatch::<_, UnmetInput>(
            name_unmet,
            Tiling::whole(ITEMS, buyers, device.workgroup()),
            |_| UnmetInputLaunch {
                window: self.shelves.window(&displays, parameters, self.side),
                alarm: alarm.buffer_arg(),
                buyers: self.buyers.buffer_arg(),
                wanted: wanted.buffer_arg(),
                purses: purses.buffer_arg(),
                rows: buyers as u32,
                missed: missed.buffer.buffer_arg(),
                access: access.buffer_arg(),
                trades: trades.buffer_arg(),
                trade_count: trade_count as u32,
                staples,
            },
        );
        Unmet {
            units: missed.sums(device),
            turned_away: match staples {
                StapleRequests::Observed => self.turned_away(host, parameters),
                StapleRequests::Unobserved => None,
            },
            sellers,
            access,
        }
    }

    fn turned_away(
        &self,
        host: &EconomyHost<'_>,
        parameters: &EconomyParameters,
    ) -> Option<CubeTensor> {
        let device = host.device();
        let sellers = self.shelves.sellers;
        self.book.as_ref().map(|book| {
            let trades = book.trades.capacity;
            let missed = ScatterGroups::new(device, trades, sellers.count);
            host.dispatch::<_, TurnedAwayInput>(
                count_turned_away,
                Tiling::whole(ITEMS, trades, device.workgroup()),
                |_| TurnedAwayInputLaunch {
                    wants: self.wants.records().buffer_arg(),
                    claims: self.jobs as u32,
                    trades: book.trades.records().buffer_arg(),
                    trade_count: trades as u32,
                    tables: host.config().commercial_tables(),
                    first_seller: sellers.first as u32,
                    missed: missed.buffer.buffer_arg(),
                    parameters: parameters.launch(),
                },
            );
            missed.sums(device)
        })
    }

    pub fn note_food_access(&self, host: &EconomyHost<'_>, unmet: &Unmet) {
        host.dispatch::<_, AccessInput>(
            note_food_access,
            Tiling::whole(ITEMS, self.jobs, host.device().workgroup()),
            |_| AccessInputLaunch {
                buyers: self.buyers.buffer_arg(),
                access: unmet.access.buffer_arg(),
                rows: self.jobs as u32,
            },
        );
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
    ) -> ShelfWindowLaunch {
        ShelfWindowLaunch {
            side,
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

#[derive(CubeType, CubeLaunch)]
struct JointInput {
    #[cube(comptime)]
    side: Buyers,
    #[cube(comptime)]
    homes: Homes,
    first_buyer: u32,
    towns: Words,
    grid: SpatialGrid,
    alarm: Box<[u32]>,
    purse: Purse,
    estimates: Estimates,
    buyers: Words,
    flags: Words,
    records: Words,
    capacity: u32,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(reads(
    Actor::batch_crew,
    Actor::basic_labor_minutes,
    Actor::basic_output_ticks,
    Actor::bread_shop,
    Actor::enterprise_model,
    Actor::first_input,
    Actor::goods_transit,
    Actor::grain_quote,
    Actor::first_input_ticks,
    Actor::second_input_ticks,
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
        let power = input.value.estimates.power(row);
        let budget = input.value.purse.opening(buyer, power);
        let listed = !equal(power, zero());
        input.value.buyers.set(row, buyer);
        input.value.flags.set(row, u32::cast_from(listed));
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
            let home = match comptime!(input.value.homes) {
                Homes::Towns => input.value.towns.get(input.value.grid.cell_at(x, y)),
                Homes::Circles => {
                    let regular = economy.ledger.number(Field::BreadShop, buyer);
                    circle(
                        select(regular > 0, regular - 1, buyer),
                        &input.value.parameters,
                    )
                }
            };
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
    counter: Counter,
    #[cube(comptime)]
    start: Start,
    goods: u32,
    room: RoomView,
}

#[system(threads)]
#[access(reads(
    Actor::batch_crew,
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
            let opening = handling::opening(
                &economy,
                seller,
                good,
                input.value.goods,
                offer.available,
                comptime!(input.value.counter),
                comptime!(input.value.start),
            );
            let amount = opening.offered;
            stocked =
                shown && offer.offered && !equal(minimum(opening.stock, opening.capacity), zero());
            if stocked {
                input.value.room.open(row, &opening);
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

pub struct Carriage<'a> {
    pub buyers: &'a CubeTensor,
    pub first_seller: usize,
    pub book: &'a TradeBook,
    pub parameters: &'a EconomyParameters,
}

impl Carriage<'_> {
    pub fn flag(&self, host: &EconomyHost<'_>) {
        host.dispatch::<_, CarriageInput>(
            flag_carriage,
            Tiling::whole(ITEMS, self.book.trades.capacity, host.device().workgroup()),
            |_| CarriageInputLaunch {
                buyers: self.buyers.buffer_arg(),
                first_seller: self.first_seller as u32,
                trades: self.book.trades.records().buffer_arg(),
                trade_count: self.book.trades.capacity as u32,
                flags: self.book.trades.flags().buffer_arg(),
                parameters: self.parameters.launch(),
            },
        );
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
        let delivery = routing::Delivery::new(
            buyer,
            seller,
            books.actors.distance(buyer, seller),
            input.value.parameters.traded_good(),
        );
        let networked = routing::route(&books.config, &delivery).networked();
        input.value.flags.set(row, u32::cast_from(networked));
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
    Actor::batch_crew,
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
    first_seller: u32,
    displays: Words,
    shelves: Words,
    shelf_counts: Words,
    shelf_count: u32,
    capacity: u32,
    parameters: EconomyParameters,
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
    access: Words,
    trades: Words,
    trade_count: u32,
    #[cube(comptime)]
    staples: StapleRequests,
}

#[cube]
impl UnmetInput {
    fn visited(&self, row: u32, seller: u32) -> bool {
        let trades = TradeRows::new(&self.trades, self.trade_count);
        let mut visited = false;
        let mut at = trades.first(row);
        while trades.holds(at, row) {
            visited = visited || self.window.first_seller + trades.trade(at).offer == seller;
            at += 1;
        }
        visited
    }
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

#[derive(CubeType, CubeLaunch)]
struct AccessInput {
    buyers: Words,
    access: Words,
    rows: u32,
}

#[system(threads)]
#[access(writes(Actor::food_access))]
fn note_food_access(books: Books, input: Config<AccessInput>, members: Members) {
    let row = members.item;
    if row < input.value.rows && input.value.access.get(row) > 0 {
        EconomyView::of(&books).ledger.set_number(
            Field::FoodAccess,
            input.value.buyers.get(row),
            input.value.access.get(row) - 1,
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct TurnedAwayInput {
    wants: Words,
    claims: u32,
    trades: Words,
    trade_count: u32,
    tables: MarketTables,
    first_seller: u32,
    missed: Words,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(reads(
    Actor::batch_crew,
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
fn count_turned_away(mut books: Books, mut input: Config<TurnedAwayInput>, members: Members) {
    input.value.parameters.refresh(&mut books.config);
    let row = members.item;
    if row < input.value.trade_count {
        let slots = ScatterSlots::new(input.value.trade_count);
        let trades = TradeRows::new(&input.value.trades, input.value.trade_count);
        let trade = trades.trade(row);
        let economy = EconomyView::of(&books);
        let seller = input.value.first_seller + trade.offer;
        let good = input.value.parameters.traded_good();
        let shelf = Stock::new(&input.value.tables, &economy, seller, good);
        slots.clear(&mut input.value.missed, row);
        if !shelf.offered {
            let mut bought = trade.amount;
            for earlier in trades.first(trade.claim)..row {
                bought = plus(bought, trades.trade(earlier).amount).value;
            }
            let want = Want::load(&input.value.wants, input.value.claims, trade.claim);
            let funded = minimum(want.amount, divide(want.budget, max(shelf.quote, 1)));
            let missed = positive(funded, bought);
            if !equal(missed, zero()) {
                slots.store(
                    &mut input.value.missed,
                    row,
                    trade.offer,
                    whole(missed),
                    1u32,
                );
            }
        }
    }
}

pub struct Unmet {
    units: CubeTensor,
    turned_away: Option<CubeTensor>,
    sellers: SellerRows,
    access: CubeTensor,
}

impl Unmet {
    pub fn report(&self, host: &EconomyHost<'_>, feedback: &CubeTensor) {
        std::iter::once(&self.units)
            .chain(&self.turned_away)
            .for_each(|units| {
                host.dispatch::<_, ReportInput>(
                    report_unmet,
                    Tiling::whole(ITEMS, self.sellers.count, host.device().workgroup()),
                    |_| ReportInputLaunch {
                        units: units.buffer_arg(),
                        first_seller: self.sellers.first as u32,
                        sellers: self.sellers.count as u32,
                        feedback: feedback.buffer_arg(),
                    },
                );
            });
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
    seller: u32,
    shelf: u32,
    cost: u32,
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
            seller: no_actor(),
            shelf: Code::<Shelf>::of(Shelf::Unseen).bits(),
            cost: max_word(),
            compared: 0u32,
            seen_supply: false,
        }
    }

    fn compare(&mut self, seller: u32, shelf: Code<Shelf>, cost: u32) {
        if shelf.bits() < self.shelf || (shelf.bits() == self.shelf && cost < self.cost) {
            self.seller = seller;
            self.shelf = shelf.bits();
            self.cost = cost;
        }
    }

    fn access(&self) -> Code<FoodAccess> {
        let stocked = Code::<Shelf>::load(self.shelf).is(Shelf::Stocked);
        let named = Code::select(
            stocked,
            Code::<FoodAccess>::of(FoodAccess::MatchingFailure),
            Code::<FoodAccess>::of(FoodAccess::MissingSupply),
        );
        let unnamed = Code::select(
            self.seen_supply,
            Code::<FoodAccess>::of(FoodAccess::Unaffordable),
            Code::<FoodAccess>::of(FoodAccess::MissingSupply),
        );
        Code::select(self.seller != NO_ACTOR, named, unnamed)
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
                named.compare(seller, shelf, cost);
            }
        }
    }

    fn consider(
        &self,
        economy: &EconomyView<'_>,
        terms: &BuyerTerms,
        buyer: u32,
        power: Ticks,
    ) -> NamedSeller {
        let mut named = NamedSeller::unseen();
        let window = min(
            self.shelf_counts.get(self.shelf_count),
            comptime!(SHELF_WINDOW),
        );
        let compared = comptime!(compared_shops(self.side, self.parameters.market));
        let mut step = 0u32;
        while step < window && named.compared < compared {
            self.look(economy, terms, buyer, power, step, &mut named);
            step += 1;
        }
        named
    }
}

#[system(threads)]
#[access(reads(
    Actor::batch_crew,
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
    Actor::first_input_ticks,
    Actor::second_input_ticks,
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
        input.value.access.set(row, 0u32);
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
            let named = input.value.window.consider(&economy, &terms, buyer, purse);
            input.value.access.set(row, named.access().bits() + 1);
            let affordable = minimum(wanted, divide(purse, max(named.cost, 1)));
            let mut counted = false;
            if comptime!(input.value.staples == StapleRequests::Observed) {
                counted = input.value.visited(row, named.seller);
            }
            if named.seller != NO_ACTOR && !equal(affordable, zero()) && !counted {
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
