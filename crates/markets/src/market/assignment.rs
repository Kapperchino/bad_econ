use super::{
    demand::FoodSearchResult,
    indexing,
    posting::Postings,
    proposals::MarketProposal,
    search::exchange::brokerage::Introductions,
    search::{BuyerDemand, SearchColumn, index::Supply as Stock, mark_order},
    work::MarketWork,
};
use crate::{configuration::Configuration, *};
use anyhow::Result;
use bad_econ_compute::{
    gpu::{control::ControlWords, random::mix},
    storage::rows::{Columns, ColumnsMut},
    system::Tiling,
};
use bad_econ_core::{
    operator::{
        Fare, LOT_BITS, Ladder, Level, Places, PriceOrder, Sharing, Supply, TradeBook, TradeRows,
        Want, Welcome, compact,
    },
    stream::{Counts, RecordLoad, StreamStore},
};
use bad_econ_core::{system, system::Config};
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
}

#[cube]
impl BuyerTerms {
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
    pub waved: Option<TradeBook>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Carriage {
    Road,
    Network,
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

pub struct Assignment {
    buyers: CubeTensor,
    wants: CubeTensor,
    jobs: usize,
    book: Option<TradeBook>,
    stock_left: CubeTensor,
    shelves: Shelves,
    side: Buyers,
}

impl Assignment {
    pub fn new(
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
        let [stock, shelves] = ["stock", "shelves"]
            .map(|label| StreamStore::new::<Supply>(device, label, sellers.count, 0));
        host.dispatch::<_, ShopInput>(
            list_shops,
            Tiling::whole(ITEMS, sellers.count, device.workgroup()),
            |_| ShopInputLaunch {
                side,
                towns: config.towns.towns.buffer_arg(),
                grid: config.towns.grid().launch(),
                homes,
                tables: config.commercial_tables(),
                first_seller: sellers.first as u32,
                stock_flags: stock.flags().buffer_arg(),
                stock: stock.records().buffer_arg(),
                shelf_flags: shelves.flags().buffer_arg(),
                shelves: shelves.records().buffer_arg(),
                capacity: sellers.count as u32,
                parameters: parameters.launch(),
            },
        );
        let cleared = Ladder {
            levels: &side.levels(config, homes),
            want_bits: PRICE_BITS + TURN_BITS,
            supply_bits: PRICE_BITS + TURN_BITS,
            wants: Sharing::ProRata,
            supplies: Sharing::CheapestFirst,
            prices: PriceOrder::CheapestFirst,
            fare: Fare {
                speed: config.shipment_speed,
                reach: config.search_radius,
            },
        }
        .run(device, &wants, &[&stock])?;
        Ok(Self {
            buyers,
            wants: wanted,
            jobs,
            book: cleared.by_claim(device, rows),
            stock_left: cleared.supplies_left[0].clone(),
            shelves: Shelves::new(host, &shelves, sellers),
            side,
        })
    }

    pub fn settlement(
        &self,
        host: &EconomyHost<'_>,
        parameters: &EconomyParameters,
        market: Market,
        activity: NetworkActivity,
    ) -> Result<Settlement> {
        match (&self.book, self.side, market, activity) {
            (None, ..) => Ok(Settlement::default()),
            (Some(book), Buyers::Firms, Market::Input(good), NetworkActivity::Dormant)
                if good != Good::Construction =>
            {
                Ok(Settlement {
                    posted: Some(book.clone()),
                    ..Settlement::default()
                })
            }
            (Some(book), Buyers::Firms, Market::Input(good), NetworkActivity::Active)
                if good != Good::Construction =>
            {
                Ok(Settlement {
                    posted: self.carried(host, parameters, book, Carriage::Road)?,
                    waved: self.carried(host, parameters, book, Carriage::Network)?,
                })
            }
            (Some(book), ..) => Ok(Settlement {
                waved: Some(book.clone()),
                ..Settlement::default()
            }),
        }
    }

    fn carried(
        &self,
        host: &EconomyHost<'_>,
        parameters: &EconomyParameters,
        book: &TradeBook,
        carriage: Carriage,
    ) -> Result<Option<TradeBook>> {
        let device = host.device();
        host.dispatch::<_, CarriageInput>(
            flag_carriage,
            Tiling::whole(ITEMS, book.trades.capacity, device.workgroup()),
            |_| CarriageInputLaunch {
                buyers: self.buyers.buffer_arg(),
                first_seller: self.shelves.sellers.first as u32,
                trades: book.trades.records().buffer_arg(),
                trade_count: book.trades.capacity as u32,
                flags: book.trades.flags().buffer_arg(),
                parameters: parameters.launch(),
                carriage,
            },
        );
        book.flagged(device)
    }

    fn postings(&self) -> Option<Postings<'_>> {
        self.book.as_ref().map(|book| Postings {
            buyers: &self.buyers,
            claims: self.jobs,
            sellers: self.shelves.sellers,
            book,
        })
    }

    pub fn post(&self, host: &EconomyHost<'_>, parameters: &EconomyParameters, book: &TradeBook) {
        Postings {
            buyers: &self.buyers,
            claims: self.jobs,
            sellers: self.shelves.sellers,
            book,
        }
        .post(host, parameters);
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
        &self,
        host: &EconomyHost<'_>,
        parameters: &EconomyParameters,
        introductions: &Introductions,
    ) -> Result<()> {
        self.postings().map_or(Ok(()), |postings| {
            introductions.settle(host, parameters, &postings)
        })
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
    ) -> Result<()> {
        let device = host.device();
        let config = host.config();
        let jobs = ControlWords::single(device, host.control(), flags::SEARCHES_WORD)? as usize;
        (jobs > 0)
            .then(|| {
                host.dispatch::<_, ShortfallInput>(
                    name_sellers,
                    Tiling::whole(ITEMS, jobs, device.workgroup()),
                    |_| ShortfallInputLaunch {
                        side: self.side,
                        tables: config.commercial_tables(),
                        jobs: jobs as u32,
                        first_seller: self.shelves.sellers.first as u32,
                        shelves: self.shelves.rows.records().buffer_arg(),
                        shelf_counts: self.shelves.counts.words.buffer_arg(),
                        shelf_count: Counts::count_word(self.shelves.rows.slot) as u32,
                        capacity: self.shelves.rows.capacity as u32,
                        requests: market.searches.requests.buffer_arg(),
                        proposals: market.work.proposals.buffer_arg(),
                        successes: market.searches.successes.buffer_arg(),
                        parameters: parameters.launch(),
                    },
                )
            })
            .map_or(Ok(()), Ok)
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
            Want::store(
                &mut input.value.records,
                input.value.capacity,
                job,
                Want {
                    owner: job,
                    home,
                    node: 0u32,
                    rank: min(terms.limit, comptime!(HIGHEST_PRICE)) << comptime!(TURN_BITS)
                        | place_in_line(buyer, &input.value.parameters),
                    access: terms.access,
                    limit: terms.limit,
                    rate: terms.rate,
                    x,
                    y,
                    amount: ticks(whole(demand.wanted), 0),
                    budget: demand.purchasing_power,
                },
            );
        }
        input.value.flags.set(job, u32::cast_from(listed));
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
}

#[system(threads)]
#[access(reads(
    Actor::basic_output_ticks,
    Firm::brokerage,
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
        if indexing::discoverable(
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
            stocked = shown && offer.offered;
            let capacity = input.value.capacity;
            Supply::store(&mut input.value.shelves, capacity, row, listing);
            Supply::store(&mut input.value.stock, capacity, row, listing);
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
    #[cube(comptime)]
    carriage: Carriage,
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
        let carried = match comptime!(input.value.carriage) {
            Carriage::Road => !networked,
            Carriage::Network => networked,
        };
        input.value.flags.set(row, u32::cast_from(carried));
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
            &mut control.words,
            &input.value.parameters,
            &books.config,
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
    control: &mut [u32],
    parameters: &EconomyParameters,
    config: &EconomyConfig,
    buyer: u32,
    order: &MarketProposal,
) {
    let actors = config.actors;
    order.store(proposals, buyer);
    if comptime!(market::search::exchange::brokered(parameters.market))
        && order.peer != NO_ACTOR
        && buyer >= config.first_firm
        && routing::networked(config)
        && routing::may_book(
            config,
            &routing::Delivery::new(buyer, order.peer, order.trip),
        )
    {
        control[flags::NETWORK_BOOKING_WORD] = 1;
    }
    mark_order(
        actors,
        requests,
        successes,
        parameters,
        buyer,
        u32::cast_from(order.peer != NO_ACTOR),
    );
}

#[derive(CubeType, CubeLaunch)]
struct ShortfallInput {
    #[cube(comptime)]
    side: Buyers,
    tables: MarketTables,
    jobs: u32,
    first_seller: u32,
    shelves: Words,
    shelf_counts: Words,
    shelf_count: u32,
    capacity: u32,
    requests: Words,
    proposals: Words,
    successes: Box<[u32]>,
    parameters: EconomyParameters,
}

#[derive(CubeType)]
struct NamedSeller {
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
            seller: no_actor(),
            shelf: Code::<Shelf>::of(Shelf::Unseen).bits(),
            cost: max_word(),
            trip: 0u32,
            available: zero(),
            compared: 0u32,
            seen_supply: false,
        }
    }

    fn compare(&mut self, seller: u32, trip: u32, shelf: Code<Shelf>, cost: u32, offer: &Stock) {
        if shelf.bits() < self.shelf || (shelf.bits() == self.shelf && cost < self.cost) {
            self.seller = seller;
            self.shelf = shelf.bits();
            self.cost = cost;
            self.trip = trip;
            self.available = offer.available;
        }
    }
}

#[cube]
impl ShortfallInput {
    fn consider(
        &self,
        economy: &EconomyView<'_>,
        terms: &BuyerTerms,
        buyer: u32,
        power: Ticks,
    ) -> NamedSeller {
        let mut named = NamedSeller::unseen();
        let length = self.shelf_counts.get(self.shelf_count);
        let start = mix(buyer ^ mix(self.parameters.settlement_rotation)) % max(length, 1);
        let compared = comptime!(compared_shops(self.side, self.parameters.market));
        let mut step = 0u32;
        while step < min(length, comptime!(SHELF_WINDOW)) && named.compared < compared {
            let row = (start + step) % max(length, 1);
            let listing = Supply::load(&self.shelves, self.capacity, row);
            let seller = self.first_seller + listing.owner;
            let offer = Stock::new(&self.tables, economy, seller, self.parameters.traded_good());
            let trip = economy.actors.distance(buyer, seller);
            if seller != buyer && trip <= economy.ledger.config.search_radius {
                named.seen_supply = named.seen_supply || offer.offered;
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
                    let shelf =
                        Code::select(offer.offered, Code::<Shelf>::of(Shelf::Stocked), sold_out);
                    named.compared += u32::cast_from(opened);
                    named.compare(seller, trip, shelf, cost, &offer);
                }
            }
            step += 1;
        }
        named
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
    input.value.parameters.refresh(&mut books.config);
    let job = members.item;
    let side = comptime!(input.value.side);
    let mut buyer = no_actor();
    if job < input.value.jobs {
        buyer = Columns::<SearchColumn>::new(&input.value.requests, books.config.actors)
            .get(SearchColumn::Jobs, job);
    }
    if buyer < books.config.actors
        && serves(
            &books.actors,
            &input.value.parameters,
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
            &input.value.parameters,
            buyer,
            side,
        );
        let named = input
            .value
            .consider(&economy, &terms, buyer, demand.purchasing_power);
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
        if comptime!(input.value.parameters.market == MarketFlag::Household) {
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
            &mut control.words,
            &input.value.parameters,
            &books.config,
            buyer,
            &order,
        );
    }
}
