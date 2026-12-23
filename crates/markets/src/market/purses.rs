use super::{
    assignment::Buyers,
    demand::{ConsumerQuotes, PurchaseRequest, Sources},
    earmarks,
    search::quotes::{
        self, QUOTE_MASK_WORDS, QuoteSource, ShopQuote, ShopQuoteRow, ShopQuotes, Shops,
    },
    stall::{Booth, Stall},
};
use crate::market::eligibility::{Marketplace, Trader};
use crate::{configuration::Configuration, *};
use anyhow::Result;
use bad_econ_compute::Device;
use bad_econ_core::table::Reading;
use bad_econ_core::{
    list::{List, Listed},
    operator::{Holder, Holders, Pool, Precision, Purse, Room, Unspent},
    parameters,
    play::Play,
    stream::StreamStore,
    system,
    system::{Config, RowId, System},
    table,
    table::{At, ColumnMarker, Extents, Key, KeyCount, Link, Ref, Table, Unique},
    world::TableStore,
};
use bad_econ_world::{
    business::merchant,
    columns::INPUT_SLOTS,
    host::Control,
    tables::{Actors, BidTrays, Firms, InputCosts, Inputs},
};
use burn_wgpu::CubeTensor;
use std::sync::Arc;

const WHOLE: u32 = 1_000_000;
const PRECISE: u64 = 1 << 40;
const HEADROOM: u64 = 3;
const ERRANDS: &str = "errands";

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum Budgeting {
    ByCost,
    NeedsFirst,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum PurseRule {
    Earmarked,
    Shared,
}

#[table]
pub struct Errand {
    tier: u32,
    requested: u32,
}

impl Key for Errand {
    const COUNT: KeyCount = KeyCount::Named(ERRANDS);
}

#[table]
pub struct Shopper {
    cell: Indexed<Errand, Link<Budget>>,
}

#[table]
pub struct Budget {
    cost: Ticks,
    wanted: Ticks,
    needed: Ticks,
    power: Ticks,
    opening: Ticks,
    floor: Ticks,
    reserve: Ticks,
    share: u32,
    gate: u32,
}

#[cube]
pub(super) fn cell_of(stall: &Stall, shoppers: &Shoppers, buyer: u32) -> Link<Budget> {
    shoppers
        .at(Ref::<Shopper>::new(buyer - stall.first_buyer))
        .cell(At::<Errand>::new(stall.errand))
}

#[cube]
pub(super) fn spendable(
    stall: &Stall,
    shoppers: &Shoppers,
    budgets: &Budgets,
    buyer: u32,
    power: Ticks,
) -> Ticks {
    match comptime!(stall.purse) {
        PurseRule::Earmarked => power,
        PurseRule::Shared => {
            let cell = cell_of(stall, shoppers, buyer);
            let mut share = 0u32;
            if cell.is_some() {
                share = budgets.at(cell.target()).share();
            }
            ratio_fixed(power, share, WHOLE).value
        }
    }
}

#[derive(Clone, Copy)]
pub struct BuyerRows {
    pub first: usize,
    pub count: usize,
}

impl BuyerRows {
    pub fn homes(config: &Configuration) -> Self {
        Self {
            first: 0,
            count: config.actors as usize,
        }
    }

    pub fn firms(config: &Configuration) -> Self {
        let first = config.first_firm as usize;
        Self {
            first,
            count: config.actors as usize - first,
        }
    }
}

#[parameters]
struct Quoting {
    #[cube(comptime)]
    source: QuoteSource,
}

#[parameters]
struct Numbering {
    #[cube(comptime)]
    precision: Precision,
    first_cell: u32,
}

#[parameters]
struct Splitting {
    #[cube(comptime)]
    budgeting: Budgeting,
}

pub struct Customers;

impl List for Customers {
    type Row = Holder;
}

pub trait Lent {
    fn tables(&self) -> Vec<TableStore>;
}

pub struct Shopping {
    precision: Precision,
    shoppers: TableStore,
    budgets: TableStore,
    errands: TableStore,
    quotes: TableStore,
    tiers: Vec<u32>,
    unspent: Unspent,
}

impl Lent for Shopping {
    fn tables(&self) -> Vec<TableStore> {
        vec![
            self.shoppers.clone(),
            self.budgets.clone(),
            self.errands.clone(),
            self.quotes.clone(),
        ]
    }
}

impl Shopping {
    pub fn new(
        device: &Device,
        config: &Configuration,
        buyers: BuyerRows,
        tiers: Vec<u32>,
        unspent: Unspent,
    ) -> Self {
        let precision = Precision::of(device, buyers.count);
        let cells = match precision {
            Precision::Flagged => buyers.count * tiers.len(),
            Precision::Exact => 0,
        };
        Self {
            precision,
            budgets: budgets(device, cells),
            shoppers: TableStore::unwritten(
                device,
                Arc::new(Shopper::schema()),
                &Extents::default().with(ERRANDS, tiers.len() as u32),
                buyers.count,
            ),
            errands: TableStore::filled::<Errand, ErrandMirror, _>(
                device,
                tiers.iter().copied(),
                |errands, row, tier| errands.set_tier(row, tier),
            ),
            quotes: shop_quotes(device, config),
            tiers,
            unspent,
        }
    }

    pub fn find_customers(&self, booths: &[Booth<'_>]) {
        let rows = booths.iter().map(|_| self.shoppers.rows);
        let quests = booths
            .iter()
            .zip(first_cells(rows))
            .map(|(booth, first_cell)| Quest {
                source: price_source(booth.world.config(), booth.parameters.market),
                day: booth.day().tune(Numbering {
                    precision: self.precision,
                    first_cell,
                }),
            })
            .collect::<Vec<_>>();
        Quest::run_all(quests, find_customers);
    }

    pub fn customers(device: &Device, shoppings: &[&Self]) -> Result<Vec<Vec<StreamStore>>> {
        let holders = shoppings
            .iter()
            .map(|shopping| Holders {
                table: &shopping.shoppers,
                column: shopper::cell::ID,
            })
            .collect::<Vec<_>>();
        Holders::list(device, &holders)
    }

    pub fn with_customers(self, device: &Device, customers: Vec<StreamStore>) -> Purses {
        let cells = || customers.iter().map(|customers| customers.capacity);
        let shopping = match self.precision {
            Precision::Flagged => self,
            Precision::Exact => Self {
                budgets: budgets(device, cells().sum()),
                ..self
            },
        };
        let budgets = &shopping.budgets;
        Purses {
            cells: shopping.shoppers.column(shopper::cell::ID),
            shares: budgets.column(budget::share::ID),
            floors: budgets.column(budget::floor::ID),
            reserves: budgets.column(budget::reserve::ID),
            gates: budgets.column(budget::gate::ID),
            customers,
            shopping,
        }
    }
}

pub struct Purses {
    shopping: Shopping,
    customers: Vec<StreamStore>,
    cells: CubeTensor,
    shares: CubeTensor,
    floors: CubeTensor,
    reserves: CubeTensor,
    gates: CubeTensor,
}

impl Lent for Purses {
    fn tables(&self) -> Vec<TableStore> {
        self.shopping.tables()
    }
}

impl Purses {
    pub fn fill(&self, booths: &[Booth<'_>], budgeting: Budgeting) {
        match self.shopping.precision {
            Precision::Flagged => {}
            Precision::Exact => self.estimate(booths),
        }
        booths.iter().take(1).for_each(|booth| {
            booth.day().tune(Splitting { budgeting }).run(share_purses);
        });
    }

    fn estimate(&self, booths: &[Booth<'_>]) {
        let cells = self.customers.iter().map(|customers| customers.capacity);
        let quests = booths
            .iter()
            .zip(&self.customers)
            .zip(first_cells(cells))
            .filter(|((_, customers), _)| customers.capacity > 0)
            .map(|((booth, customers), first_cell)| {
                let day = booth.day().tune(Numbering {
                    precision: self.shopping.precision,
                    first_cell,
                });
                day.hand_over::<Customers>(customers.clone());
                Quest {
                    source: price_source(booth.world.config(), booth.parameters.market),
                    day,
                }
            })
            .collect::<Vec<_>>();
        Quest::run_all(quests, estimate_costs);
    }

    pub fn customers(&self) -> &[StreamStore] {
        &self.customers
    }

    pub fn buyers(&self) -> usize {
        self.shopping.shoppers.rows
    }

    pub fn pool<'a>(&'a self, room: &'a Room) -> Pool<'a> {
        Pool {
            purse: Purse {
                cells: &self.cells,
                stride: self.shopping.shoppers.stride,
                buyers: self.shopping.shoppers.rows,
                count: self.shopping.budgets.rows,
            },
            shares: &self.shares,
            floors: &self.floors,
            room,
            reserves: &self.reserves,
            gates: &self.gates,
            tiers: &self.shopping.tiers,
            unspent: self.shopping.unspent,
        }
    }
}

fn budgets(device: &Device, cells: usize) -> TableStore {
    TableStore::unwritten(
        device,
        Arc::new(Budget::schema()),
        &Extents::default(),
        cells.max(1),
    )
}

fn first_cells(cells: impl Iterator<Item = usize>) -> impl Iterator<Item = u32> {
    cells.scan(0, |next, cells| {
        let first = *next;
        *next += cells as u32;
        Some(first)
    })
}

struct Quest<'a> {
    source: QuoteSource,
    day: Play<'a>,
}

impl<'a> Quest<'a> {
    fn run_all<S: System>(quests: Vec<Self>, system: S) {
        let (posted, indexed) = quests
            .into_iter()
            .partition::<Vec<_>, _>(|quest| quest.source == QuoteSource::Posted);
        let days = posted.into_iter().map(Self::quoted).collect::<Vec<_>>();
        Play::together(&days).run_apart(system.clone());
        indexed.into_iter().for_each(|quest| {
            quest.quoted().run(system.clone());
        });
    }

    fn quoted(self) -> Play<'a> {
        let source = self.source;
        let day = self.day.tune(Quoting { source });
        match source {
            QuoteSource::Posted => {}
            QuoteSource::Indexed => {
                day.run(index_shop_prices);
            }
            QuoteSource::Masked => {
                day.run(index_shop_prices).run(mask_shop_prices);
            }
        }
        day
    }
}

fn price_source(config: &Configuration, market: MarketFlag) -> QuoteSource {
    let words = config.actors as usize / BuyerRows::firms(config).count.max(1);
    match (market, config.trading.side, words) {
        (MarketFlag::Consumer(ConsumerMarket::Fuel | ConsumerMarket::Luxury), 1, words)
            if words >= 2 + QUOTE_MASK_WORDS as usize =>
        {
            QuoteSource::Masked
        }
        (MarketFlag::Consumer(ConsumerMarket::Fuel | ConsumerMarket::Luxury), _, 2..) => {
            QuoteSource::Indexed
        }
        _ => QuoteSource::Posted,
    }
}

pub fn shop_quotes(device: &Device, config: &Configuration) -> TableStore {
    TableStore::unwritten(
        device,
        Arc::new(ShopQuote::schema()),
        &Extents::default(),
        config.shops as usize,
    )
}

#[system(over = ShopQuote)]
pub fn index_shop_prices(
    mut quote: ShopQuoteRow,
    places: FirmsByCell,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    tables: MarketTables,
    terms: Config<EconomyParameters>,
) {
    let seller = places.listed(quote.id().row()).row();
    quotes::index_offer_price(
        &Marketplace::new(&tables, &config, &profiles),
        &Trader::at(&actors, &firms, seller),
        &terms.value,
        &mut quote,
    );
}

#[system(over = ShopQuote)]
pub fn mask_shop_prices(mut quote: ShopQuoteRow, quotes: ShopQuotes) {
    quotes::index_quote_masks(&quotes, &mut quote);
}

#[cube]
fn joins(profiles: &Profiles<Reading>, buyer: u32, #[comptime] side: Buyers) -> bool {
    profiles.at(Ref::new(buyer)).kind().is_household() == comptime!(side == Buyers::Shoppers)
}

#[cube]
fn request<'a>(
    market: &Marketplace<'a>,
    shops: &Shops<'a>,
    networks: &routing::Networks,
    parameters: &EconomyParameters,
    shopper: &Trader,
    control: &mut [u32],
    #[comptime] source: QuoteSource,
) -> PurchaseRequest {
    PurchaseRequest::new(
        &Sources::new(market, shops, networks),
        parameters,
        shopper,
        comptime!(ConsumerQuotes {
            source,
            purse: PurseRule::Shared,
        }),
        control,
    )
}

#[cube]
fn estimate(
    market: &Marketplace<'_>,
    shopper: &Trader,
    parameters: &EconomyParameters,
    order: &PurchaseRequest,
    budgets: &Budgets,
    cell: Ref<Budget>,
    control: &mut [u32],
) {
    let expected = expected_cost(market, shopper, parameters, order, control);
    let mut budget = budgets.claim(Unique::<Budget>::assume(cell));
    budget.set_wanted(order.wanted);
    budget.set_needed(minimum(order.needed, order.wanted));
    budget.set_cost(narrowed(max(expected, 1u64)));
    budget.set_power(order.purchasing_power);
}

#[system(over = Shopper)]
fn find_customers(
    mut shopper: ShopperRow,
    budgets: Budgets,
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
    stall: Stall,
    quoting: Quoting,
    numbering: Numbering,
    terms: Config<EconomyParameters>,
) {
    let row = shopper.id().row();
    let buyer = stall.first_buyer + row;
    let mut cell = Link::<Budget>::none();
    if joins(&profiles, buyer, comptime!(stall.side)) {
        let market = Marketplace::new(&tables, &config, &profiles);
        let trader = Trader::at(&actors, &firms, buyer);
        let order = request(
            &market,
            &Shops::new(&places, &quotes, &trays, &actors, &firms),
            &networks,
            &terms.value,
            &trader,
            &mut control.words,
            comptime!(quoting.source),
        );
        if order.search {
            let place = Ref::<Budget>::new(numbering.first_cell + row);
            cell = Link::<Budget>::some(place);
            match comptime!(numbering.precision) {
                Precision::Flagged => estimate(
                    &market,
                    &trader,
                    &terms.value,
                    &order,
                    &budgets,
                    place,
                    &mut control.words,
                ),
                Precision::Exact => {}
            }
        }
    }
    shopper.set_cell(At::<Errand>::new(stall.errand), cell);
}

#[system(over = Listed<Customers>)]
fn estimate_costs(
    id: RowId,
    customers: Listed<Customers>,
    shoppers: Shoppers,
    budgets: Budgets,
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
    stall: Stall,
    quoting: Quoting,
    numbering: Numbering,
    terms: Config<EconomyParameters>,
) {
    if customers.holds(id.row) {
        let row = customers.at(id.row).row;
        let market = Marketplace::new(&tables, &config, &profiles);
        let shopper = Trader::at(&actors, &firms, stall.first_buyer + row);
        let order = request(
            &market,
            &Shops::new(&places, &quotes, &trays, &actors, &firms),
            &networks,
            &terms.value,
            &shopper,
            &mut control.words,
            comptime!(quoting.source),
        );
        let cell = Ref::<Budget>::new(numbering.first_cell + id.row);
        estimate(
            &market,
            &shopper,
            &terms.value,
            &order,
            &budgets,
            cell,
            &mut control.words,
        );
        let mut errands = shoppers.claim(Unique::<Shopper>::assume(Ref::<Shopper>::new(row)));
        errands.set_cell(At::<Errand>::new(stall.errand), Link::<Budget>::some(cell));
    }
}

#[cube]
fn expected_cost(
    market: &Marketplace<'_>,
    buyer: &Trader,
    parameters: &EconomyParameters,
    order: &PurchaseRequest,
    control: &mut [u32],
) -> u64 {
    let quoted = native(times(order.wanted, order.price).record(control));
    let booked = booked_cost(market, buyer, parameters, order.wanted, control);
    select(order.price > 0, quoted, booked)
}

#[cube]
fn booked_cost(
    market: &Marketplace<'_>,
    buyer: &Trader,
    parameters: &EconomyParameters,
    wanted: Ticks,
    control: &mut [u32],
) -> u64 {
    let good = parameters.traded_good();
    if comptime!(parameters.market != MarketFlag::Input(InputMarket::Construction))
        && merchant(&buyer.actor)
    {
        earmarks::restocking_cost(
            market,
            buyer,
            good,
            wanted,
            earmarks::restocking_visits(parameters),
            control,
        )
    } else {
        let actor = &buyer.actor;
        let mut cost = market.tables.opening_price(good - 1);
        for slot in 0..INPUT_SLOTS {
            let booked = actor
                .input_costs(At::<InputCosts>::new(slot))
                .extract(LOW_WORD);
            if booked > 0 && actor.inputs(At::<Inputs>::new(slot)).extract(LOW_WORD) == good {
                cost = booked;
            }
        }
        native(times(wanted, cost).record(control))
    }
}

#[cube]
fn fraction(part: u64, whole: u64) -> u64 {
    let shift = select(whole > comptime!(PRECISE), 20u64, 0u64);
    (part >> shift) * u64::cast_from(WHOLE) / max(whole >> shift, 1u64)
}

#[cube]
fn scaled(amount: u64, fraction: u64) -> u64 {
    let whole = u64::cast_from(WHOLE);
    (amount / whole) * fraction + (amount % whole) * fraction / whole
}

#[cube]
fn past(errands: &Errands, first: u32) -> u32 {
    let tier = errands.at(Ref::<Errand>::new(first)).tier();
    let mut past = first + 1;
    while past < errands.count() && errands.at(Ref::<Errand>::new(past)).tier() == tier {
        past += 1;
    }
    past
}

#[derive(CubeType)]
struct Means {
    cash: u64,
    first_need: u32,
}

#[cube]
impl Means {
    fn of(shopper: &ShopperRow, errands: &Errands, budgets: &Budgets) -> Means {
        let mut means = Means {
            cash: 0u64,
            first_need: no_actor(),
        };
        for errand in 0..errands.count() {
            let cell = shopper.cell(At::<Errand>::new(errand));
            if cell.is_some() {
                let tier = errands.at(Ref::<Errand>::new(errand)).tier();
                means.cash = max(means.cash, native(budgets.at(cell.target()).power()));
                means.first_need = min(means.first_need, tier);
            }
        }
        means
    }
}

#[cube]
fn need_cost(budget: &BudgetView, #[comptime] budgeting: Budgeting) -> u64 {
    match comptime!(budgeting) {
        Budgeting::ByCost => 0u64,
        Budgeting::NeedsFirst => scaled(
            native(budget.cost()),
            fraction(native(budget.needed()), native(budget.wanted())),
        ),
    }
}

#[derive(CubeType)]
struct Split {
    needs: u64,
    extras: u64,
    urgent: u64,
}

#[cube]
impl Split {
    fn of(
        shopper: &ShopperRow,
        budgets: &Budgets,
        cash: u64,
        first: u32,
        past: u32,
        #[comptime] budgeting: Budgeting,
    ) -> Split {
        let mut cost = 0u64;
        let mut needs = 0u64;
        for errand in first..past {
            let cell = shopper.cell(At::<Errand>::new(errand));
            if cell.is_some() {
                let budget = budgets.at(cell.target());
                cost += native(budget.cost());
                needs += need_cost(&budget, budgeting);
            }
        }
        let extras = cost - needs;
        let covered = min(cash, needs);
        let spare = min(cash - covered, extras);
        Split {
            needs,
            extras,
            urgent: fraction(covered, covered + spare),
        }
    }

    fn share(&self, budget: &BudgetView, #[comptime] budgeting: Budgeting) -> u32 {
        let whole = u64::cast_from(WHOLE);
        let need = need_cost(budget, budgeting);
        let extra = native(budget.cost()) - need;
        let urgent = self.urgent * fraction(need, self.needs);
        u32::cast_from((urgent + (whole - self.urgent) * fraction(extra, self.extras)) / whole)
    }
}

#[cube]
fn settle(budgets: &Budgets, cell: Ref<Budget>, means: &Means, tier: u32, share: u32) {
    let budget = budgets.at(cell);
    let power = budget.power();
    let reserve = native(budget.cost()) * HEADROOM;
    let spare = native(budget.wanted()) - native(budget.needed());
    let opening = select(
        means.first_need == tier,
        ratio_fixed(power, share, WHOLE).value,
        zero(),
    );
    let mut settled = budgets.claim(Unique::<Budget>::assume(cell));
    settled.set_share(share);
    settled.set_opening(opening);
    settled.set_floor(narrowed(means.cash - native(power)));
    settled.set_reserve(narrowed(reserve));
    settled.set_gate(u32::cast_from(min(spare, comptime!(u64::from(u32::MAX)))));
}

#[system(over = Shopper)]
fn share_purses(shopper: ShopperRow, errands: Errands, budgets: Budgets, splitting: Splitting) {
    let means = Means::of(&shopper, &errands, &budgets);
    let mut first = 0u32;
    while first < errands.count() {
        let tier = errands.at(Ref::<Errand>::new(first)).tier();
        let past = past(&errands, first);
        let split = Split::of(
            &shopper,
            &budgets,
            means.cash,
            first,
            past,
            comptime!(splitting.budgeting),
        );
        for errand in first..past {
            let cell = shopper.cell(At::<Errand>::new(errand));
            if cell.is_some() {
                let budget = budgets.at(cell.target());
                let share = split.share(&budget, comptime!(splitting.budgeting));
                settle(&budgets, cell.target(), &means, tier, share);
            }
        }
        first = past;
    }
}
