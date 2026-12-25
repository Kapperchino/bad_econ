use super::{
    assignment::Buyers,
    crew::Crew,
    demand::{PurchaseRequest, Sources},
    earmarks,
    search::quotes::{
        self, QUOTE_MASK_WORDS, QuoteSource, ShopQuote, ShopQuoteRow, ShopQuotes, Shops,
    },
    stall::{Booth, Stall, whole},
};
use crate::households::consumption::{Allowance, Tip};
use crate::market::eligibility::{Marketplace, Trader};
use crate::{configuration::Configuration, *};
use anyhow::Result;
use bad_econ_compute::Device;
use bad_econ_core::table::Reading;
use bad_econ_core::{
    groups::Groups,
    list::{List, Listed},
    operator::{Holder, NumberedList, Numbering, Pairs, Pool, Precision, Purse, Room, Unspent},
    parameters,
    play::Play,
    stream::StreamStore,
    system,
    system::{Config, RowId, System},
    table,
    table::{At, ColumnMarker, Extents, Key, KeyCount, Link, Reads, Ref, Table, Unique},
    world::TableStore,
};
use bad_econ_domain::codes::word_codes;
use bad_econ_world::{
    business::merchant,
    columns::INPUT_SLOTS,
    host::Control,
    tables::{Actor, Actors, BidTrays, EachGood, Firms, InputCosts, Inputs},
};
use burn_wgpu::CubeTensor;
use std::sync::Arc;

const WHOLE: u32 = 1_000_000;
const PRECISE: u64 = 1 << 40;
const HEADROOM: u64 = 3;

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

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keepsake {
    Nothing = 0,
    Meal = 1,
    Materials = 2,
}
}

impl Keepsake {
    fn of(market: MarketFlag) -> Self {
        match market {
            MarketFlag::Household => Self::Meal,
            MarketFlag::Input(InputMarket::Construction) => Self::Materials,
            _ => Self::Nothing,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Need {
    pub tier: u32,
    good: u32,
    keepsake: Keepsake,
}

impl Need {
    pub fn new(tier: u32, parameters: &EconomyParameters) -> Self {
        Self {
            tier,
            good: parameters.good,
            keepsake: Keepsake::of(parameters.market),
        }
    }
}

#[table]
pub struct Errand {
    tier: u32,
    good: u32,
    keepsake: u32,
    requested: Ticks,
}

impl Key for Errand {
    const COUNT: KeyCount = EachGood::COUNT;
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
    fresh: Ticks,
    opening: Ticks,
    floor: Ticks,
    reserve: Ticks,
    share: u32,
    gate: u32,
    bought: Ticks,
    paid: Ticks,
    shop: u32,
    price: u32,
}

#[table]
pub struct Basket {
    wanted: Indexed<Errand, u32>,
    bill: Ticks,
    consumers: u32,
    spare: Ticks,
}

#[table]
pub struct Saver {
    consumers: u32,
    spare: Ticks,
}

#[cube]
impl<A: 'static> BasketView<A> {
    fn allowance(&self) -> Allowance
    where
        A: Reads<basket::consumers> + Reads<basket::spare>,
    {
        Allowance {
            consumers: self.consumers(),
            spare: self.spare(),
        }
    }

    fn untouched(&self, order: &PurchaseRequest, urgent: u32) -> Ticks
    where
        A: Reads<basket::wanted>,
    {
        let mut sought = 0u32;
        for errand in 0..urgent {
            sought |= self.wanted(At::<Errand>::new(errand));
        }
        select(sought == 0, order.purchasing_power, zero())
    }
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

#[derive(Clone)]
pub struct BuyerRows {
    pub first: usize,
    pub count: usize,
    members: usize,
    crowds: Option<Groups>,
}

impl BuyerRows {
    pub fn homes(crowds: &Groups) -> Self {
        Self {
            first: 0,
            count: crowds.count(),
            members: crowds.members(),
            crowds: Some(crowds.clone()),
        }
    }

    pub fn firms(config: &Configuration) -> Self {
        let first = config.first_firm as usize;
        let count = config.actors as usize - first;
        Self {
            first,
            count,
            members: count,
            crowds: None,
        }
    }

    fn savers(&self) -> usize {
        self.crowds.as_ref().map_or(1, Groups::members)
    }

    pub fn nobody(config: &Configuration) -> Self {
        Self {
            count: 0,
            members: 0,
            ..Self::firms(config)
        }
    }
}

#[parameters]
struct Quoting {
    #[cube(comptime)]
    source: QuoteSource,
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
    pairs: Pairs<shopper::cell>,
    errands: TableStore,
    quotes: TableStore,
    baskets: TableStore,
    savers: TableStore,
    crowds: Option<Groups>,
    tiers: Vec<u32>,
    unspent: Unspent,
}

impl Lent for Shopping {
    fn tables(&self) -> Vec<TableStore> {
        vec![
            self.pairs.links().clone(),
            self.pairs.cells().clone(),
            self.errands.clone(),
            self.quotes.clone(),
            self.baskets.clone(),
            self.savers.clone(),
        ]
        .into_iter()
        .chain(self.crowds.iter().flat_map(Groups::tables))
        .collect()
    }
}

impl Shopping {
    pub fn new(
        device: &Device,
        config: &Configuration,
        buyers: BuyerRows,
        needs: &[Need],
        unspent: Unspent,
    ) -> Self {
        Self {
            pairs: Pairs::new(device, buyers.count, needs.len()),
            errands: TableStore::filled::<Errand, ErrandMirror, _>(
                device,
                needs.iter(),
                |errands, row, need| {
                    errands.set_tier(row, need.tier);
                    errands.set_good(row, need.good);
                    errands.set_keepsake(row, need.keepsake as u32);
                },
            ),
            quotes: shop_quotes(device, config),
            baskets: TableStore::cleared::<Basket>(device, buyers.members.max(1)),
            savers: TableStore::cleared::<Saver>(device, buyers.savers()),
            crowds: buyers.crowds,
            tiers: needs.iter().map(|need| need.tier).collect(),
            unspent,
        }
    }

    pub fn find_customers(&self, booths: &[Booth<'_>]) {
        booths
            .iter()
            .filter(|booth| draws_on_savings(booth.parameters.market))
            .take(1)
            .for_each(|booth| {
                booth.day().run(count_savings).run(set_allowances);
            });
        let mut quests = booths
            .iter()
            .zip(self.pairs.by_row())
            .map(|(booth, numbering)| Quest {
                source: price_source(booth.world.config(), booth.parameters.market),
                day: booth.day().tune(numbering),
            });
        self.tiers
            .chunk_by(|one, next| one == next)
            .for_each(|tier| {
                Quest::run_all(quests.by_ref().take(tier.len()).collect(), find_customers);
            });
    }

    pub fn customers(device: &Device, shoppings: &[&Self]) -> Result<Vec<Vec<StreamStore>>> {
        let pairs = shoppings.iter().map(|shopping| &shopping.pairs);
        Pairs::list(device, &pairs.collect::<Vec<_>>())
    }

    pub fn with_customers(self, device: &Device, customers: Vec<StreamStore>) -> Purses {
        let shopping = Self {
            pairs: self.pairs.fitted(device, &customers),
            ..self
        };
        let budgets = shopping.pairs.cells();
        Purses {
            cells: shopping.pairs.links().column(shopper::cell::ID),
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
        match self.shopping.pairs.precision() {
            Precision::Flagged => {}
            Precision::Exact => self.estimate(booths),
        }
        booths.iter().take(1).for_each(|booth| {
            booth.day().tune(Splitting { budgeting }).run(share_purses);
        });
    }

    fn estimate(&self, booths: &[Booth<'_>]) {
        let numbered = self.shopping.pairs.by_list(&self.customers);
        let quests = numbered
            .map(
                |NumberedList {
                     key,
                     list,
                     numbering,
                 }| {
                    let booth = &booths[key];
                    let day = booth.day().tune(numbering);
                    day.hand_over::<Customers>(list.clone());
                    Quest {
                        source: price_source(booth.world.config(), booth.parameters.market),
                        day,
                    }
                },
            )
            .collect::<Vec<_>>();
        Quest::run_all(quests, estimate_costs);
    }

    pub fn customers(&self) -> &[StreamStore] {
        &self.customers
    }

    pub fn buyers(&self) -> usize {
        self.shopping.pairs.links().rows
    }

    pub fn pool<'a>(&'a self, room: &'a Room) -> Pool<'a> {
        Pool {
            purse: Purse {
                cells: &self.cells,
                stride: self.shopping.pairs.links().stride,
                buyers: self.shopping.pairs.links().rows,
                count: self.shopping.pairs.cells().rows,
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

fn draws_on_savings(market: MarketFlag) -> bool {
    match market {
        MarketFlag::Consumer(ConsumerMarket::Fuel) => false,
        MarketFlag::Consumer(_) => true,
        _ => false,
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
fn can_pay(allowance: &Allowance, #[comptime] market: MarketFlag) -> bool {
    let mut able = true;
    if comptime!(draws_on_savings(market)) {
        able = !equal(allowance.spare, zero());
    }
    able
}

#[system(over = Saver)]
fn count_savings(
    mut saver: SaverRow,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    mut control: Control,
    terms: Config<EconomyParameters>,
) {
    if profiles.at(Ref::beside(saver.id())).kind().is_household() {
        let allowance = Allowance::of(
            &config,
            &actors,
            &terms.value,
            &actors.at(Ref::<Actor>::beside(saver.id())),
            &mut control.words,
        );
        saver.set_consumers(allowance.consumers);
        saver.set_spare(allowance.spare);
    }
}

#[system(over = Basket)]
fn set_allowances(mut basket: BasketRow, crew: Crew, savers: Savers) {
    let saver = savers.at(Ref::<Saver>::new(crew.nth(basket.id().row())));
    basket.set_consumers(saver.consumers());
    basket.set_spare(saver.spare());
}

#[derive(CubeType)]
struct Demand {
    buyers: u32,
    wanted: u64,
    needed: u64,
    cost: u64,
    power: u64,
    fresh: u64,
}

#[cube]
impl Demand {
    fn none() -> Demand {
        Demand {
            buyers: 0u32,
            wanted: 0u64,
            needed: 0u64,
            cost: 0u64,
            power: 0u64,
            fresh: 0u64,
        }
    }

    fn join(&mut self, order: &PurchaseRequest, expected: u64, fresh: Ticks) {
        let wanted = ticks(whole(order.wanted), 0);
        self.wanted += native(wanted);
        self.needed += native(minimum(order.needed, wanted));
        self.cost += max(expected, 1u64);
        self.power += native(order.purchasing_power);
        self.fresh += native(fresh);
    }

    fn settle(&self, budgets: &Budgets, cell: Ref<Budget>) {
        let mut budget = budgets.claim(Unique::<Budget>::assume(cell));
        budget.set_wanted(narrowed(self.wanted));
        budget.set_needed(narrowed(self.needed));
        budget.set_cost(narrowed(self.cost));
        budget.set_power(narrowed(self.power));
        budget.set_fresh(narrowed(self.fresh));
    }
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
    crew: Crew,
    baskets: Baskets,
    quoting: Quoting,
    numbering: Numbering,
    terms: Config<EconomyParameters>,
) {
    let row = shopper.id().row();
    let market = Marketplace::new(&tables, &config, &profiles);
    let shops = Shops::new(&places, &quotes, &trays, &actors, &firms);
    let sources = Sources::new(&market, &shops, &networks);
    let tip = Tip::from(
        &market,
        &shops,
        &terms.value,
        &Trader::at(&actors, &firms, crew.richest(row)),
        comptime!(quoting.source),
        &mut control.words,
    );
    let errand = At::<Errand>::new(crew.stall.errand);
    let mut demand = Demand::none();
    for seat in crew.first(row)..crew.past(row) {
        let mut basket = baskets.claim(Unique::<Basket>::assume(Ref::<Basket>::new(seat)));
        let allowance = basket.view().allowance();
        let buyer = crew.nth(seat);
        if can_pay(&allowance, comptime!(terms.value.market))
            && joins(&profiles, buyer, comptime!(crew.stall.side))
        {
            let trader = Trader::at(&actors, &firms, buyer);
            let mut order = PurchaseRequest::of(
                &sources,
                &terms.value,
                &trader,
                &tip,
                &allowance,
                comptime!(crew.stall.side),
                &mut control.words,
            );
            let members = purse_holders(&config, &trader, comptime!(crew.stall.side));
            if crew.members(row) > 1 || members > 1 {
                order.keep_change(&market, terms.value.traded_good(), members);
            }
            if order.search {
                basket.set_wanted(errand, whole(order.wanted));
                demand.buyers += 1;
                match comptime!(numbering.precision) {
                    Precision::Flagged => {
                        let expected = expected_cost(
                            &market,
                            &trader,
                            &terms.value,
                            &order,
                            comptime!(crew.stall.side),
                            &mut control.words,
                        );
                        let fresh = basket.view().untouched(&order, crew.stall.urgent);
                        demand.join(&order, expected, fresh);
                    }
                    Precision::Exact => {}
                }
            }
        }
    }
    let mut cell = Link::<Budget>::none();
    if demand.buyers > 0 {
        let place = Ref::<Budget>::new(numbering.first + row);
        cell = Link::<Budget>::some(place);
        match comptime!(numbering.precision) {
            Precision::Flagged => demand.settle(&budgets, place),
            Precision::Exact => {}
        }
    }
    shopper.set_cell(errand, cell);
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
    crew: Crew,
    baskets: Baskets,
    quoting: Quoting,
    numbering: Numbering,
    terms: Config<EconomyParameters>,
) {
    if customers.holds(id.row) {
        let row = customers.at(id.row).row;
        let market = Marketplace::new(&tables, &config, &profiles);
        let shops = Shops::new(&places, &quotes, &trays, &actors, &firms);
        let sources = Sources::new(&market, &shops, &networks);
        let tip = Tip::from(
            &market,
            &shops,
            &terms.value,
            &Trader::at(&actors, &firms, crew.richest(row)),
            comptime!(quoting.source),
            &mut control.words,
        );
        let errand = At::<Errand>::new(crew.stall.errand);
        let mut demand = Demand::none();
        for seat in crew.first(row)..crew.past(row) {
            let basket = baskets.at(Ref::<Basket>::new(seat));
            if basket.wanted(errand) > 0 {
                let trader = Trader::at(&actors, &firms, crew.nth(seat));
                let mut order = PurchaseRequest::of(
                    &sources,
                    &terms.value,
                    &trader,
                    &tip,
                    &basket.allowance(),
                    comptime!(crew.stall.side),
                    &mut control.words,
                );
                let members = purse_holders(&config, &trader, comptime!(crew.stall.side));
                if crew.members(row) > 1 || members > 1 {
                    order.keep_change(&market, terms.value.traded_good(), members);
                }
                let expected = expected_cost(
                    &market,
                    &trader,
                    &terms.value,
                    &order,
                    comptime!(crew.stall.side),
                    &mut control.words,
                );
                let fresh = basket.untouched(&order, crew.stall.urgent);
                demand.join(&order, expected, fresh);
            }
        }
        let cell = Ref::<Budget>::new(numbering.first + id.row);
        demand.settle(&budgets, cell);
        let mut errands = shoppers.claim(Unique::<Shopper>::assume(Ref::<Shopper>::new(row)));
        errands.set_cell(errand, Link::<Budget>::some(cell));
    }
}

#[cube]
fn purse_holders(config: &EconomyConfig, buyer: &Trader, #[comptime] side: Buyers) -> u32 {
    match comptime!(side) {
        Buyers::Shoppers => max(households::consumers(config, &buyer.actor), 1),
        Buyers::Firms => 1u32.runtime(),
    }
}

#[cube]
fn expected_cost(
    market: &Marketplace<'_>,
    buyer: &Trader,
    parameters: &EconomyParameters,
    order: &PurchaseRequest,
    #[comptime] side: Buyers,
    control: &mut [u32],
) -> u64 {
    let quoted = native(times(order.wanted, order.price).record(control));
    let booked = match comptime!(side) {
        Buyers::Shoppers => {
            let opening = market.tables.opening_price(parameters.traded_good() - 1);
            native(times(order.wanted, opening).record(control))
        }
        Buyers::Firms => booked_cost(market, buyer, parameters, order.wanted, control),
    };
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
    quotient(
        (part >> shift) * u64::cast_from(WHOLE),
        max(whole >> shift, 1u64),
    )
}

#[cube]
fn scaled(amount: u64, fraction: u64) -> u64 {
    let whole = u64::cast_from(WHOLE);
    let units = quotient(amount, whole);
    units * fraction + quotient((amount - units * whole) * fraction, whole)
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
    fresh: u64,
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
        let mut fresh = 0u64;
        let mut cost = 0u64;
        let mut needs = 0u64;
        for errand in first..past {
            let cell = shopper.cell(At::<Errand>::new(errand));
            if cell.is_some() {
                let budget = budgets.at(cell.target());
                fresh = max(fresh, native(budget.fresh()));
                cost += native(budget.cost());
                needs += need_cost(&budget, budgeting);
            }
        }
        let extras = cost - needs;
        let covered = min(cash, needs);
        let spare = min(cash - covered, extras);
        Split {
            fresh,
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
        u32::cast_from(quotient(
            urgent + (whole - self.urgent) * fraction(extra, self.extras),
            whole,
        ))
    }
}

#[cube]
fn settle(budgets: &Budgets, cell: Ref<Budget>, split: &Split, cash: u64, share: u32) {
    let budget = budgets.at(cell);
    let reserve = native(budget.cost()) * HEADROOM;
    let spare = native(budget.wanted()) - native(budget.needed());
    let opening = minimum(
        budget.fresh(),
        ratio_fixed(narrowed(split.fresh), share, WHOLE).value,
    );
    let mut settled = budgets.claim(Unique::<Budget>::assume(cell));
    settled.set_share(share);
    settled.set_opening(opening);
    settled.set_floor(narrowed(cash - native(budget.power())));
    settled.set_reserve(narrowed(reserve));
    settled.set_gate(u32::cast_from(min(spare, comptime!(u64::from(u32::MAX)))));
    settled.set_bought(zero());
    settled.set_paid(zero());
}

#[cube]
fn largest_budget(shopper: &ShopperRow, errands: &Errands, budgets: &Budgets) -> u64 {
    let mut largest = 0u64;
    for errand in 0..errands.count() {
        let cell = shopper.cell(At::<Errand>::new(errand));
        if cell.is_some() {
            largest = max(largest, native(budgets.at(cell.target()).power()));
        }
    }
    largest
}

#[system(over = Shopper)]
fn share_purses(shopper: ShopperRow, errands: Errands, budgets: Budgets, splitting: Splitting) {
    let cash = largest_budget(&shopper, &errands, &budgets);
    let mut pooled = 0u64;
    let mut first = 0u32;
    while first < errands.count() {
        let past = past(&errands, first);
        let split = Split::of(
            &shopper,
            &budgets,
            cash,
            first,
            past,
            comptime!(splitting.budgeting),
        );
        pooled += split.fresh;
        for errand in first..past {
            let cell = shopper.cell(At::<Errand>::new(errand));
            if cell.is_some() {
                let budget = budgets.at(cell.target());
                let share = split.share(&budget, comptime!(splitting.budgeting));
                settle(&budgets, cell.target(), &split, max(cash, pooled), share);
            }
        }
        first = past;
    }
}
