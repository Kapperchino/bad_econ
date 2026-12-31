use super::{
    assignment::{Buyers, LIMITLESS},
    crew::Crew,
    demand::{PurchaseRequest, Sources},
    earmarks,
    search::quotes::{
        self, QUOTE_MASK_WORDS, QuoteSource, ShopQuote, ShopQuoteRow, ShopQuotes, Shops,
    },
    stall::{Booth, Stall, whole},
};
use crate::households::consumption::{Allowance, HouseholdPurchase, Tip};
use crate::market::eligibility::{Marketplace, Trader};
use crate::{configuration::Configuration, *};
use anyhow::Result;
use bad_econ_core::Buffer;
use bad_econ_core::table::Reading;
use bad_econ_core::{Device, gpu::random::mix, parallel::reduction::checked_sum};
use bad_econ_core::{
    bundle,
    groups::Groups,
    list::{List, Listed},
    model,
    operator::{Holder, NumberedList, Numbering, Pairs, Pool, Precision, Purse, Room, Unspent},
    parameters,
    play::Play,
    stream::StreamStore,
    system::{Config, Group, RowId, System},
    table,
    table::{At, ColumnMarker, Extents, Key, KeyCount, Link, Reads, Ref, Table, TableName, Unique},
    world::{Plot, Store, TableStore},
};
use bad_econ_domain::codes::word_codes;
use bad_econ_world::{
    business::merchant,
    columns::INPUT_SLOTS,
    host::Control,
    purses::Means,
    tables::{Actor, Actors, BidTrays, EachGood, Firms, InputCosts, Inputs, Purse as Wallet},
    world::World,
};
use std::sync::Arc;

const WHOLE: u32 = 1_000_000;
const PRECISE: u64 = 1 << 40;
const HEADROOM: u32 = 3;
const HAGGLING: u32 = 2;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum Budgeting {
    ByCost,
    NeedsFirst,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum PurseRule {
    Earmarked,
    Shared,
    SetAside,
}

impl PurseRule {
    pub fn of(side: Buyers, world: &World) -> Self {
        match (side, world.tables.get(Wallet::NAME)) {
            (Buyers::Shoppers, Some(_)) => Self::SetAside,
            _ => Self::Shared,
        }
    }
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fund {
    Income = 0,
    Savings = 1,
}
}

impl Fund {
    pub(super) fn of(market: MarketFlag) -> Self {
        match market {
            MarketFlag::Consumer(ConsumerMarket::Fuel) => Self::Income,
            MarketFlag::Consumer(_) => Self::Savings,
            _ => Self::Income,
        }
    }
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
    fund: Fund,
}

impl Need {
    pub fn new(tier: u32, parameters: &EconomyParameters) -> Self {
        Self {
            tier,
            good: parameters.good,
            keepsake: Keepsake::of(parameters.market),
            fund: Fund::of(parameters.market),
        }
    }
}

#[table]
pub struct Errand {
    tier: u32,
    good: u32,
    keepsake: u32,
    fund: u32,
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
    limit: u32,
}

#[table]
pub struct Basket {
    coal_target: Ticks,
    wood_target: Ticks,
    bread_target: Ticks,
    bread_cycle: Ticks,
    wanted: Indexed<Errand, u32>,
    payable: u32,
    bill: Ticks,
    stocked_bands: u32,
    savers: u32,
    spare: Ticks,
    goal: Ticks,
}

#[table]
pub struct Parcel {
    basket: Unique<Basket>,
    units: u32,
    unit_price: Ticks,
    savings_draw: u32,
    spending_draw: u32,
}

#[table]
pub struct Saver {
    stocked_bands: u32,
    savers: u32,
    spare: Ticks,
    goal: Ticks,
}

#[calculation]
impl<A: 'static> BasketView<A> {
    fn allowance(&self) -> Allowance
    where
        A: Reads<basket::stocked_bands>
            + Reads<basket::savers>
            + Reads<basket::spare>
            + Reads<basket::goal>,
    {
        Allowance {
            stocked_bands: self.stocked_bands(),
            savers: self.savers(),
            spare: self.spare(),
            goal: self.goal(),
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

#[calculation]
pub(super) fn cell_of(stall: &Stall, shoppers: &Shoppers, buyer: u32) -> Link<Budget> {
    shoppers
        .at(Ref::<Shopper>::new(buyer - stall.first_buyer))
        .cell(At::<Errand>::new(stall.errand))
}

#[calculation]
pub(super) fn spendable(
    stall: &Stall,
    shoppers: &Shoppers,
    budgets: &Budgets,
    buyer: u32,
    power: Ticks,
) -> Ticks {
    match const { stall.purse } {
        PurseRule::Earmarked => power,
        PurseRule::Shared | PurseRule::SetAside => {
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

    fn parcels(&self) -> usize {
        match &self.crowds {
            Some(Groups::Together { .. }) => self.members,
            Some(Groups::Apart(_)) | None => 1,
        }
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
    #[fixed]
    source: QuoteSource,
}

#[parameters]
struct Splitting {
    #[fixed]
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
    supplies: Store,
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
        ]
        .into_iter()
        .chain(self.supplies.tables().iter().cloned())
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
                    errands.set_fund(row, need.fund as u32);
                },
            ),
            supplies: Store::laid(
                device,
                Basket::NAME,
                [
                    Plot::of::<Basket>(&Extents::default(), buyers.members.max(1)),
                    Plot::of::<Parcel>(&Extents::default(), buyers.parcels()),
                    Plot::of::<ShopQuote>(&Extents::default(), config.shops as usize),
                    Plot::of::<Saver>(&Extents::default(), buyers.savers()),
                ],
            ),
            crowds: buyers.crowds,
            tiers: needs.iter().map(|need| need.tier).collect(),
            unspent,
        }
    }

    pub fn find_customers(&self, booths: &[Booth<'_>]) {
        booths
            .iter()
            .filter(|booth| Fund::of(booth.parameters.market) == Fund::Savings)
            .take(1)
            .for_each(|booth| {
                booth.day().run(count_savings).run(set_allowances);
            });
        let mut quests = booths
            .iter()
            .zip(self.pairs.by_row())
            .map(|(booth, numbering)| Quest {
                source: price_source(booth),
                day: booth.day().tune(numbering),
            });
        self.tiers
            .chunk_by(|one, next| one == next)
            .for_each(|tier| {
                let quests = quests.by_ref().take(tier.len()).collect();
                match self.crowds {
                    Some(Groups::Together { .. }) => Quest::run_all(quests, find_crowds),
                    Some(Groups::Apart(_)) | None => Quest::run_all(quests, find_customers),
                }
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
    cells: Buffer,
    shares: Buffer,
    floors: Buffer,
    reserves: Buffer,
    gates: Buffer,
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
            let day = booth.day().tune(Splitting { budgeting });
            match booth.stall.purse {
                PurseRule::SetAside => day.run(share_purses),
                PurseRule::Shared | PurseRule::Earmarked => day.run(share_budgets),
            };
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
                    day.hand_over::<Customers>(list.clone()).run(assign_budget);
                    Quest {
                        source: price_source(booth),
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

fn price_source(booth: &Booth<'_>) -> QuoteSource {
    let config = booth.world.config();
    let words = config.actors as usize / BuyerRows::firms(config).count.max(1);
    let quoted = match (booth.parameters.market, booth.stall.purse) {
        (MarketFlag::Consumer(ConsumerMarket::Fuel | ConsumerMarket::Luxury), _)
        | (
            MarketFlag::Household | MarketFlag::Consumer(ConsumerMarket::Other),
            PurseRule::SetAside,
        ) => words,
        _ => 0,
    };
    match (config.trading.side, quoted) {
        (1, words) if words >= 2 + QUOTE_MASK_WORDS as usize => QuoteSource::Masked,
        (_, 2..) => QuoteSource::Indexed,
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

#[model]
pub fn index_shop_prices(
    quote: &mut ShopQuote,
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

#[model]
pub fn mask_shop_prices(quote: &mut ShopQuote, quotes: ShopQuotes) {
    quotes::index_quote_masks(&quotes, &mut quote);
}

#[calculation]
fn joins(profiles: &Profiles<Reading>, buyer: u32, #[fixed] side: Buyers) -> bool {
    profiles.at(Ref::new(buyer)).kind().is_household() == const { side == Buyers::Shoppers }
}

#[calculation]
fn can_pay(allowance: &Allowance, #[fixed] market: MarketFlag) -> bool {
    let mut able = true;
    if const { Fund::of(market) == Fund::Savings } {
        able = !equal(allowance.spare, zero());
    }
    able
}

#[model]
fn count_savings(
    saver: &mut Saver,
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    means: Means,
    mut control: Control,
    terms: Config<EconomyParameters>,
) {
    if profiles.at(Ref::beside(saver.id())).kind().is_household() {
        let allowance = Allowance::of(
            &config,
            &actors,
            &terms.value,
            &actors.at(Ref::<Actor>::beside(saver.id())),
            &means,
            &mut control.words,
        );
        saver.stocked_bands = allowance.stocked_bands;
        saver.savers = allowance.savers;
        saver.spare = allowance.spare;
        saver.goal = allowance.goal;
    }
}

#[model]
fn set_allowances(basket: &mut Basket, crew: Crew, savers: Savers) {
    let saver = savers.at(Ref::<Saver>::new(crew.nth(basket.id().row())));
    basket.stocked_bands = saver.stocked_bands();
    basket.savers = saver.savers();
    basket.spare = saver.spare();
    basket.goal = saver.goal();
}

#[value]
struct Demand {
    buyers: u32,
    wanted: u64,
    needed: u64,
    cost: u64,
    power: u64,
    fresh: u64,
}

#[calculation]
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

    fn join(&mut self, order: &PurchaseRequest, expected: u64, fresh: Ticks, control: &mut [u32]) {
        let wanted = ticks(whole(order.wanted), 0);
        self.wanted += native(wanted);
        self.needed += native(minimum(order.needed, wanted));
        self.cost = checked_sum(self.cost, max(expected, 1u64), control);
        self.power = checked_sum(self.power, native(order.purchasing_power), control);
        self.fresh = checked_sum(self.fresh, native(fresh), control);
    }

    fn across(&self, group: &Group, #[fixed] precision: Precision, control: &mut [u32]) -> Demand {
        let mut all = Demand::none();
        all.buyers = group.sum(self.buyers);
        match const { precision } {
            Precision::Flagged => {
                all.wanted = group.sum64(self.wanted);
                all.needed = group.sum64(self.needed);
                all.cost = group.checked_sum64(self.cost, control);
                all.power = group.checked_sum64(self.power, control);
                all.fresh = group.checked_sum64(self.fresh, control);
            }
            Precision::Exact => {}
        }
        all
    }

    fn settle(&self, budgets: &Budgets, cell: Ref<Budget>, limit: u32) {
        let mut budget = budgets.claim_at(cell);
        budget.set_wanted(narrowed(self.wanted));
        budget.set_needed(narrowed(self.needed));
        budget.set_cost(narrowed(self.cost));
        budget.set_power(narrowed(self.power));
        budget.set_fresh(narrowed(self.fresh));
        budget.set_limit(limit);
    }
}

#[bundle]
struct Outing {
    config: EconomyConfig,
    profiles: Profiles<Reading>,
    actors: Actors,
    firms: Firms,
    tables: MarketTables,
    places: FirmsByCell,
    quotes: ShopQuotes,
    trays: BidTrays,
    networks: routing::Networks,
    crew: Crew,
    means: Means,
    baskets: Baskets,
    quoting: Quoting,
    terms: Config<EconomyParameters>,
}

#[calculation]
impl Outing {
    fn errand(&self) -> At<Errand> {
        At::<Errand>::new(self.crew.stall.errand)
    }

    fn trader(&self, seat: u32) -> Trader {
        Trader::at(&self.actors, &self.firms, self.crew.nth(seat))
    }

    fn tip(&self, row: u32, group: &Group, control: &mut [u32]) -> Tip {
        let market = Marketplace::new(&self.tables, &self.config, &self.profiles);
        let shops = Shops::new(
            &self.places,
            &self.quotes,
            &self.trays,
            &self.actors,
            &self.firms,
        );
        let asker = Trader::at(&self.actors, &self.firms, self.crew.richest(row));
        Tip::from(
            &HouseholdPurchase::new(&market, &shops, &self.terms.value, &asker),
            const { self.crew.stall.purse },
            const { self.quoting.source },
            group,
            control,
        )
    }

    fn limit(&self, row: u32, tip: &Tip) -> u32 {
        let mut limit = const { LIMITLESS };
        if const {
            self.crew.stall.purse == PurseRule::SetAside
                && Fund::of(self.terms.value.market) == Fund::Savings
        } {
            let good = self.terms.value.traded_good();
            let subject = self.profiles.at(Ref::new(self.crew.leader(row))).sequence();
            let lot = mix(subject ^ mix(self.terms.value.day ^ mix(good)));
            let dearest = tip.price + u32::mul_hi(lot, tip.price >> const { HAGGLING });
            limit = select(tip.good == good && tip.price > 0, dearest, limit);
        }
        limit
    }

    fn order(
        &self,
        row: u32,
        buyer: &Trader,
        tip: &Tip,
        limit: u32,
        allowance: &Allowance,
        control: &mut [u32],
    ) -> PurchaseRequest {
        let market = Marketplace::new(&self.tables, &self.config, &self.profiles);
        let shops = Shops::new(
            &self.places,
            &self.quotes,
            &self.trays,
            &self.actors,
            &self.firms,
        );
        let sources = Sources::new(&market, &shops, &self.networks);
        let mut order = match const { self.crew.stall.side } {
            Buyers::Shoppers => PurchaseRequest::of_household(
                &sources,
                &self.terms.value,
                buyer,
                &self.means,
                tip,
                allowance,
                control,
            ),
            Buyers::Firms => PurchaseRequest::of_firm(
                &sources,
                &self.terms.value,
                buyer,
                const { PurseRule::Shared },
                control,
            ),
        };
        let members = purse_holders(&self.config, buyer, const { self.crew.stall.side });
        let shared = self.crew.members(row) > 1 || members > 1;
        order.limit = limit;
        if const { self.crew.stall.side == Buyers::Shoppers } {
            order.wait_to_restock(&self.means, &buyer.actor);
        }
        if (const { self.crew.stall.side == Buyers::Shoppers }) && order.search && shared {
            order.keep_change(
                &market,
                &self.terms.value,
                &self.means,
                &buyer.actor,
                allowance,
                members,
                control,
            );
        }
        if (const { self.crew.stall.side == Buyers::Shoppers })
            && self.crew.members(row) > 1
            && order.price > 0
        {
            let units = divide(order.purchasing_power, max(order.price, 1));
            order.wanted = minimum(order.wanted, units);
            order.search = order.search && !equal(order.wanted, zero());
        }
        order
    }

    fn book(
        &self,
        demand: &mut Demand,
        basket: &BasketView,
        buyer: &Trader,
        order: &PurchaseRequest,
        control: &mut [u32],
    ) {
        let expected = expected_cost(
            &Marketplace::new(&self.tables, &self.config, &self.profiles),
            buyer,
            &self.terms.value,
            order,
            const { self.crew.stall.side },
            control,
        );
        let fresh = match const { (self.crew.stall.purse, Fund::of(self.terms.value.market)) } {
            (PurseRule::SetAside, Fund::Savings) => order.purchasing_power,
            (PurseRule::SetAside, Fund::Income) => {
                let untouched = basket.untouched(order, self.crew.stall.urgent);
                let mut fresh = untouched;
                if equal(untouched, zero()) {
                    let minimum_food = times32(
                        buyer.actor.nutrition_need().extract(LOW_WORD),
                        self.config.coverage,
                    );
                    fresh = minimum(
                        order.purchasing_power,
                        self.means.stocked_cash(&buyer.actor, minimum_food),
                    );
                }
                fresh
            }
            _ => basket.untouched(order, self.crew.stall.urgent),
        };
        demand.join(order, expected, fresh, control);
    }

    fn enlist(
        &self,
        row: u32,
        tip: &Tip,
        limit: u32,
        group: &Group,
        #[fixed] precision: Precision,
        control: &mut [u32],
    ) -> Demand {
        let mut demand = Demand::none();
        for seat in group.split(self.crew.first(row), self.crew.past(row)) {
            let mut basket = self.baskets.claim_at(Ref::<Basket>::new(seat));
            let allowance = basket.view().allowance();
            if can_pay(&allowance, const { self.terms.value.market })
                && joins(
                    &self.profiles,
                    self.crew.nth(seat),
                    const { self.crew.stall.side },
                )
            {
                let buyer = self.trader(seat);
                let order = self.order(row, &buyer, tip, limit, &allowance, control);
                if order.search {
                    basket.set_wanted(self.errand(), whole(order.wanted));
                    if const { self.terms.value.market == MarketFlag::Household } {
                        basket.set_bread_target(order.restock.target);
                        basket.set_bread_cycle(order.restock.cycle);
                    }
                    if const {
                        matches!(
                            self.terms.value.market,
                            MarketFlag::Consumer(ConsumerMarket::Fuel)
                        )
                    } {
                        if self.terms.value.traded_good() == good_word(Good::Coal) {
                            basket.set_coal_target(order.restock.target);
                        } else {
                            basket.set_wood_target(order.restock.target);
                        }
                    }
                    demand.buyers += 1;
                    match const { precision } {
                        Precision::Flagged => {
                            self.book(&mut demand, &basket.view(), &buyer, &order, control);
                        }
                        Precision::Exact => {}
                    }
                }
            }
        }
        demand
    }
}

#[calculation]
fn sign_up(
    shopper: &mut ShopperRow,
    outing: &Outing,
    budgets: &Budgets,
    numbering: &Numbering,
    group: &Group,
    control: &mut [u32],
) {
    let row = shopper.id().row();
    let tip = outing.tip(row, group, control);
    let limit = outing.limit(row, &tip);
    let demand = outing
        .enlist(
            row,
            &tip,
            limit,
            group,
            const { numbering.precision },
            control,
        )
        .across(group, const { numbering.precision }, control);
    if group.leader() {
        let mut cell = Link::<Budget>::none();
        if demand.buyers > 0 {
            let place = Ref::<Budget>::new(numbering.first + row);
            cell = Link::<Budget>::some(place);
            match const { numbering.precision } {
                Precision::Flagged => demand.settle(budgets, place, limit),
                Precision::Exact => {}
            }
        }
        shopper.cell[outing.errand()] = cell;
    }
}

#[model]
fn find_customers(
    shopper: &mut Shopper,
    outing: Outing,
    budgets: Budgets,
    numbering: Numbering,
    mut control: Control,
) {
    sign_up(
        &mut shopper,
        &outing,
        &budgets,
        &numbering,
        &Group::alone(),
        &mut control.words,
    );
}

#[model]
fn find_crowds(
    shopper: &mut Shopper,
    outing: Outing,
    budgets: Budgets,
    numbering: Numbering,
    group: Group,
    mut control: Control,
) {
    sign_up(
        &mut shopper,
        &outing,
        &budgets,
        &numbering,
        &group,
        &mut control.words,
    );
}

#[model(Listed<Customers>)]
fn assign_budget(
    id: RowId,
    customers: Listed<Customers>,
    shoppers: Shoppers,
    stall: Stall,
    numbering: Numbering,
) {
    if customers.holds(id.row) {
        let row = customers.at(id.row).row;
        let cell = Ref::<Budget>::new(numbering.first + id.row);
        let mut errands = shoppers.claim_at(Ref::<Shopper>::new(row));
        errands.set_cell(At::<Errand>::new(stall.errand), Link::<Budget>::some(cell));
    }
}

#[model(Listed<Customers>)]
fn estimate_costs(
    id: RowId,
    customers: Listed<Customers>,
    outing: Outing,
    budgets: Budgets,
    numbering: Numbering,
    mut control: Control,
) {
    if customers.holds(id.row) {
        let row = customers.at(id.row).row;
        let tip = outing.tip(row, &Group::alone(), &mut control.words);
        let limit = outing.limit(row, &tip);
        let mut demand = Demand::none();
        for seat in outing.crew.first(row)..outing.crew.past(row) {
            let mut basket = outing.baskets.claim_at(Ref::<Basket>::new(seat));
            if basket.wanted(outing.errand()) > 0 {
                let buyer = outing.trader(seat);
                let order = outing.order(
                    row,
                    &buyer,
                    &tip,
                    limit,
                    &basket.view().allowance(),
                    &mut control.words,
                );
                basket.set_wanted(outing.errand(), whole(order.wanted));
                outing.book(
                    &mut demand,
                    &basket.view(),
                    &buyer,
                    &order,
                    &mut control.words,
                );
            }
        }
        let cell = Ref::<Budget>::new(numbering.first + id.row);
        demand.settle(&budgets, cell, limit);
    }
}

#[calculation]
fn purse_holders(config: &EconomyConfig, buyer: &Trader, #[fixed] side: Buyers) -> u32 {
    match const { side } {
        Buyers::Shoppers => max(households::consumers(config, &buyer.actor), 1),
        Buyers::Firms => 1u32,
    }
}

#[calculation]
fn expected_cost(
    market: &Marketplace<'_>,
    buyer: &Trader,
    parameters: &EconomyParameters,
    order: &PurchaseRequest,
    #[fixed] side: Buyers,
    control: &mut [u32],
) -> u64 {
    let quoted = native(times(order.wanted, order.price).record(control));
    let booked = match const { side } {
        Buyers::Shoppers => {
            let opening = market.tables.opening_price(parameters.traded_good() - 1);
            native(times(order.wanted, opening).record(control))
        }
        Buyers::Firms => booked_cost(market, buyer, parameters, order.wanted, control),
    };
    select(order.price > 0, quoted, booked)
}

#[calculation]
fn booked_cost(
    market: &Marketplace<'_>,
    buyer: &Trader,
    parameters: &EconomyParameters,
    wanted: Ticks,
    control: &mut [u32],
) -> u64 {
    let good = parameters.traded_good();
    if (const { parameters.market != MarketFlag::Input(InputMarket::Construction) })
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

#[calculation]
fn fraction(part: u64, whole: u64) -> u64 {
    let shift = select(whole > const { PRECISE }, 20u64, 0u64);
    quotient((part >> shift) * (WHOLE as u64), max(whole >> shift, 1u64))
}

#[calculation]
fn scaled(amount: u64, fraction: u64) -> u64 {
    let whole = WHOLE as u64;
    let units = quotient(amount, whole);
    units * fraction + quotient((amount - units * whole) * fraction, whole)
}

#[calculation]
fn past(errands: &Errands, first: u32) -> u32 {
    let tier = errands.at(Ref::<Errand>::new(first)).tier();
    let mut past = first + 1;
    while past < errands.count() && errands.at(Ref::<Errand>::new(past)).tier() == tier {
        past += 1;
    }
    past
}

#[calculation]
fn need_cost(budget: &BudgetView, #[fixed] budgeting: Budgeting) -> u64 {
    match const { budgeting } {
        Budgeting::ByCost => 0u64,
        Budgeting::NeedsFirst => scaled(
            native(budget.cost),
            fraction(native(budget.needed), native(budget.wanted)),
        ),
    }
}

#[value]
struct Split {
    past: u32,
    fresh: u64,
    needs: u64,
    extras: u64,
    urgent: u64,
}

#[calculation]
impl Split {
    fn of(
        shopper: &ShopperRow,
        errands: &Errands,
        budgets: &Budgets,
        cash: u64,
        first: u32,
        #[fixed] budgeting: Budgeting,
        #[fixed] purse: PurseRule,
        control: &mut [u32],
    ) -> Split {
        let past = past(errands, first);
        let mut income = 0u64;
        let mut savings = 0u64;
        let mut cost = 0u64;
        let mut needs = 0u64;
        for errand in first..past {
            let cell = shopper.cell[At::<Errand>::new(errand)];
            if cell.is_some() {
                let budget = budgets.at(cell.target());
                let fresh = native(budget.fresh());
                let fund = Code::<Fund>::load(errands.at(Ref::<Errand>::new(errand)).fund());
                if (const { purse == PurseRule::SetAside }) && fund.is(Fund::Income) {
                    income = checked_sum(income, fresh, control);
                } else {
                    savings = max(savings, fresh);
                }
                cost = checked_sum(cost, native(budget.cost()), control);
                needs += need_cost(&budget, budgeting);
            }
        }
        let extras = cost - needs;
        let covered = min(cash, needs);
        let spare = min(cash - covered, extras);
        Split {
            past,
            fresh: checked_sum(income, savings, control),
            needs,
            extras,
            urgent: fraction(covered, covered + spare),
        }
    }

    fn share(&self, budget: &BudgetView, #[fixed] budgeting: Budgeting) -> u32 {
        let whole = WHOLE as u64;
        let need = need_cost(budget, budgeting);
        let extra = native(budget.cost) - need;
        let urgent = self.urgent * fraction(need, self.needs);
        quotient(
            urgent + (whole - self.urgent) * fraction(extra, self.extras),
            whole,
        ) as u32
    }
}

#[calculation]
fn settle(
    budgets: &Budgets,
    cell: Ref<Budget>,
    split: &Split,
    cash: u64,
    share: u32,
    control: &mut [u32],
) {
    let budget = budgets.at(cell);
    let reserve = times(budget.cost(), HEADROOM).record(control);
    let spare = native(budget.wanted()) - native(budget.needed());
    let opening = minimum(
        budget.fresh(),
        ratio_fixed(narrowed(split.fresh), share, WHOLE).value,
    );
    let mut settled = budgets.claim_at(cell);
    settled.set_share(share);
    settled.set_opening(opening);
    settled.set_floor(narrowed(cash - native(budget.power())));
    settled.set_reserve(reserve);
    settled.set_gate(min(spare, const { u64::from(u32::MAX) }) as u32);
    settled.set_bought(zero());
    settled.set_paid(zero());
}

#[calculation]
fn largest_budget(shopper: &ShopperRow, errands: &Errands, budgets: &Budgets) -> u64 {
    let mut largest = 0u64;
    for errand in 0..errands.count() {
        let cell = shopper.cell[At::<Errand>::new(errand)];
        if cell.is_some() {
            largest = max(largest, native(budgets.at(cell.target()).power()));
        }
    }
    largest
}

#[calculation]
fn least_price(shopper: &ShopperRow, errands: &Errands, budgets: &Budgets, group: &Group) -> u64 {
    let mut least = const { u32::MAX as u64 };
    for errand in group.split(0u32, errands.count()) {
        let cell = shopper.cell[At::<Errand>::new(errand)];
        if cell.is_some() {
            let budget = budgets.at(cell.target());
            let wanted = max(native(budget.wanted()), 1u64);
            least = min(least, max(quotient(native(budget.cost()), wanted), 1u64));
        }
    }
    group.minimum(least as u32) as u64
}

#[calculation]
fn spendable_cash(
    crew: &Crew,
    actors: &Actors,
    means: &Means,
    row: u32,
    price: u64,
    group: &Group,
    control: &mut [u32],
) -> u64 {
    let mut spendable = 0u64;
    for seat in group.split(crew.first(row), crew.past(row)) {
        let member = actors.at(Ref::<Actor>::new(crew.nth(seat)));
        spendable = checked_sum(spendable, means.look(&member).spendable(price), control);
    }
    group.checked_sum64(spendable, control)
}

#[model]
fn share_budgets(
    mut control: Control,
    shopper: &Shopper,
    errands: Errands,
    budgets: Budgets,
    stall: Stall,
    splitting: Splitting,
) {
    distribute_budget(
        &shopper,
        &errands,
        &budgets,
        0u64,
        const { splitting.budgeting },
        const { stall.purse },
        &mut control.words,
    );
}

#[model]
fn share_purses(
    mut control: Control,
    shopper: &Shopper,
    errands: Errands,
    budgets: Budgets,
    crew: Crew,
    actors: Actors,
    means: Means,
    splitting: Splitting,
    group: Group,
) {
    let price = least_price(&shopper, &errands, &budgets, &group);
    let held = spendable_cash(
        &crew,
        &actors,
        &means,
        shopper.id().row(),
        price,
        &group,
        &mut control.words,
    );
    if group.leader() {
        distribute_budget(
            &shopper,
            &errands,
            &budgets,
            held,
            const { splitting.budgeting },
            const { crew.stall.purse },
            &mut control.words,
        );
    }
}

#[calculation]
fn distribute_budget(
    shopper: &ShopperRow,
    errands: &Errands,
    budgets: &Budgets,
    held: u64,
    #[fixed] budgeting: Budgeting,
    #[fixed] purse: PurseRule,
    control: &mut [u32],
) {
    let cash = largest_budget(shopper, errands, budgets);
    let mut pooled = 0u64;
    let mut first = 0u32;
    while first < errands.count() {
        let mut split = Split::of(
            shopper, errands, budgets, cash, first, budgeting, purse, control,
        );
        if const { purse == PurseRule::SetAside } {
            split.fresh = min(split.fresh, held - min(pooled, held));
        }
        pooled = checked_sum(pooled, split.fresh, control);
        for errand in first..split.past {
            let cell = shopper.cell[At::<Errand>::new(errand)];
            if cell.is_some() {
                let budget = budgets.at(cell.target());
                let share = split.share(&budget, budgeting);
                let whole = match const { purse } {
                    PurseRule::SetAside => native(budget.power()),
                    PurseRule::Shared | PurseRule::Earmarked => max(cash, pooled),
                };
                settle(budgets, cell.target(), &split, whole, share, control);
            }
        }
        first = split.past;
    }
}
