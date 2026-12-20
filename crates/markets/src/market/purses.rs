use super::{
    assignment::Buyers,
    demand::{ConsumerQuotes, PurchaseRequest},
    earmarks,
    search::quotes::{self, QUOTE_MASK_WORDS, QuoteSource, ShopIndex, ShopIndexLaunch},
    stall::{Booth, Stall},
};
use crate::settlement::{INPUT_SLOTS, input_cost_field, input_good_field};
use crate::{configuration::Configuration, *};
use bad_econ_compute::Device;
use bad_econ_core::{
    operator::{Pool, Room, Unspent},
    parameters,
    play::Play,
    system,
    system::{Config, Res, ResMut, RowId},
    table,
    table::{At, ColumnMarker, Extents, Key, KeyCount, Ref, Table},
    world::TableStore,
};
use bad_econ_world::{
    host::{Books, Control, EconomyHost},
    tables::LaterActor,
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
pub struct Budget {
    cost: Indexed<Errand, Ticks>,
    wanted: Indexed<Errand, Ticks>,
    needed: Indexed<Errand, Ticks>,
    power: Indexed<Errand, Ticks>,
    share: Indexed<Errand, u32>,
    floor: Indexed<Errand, Ticks>,
    reserve: Indexed<Errand, Ticks>,
    gate: Indexed<Errand, u32>,
    first_need: u32,
}

#[cube]
pub(super) fn spendable(stall: &Stall, budgets: &Budgets, buyer: u32, power: Ticks) -> Ticks {
    match comptime!(stall.purse) {
        PurseRule::Earmarked => power,
        PurseRule::Shared => {
            let row = Ref::<Budget>::new(buyer - stall.first_buyer);
            let share = budgets.at(row).share(At::<Errand>::new(stall.errand));
            ratio_fixed(power, share, WHOLE).value
        }
    }
}

#[cube]
pub(super) fn opening_budget(stall: &Stall, budget: &BudgetRow) -> Ticks {
    let errand = At::<Errand>::new(stall.errand);
    select(
        budget.first_need() == stall.tier,
        ratio_fixed(budget.power(errand), budget.share(errand), WHOLE).value,
        zero(),
    )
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
struct Splitting {
    #[cube(comptime)]
    budgeting: Budgeting,
}

pub struct Purses {
    budgets: TableStore,
    errands: TableStore,
    shares: CubeTensor,
    floors: CubeTensor,
    reserves: CubeTensor,
    gates: CubeTensor,
    tiers: Vec<u32>,
    unspent: Unspent,
}

impl Purses {
    pub fn new(device: &Device, buyers: BuyerRows, tiers: Vec<u32>, unspent: Unspent) -> Self {
        let budgets = TableStore::unwritten(
            device,
            Arc::new(Budget::schema()),
            &Extents::default().with(ERRANDS, tiers.len() as u32),
            buyers.count,
        );
        Self {
            shares: budgets.column(budget::share::ID),
            floors: budgets.column(budget::floor::ID),
            reserves: budgets.column(budget::reserve::ID),
            gates: budgets.column(budget::gate::ID),
            budgets,
            errands: TableStore::filled::<Errand, ErrandMirror, _>(
                device,
                tiers.iter().copied(),
                |errands, row, tier| errands.set_tier(row, tier),
            ),
            tiers,
            unspent,
        }
    }

    pub fn fill(&self, booths: &[Booth<'_>], budgeting: Budgeting) {
        let source = |booth: &Booth<'_>| price_source(booth.host.config(), booth.parameters.market);
        let (posted, indexed) = booths
            .iter()
            .partition::<Vec<_>, _>(|booth| source(booth) == QuoteSource::FromLedger);
        let quoting = |booth| {
            let source = source(booth);
            booth.day().tune(Quoting { source })
        };
        let days = posted.into_iter().map(quoting).collect::<Vec<_>>();
        Play::together(&days).run_apart(estimate_costs);
        indexed.into_iter().for_each(|booth| {
            let day = quoting(booth);
            let quoted = match source(booth) {
                QuoteSource::FromLedger => &day,
                QuoteSource::Indexed => day.run(index_shop_prices),
                QuoteSource::Masked => day.run(index_shop_prices).run(mask_shop_prices),
            };
            quoted.run(estimate_costs);
        });
        booths.iter().take(1).for_each(|booth| {
            booth.day().tune(Splitting { budgeting }).run(share_purses);
        });
    }

    pub fn tables(&self) -> [TableStore; 2] {
        [self.budgets.clone(), self.errands.clone()]
    }

    pub fn tiers(&self) -> &[u32] {
        &self.tiers
    }

    pub fn pool<'a>(&'a self, room: &'a Room) -> Pool<'a> {
        Pool {
            shares: &self.shares,
            floors: &self.floors,
            buyers: self.budgets.stride,
            room,
            reserves: &self.reserves,
            gates: &self.gates,
            tiers: &self.tiers,
            unspent: self.unspent,
        }
    }
}

fn price_source(config: &Configuration, market: MarketFlag) -> QuoteSource {
    let words = config.actors as usize / BuyerRows::firms(config).count.max(1);
    match (market, config.spatial_side, words) {
        (MarketFlag::Consumer(ConsumerMarket::Fuel | ConsumerMarket::Luxury), 1, words)
            if words >= 2 + QUOTE_MASK_WORDS as usize =>
        {
            QuoteSource::Masked
        }
        (MarketFlag::Consumer(ConsumerMarket::Fuel | ConsumerMarket::Luxury), _, 2..) => {
            QuoteSource::Indexed
        }
        _ => QuoteSource::FromLedger,
    }
}

fn pricing_day<'a>(
    host: &'a EconomyHost<'a>,
    spatial: &'a CubeTensor,
    parameters: EconomyParameters,
) -> Play<'a, EconomyHost<'a>> {
    host.play()
        .supply::<EconomyParameters>(move || parameters.launch())
        .supply::<ShopIndex>(|| ShopIndexLaunch {
            words: spatial.buffer_arg(),
        })
}

pub fn index_prices(host: &EconomyHost<'_>, spatial: &CubeTensor, parameters: &EconomyParameters) {
    pricing_day(host, spatial, *parameters).run(index_shop_prices);
}

pub fn mask_prices(host: &EconomyHost<'_>, spatial: &CubeTensor, parameters: &EconomyParameters) {
    pricing_day(host, spatial, *parameters).run(mask_shop_prices);
}

#[system(over = LaterActor)]
fn index_shop_prices(
    id: RowId,
    books: Books,
    tables: Res<MarketTables>,
    terms: Config<EconomyParameters>,
    mut index: ResMut<ShopIndex>,
) {
    quotes::index_offer_price(
        tables.get(),
        &EconomyView::of(&books),
        &mut index.value.words,
        &terms.value,
        id.row,
    );
}

#[system(over = LaterActor)]
fn mask_shop_prices(
    id: RowId,
    books: Books,
    terms: Config<EconomyParameters>,
    mut index: ResMut<ShopIndex>,
) {
    let firms = SpatialView::single_cell(&index.value.words, &books.config).firm_count();
    quotes::index_quote_masks(
        &mut index.value.words,
        firms,
        comptime!(terms.value.market),
        id.row,
    );
}

#[cube]
fn joins(actors: &ActorTable, buyer: u32, #[comptime] side: Buyers) -> bool {
    actors.kind(buyer).is_household() == comptime!(side == Buyers::Shoppers)
}

#[system(over = Budget)]
fn estimate_costs(
    mut budget: BudgetRow,
    books: Books,
    mut control: Control,
    tables: Res<MarketTables>,
    index: Res<ShopIndex>,
    stall: Stall,
    quoting: Quoting,
    terms: Config<EconomyParameters>,
) {
    let buyer = stall.first_buyer + budget.id().row();
    let errand = At::<Errand>::new(stall.errand);
    let mut wanted = zero();
    let mut needed = zero();
    let mut cost = zero();
    let mut power = zero();
    if joins(&books.actors, buyer, comptime!(stall.side)) {
        let mut economy = EconomyView::of(&books);
        let order = PurchaseRequest::with_quotes(
            tables.get(),
            &mut economy,
            &index.get().words,
            &mut control.words,
            &terms.value,
            buyer,
            comptime!(ConsumerQuotes {
                source: quoting.source,
                purse: PurseRule::Shared,
            }),
        );
        wanted = order.wanted;
        needed = minimum(order.needed, order.wanted);
        if order.search {
            let expected = expected_cost(
                tables.get(),
                &economy,
                &mut control.words,
                &terms.value,
                buyer,
                &order,
            );
            cost = wide(max(expected, 1u64));
            power = order.purchasing_power;
        }
    }
    budget.set_wanted(errand, wanted);
    budget.set_needed(errand, needed);
    budget.set_cost(errand, cost);
    budget.set_power(errand, power);
}

#[cube]
fn expected_cost(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    control: &mut [u32],
    parameters: &EconomyParameters,
    buyer: u32,
    order: &PurchaseRequest,
) -> u64 {
    let quoted = native(times(order.wanted, order.price).record(control));
    let booked = booked_cost(tables, economy, control, parameters, buyer, order.wanted);
    select(order.price > 0, quoted, booked)
}

#[cube]
fn booked_cost(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    control: &mut [u32],
    parameters: &EconomyParameters,
    buyer: u32,
    wanted: Ticks,
) -> u64 {
    let good = parameters.traded_good();
    if comptime!(parameters.market != MarketFlag::Input(InputMarket::Construction))
        && pricing::merchant(&economy.ledger, buyer)
    {
        earmarks::restocking_cost(
            tables,
            economy,
            control,
            buyer,
            good,
            wanted,
            earmarks::restocking_visits(parameters),
        )
    } else {
        let ledger = &economy.ledger;
        let mut cost = tables.opening_price(good - 1);
        for slot in 0..INPUT_SLOTS {
            let booked = ledger.number_at(input_cost_field(ledger.config, slot), buyer);
            if booked > 0 && ledger.number_at(input_good_field(ledger.config, slot), buyer) == good
            {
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
fn wide(amount: u64) -> Ticks {
    ticks(u32::cast_from(amount), u32::cast_from(amount >> 32u64))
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
fn cash(budget: &BudgetRow, errands: u32) -> u64 {
    let mut cash = 0u64;
    for errand in 0..errands {
        cash = max(cash, native(budget.power(At::<Errand>::new(errand))));
    }
    cash
}

#[cube]
fn first_need(budget: &BudgetRow, errands: &Errands) -> u32 {
    let mut need = no_actor();
    for errand in 0..errands.count() {
        if !equal(budget.cost(At::<Errand>::new(errand)), zero()) {
            need = min(need, errands.at(Ref::<Errand>::new(errand)).tier());
        }
    }
    need
}

#[cube]
fn need_cost(budget: &BudgetRow, errand: At<Errand>, #[comptime] budgeting: Budgeting) -> u64 {
    match comptime!(budgeting) {
        Budgeting::ByCost => 0u64,
        Budgeting::NeedsFirst => scaled(
            native(budget.cost(errand)),
            fraction(native(budget.needed(errand)), native(budget.wanted(errand))),
        ),
    }
}

#[cube]
fn split(
    budget: &mut BudgetRow,
    cash: u64,
    first: u32,
    past: u32,
    #[comptime] budgeting: Budgeting,
) {
    let mut cost = 0u64;
    let mut needs = 0u64;
    for errand in first..past {
        let errand = At::<Errand>::new(errand);
        cost += native(budget.cost(errand));
        needs += need_cost(&*budget, errand, budgeting);
    }
    let extras = cost - needs;
    let covered = min(cash, needs);
    let spare = min(cash - covered, extras);
    let urgent = fraction(covered, covered + spare);
    let whole = u64::cast_from(WHOLE);
    for errand in first..past {
        let errand = At::<Errand>::new(errand);
        let need = need_cost(&*budget, errand, budgeting);
        let extra = native(budget.cost(errand)) - need;
        let share =
            (urgent * fraction(need, needs) + (whole - urgent) * fraction(extra, extras)) / whole;
        budget.set_share(errand, u32::cast_from(share));
    }
}

#[cube]
fn bound(budget: &mut BudgetRow, cash: u64, errand: At<Errand>) {
    let floor = cash - native(budget.power(errand));
    let reserve = native(budget.cost(errand)) * HEADROOM;
    let spare = native(budget.wanted(errand)) - native(budget.needed(errand));
    budget.set_floor(errand, wide(floor));
    budget.set_reserve(errand, wide(reserve));
    budget.set_gate(
        errand,
        u32::cast_from(min(spare, comptime!(u64::from(u32::MAX)))),
    );
}

#[system(over = Budget)]
fn share_purses(mut budget: BudgetRow, errands: Errands, splitting: Splitting) {
    let cash = cash(&budget, errands.count());
    budget.set_first_need(first_need(&budget, &errands));
    for errand in 0..errands.count() {
        bound(&mut budget, cash, At::<Errand>::new(errand));
    }
    let mut first = 0u32;
    while first < errands.count() {
        let past = past(&errands, first);
        split(
            &mut budget,
            cash,
            first,
            past,
            comptime!(splitting.budgeting),
        );
        first = past;
    }
}
