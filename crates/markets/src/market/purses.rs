use super::{
    alarms::Alarms,
    demand::{ConsumerQuotes, PurchaseRequest},
    earmarks,
    search::quotes::{self, QUOTE_BLOCK, QUOTE_MASK_WORDS, QuoteSource},
};
use crate::settlement::{INPUT_SLOTS, input_cost_field, input_good_field};
use crate::{configuration::Configuration, *};
use bad_econ_compute::system::FrameArg;
use bad_econ_compute::system::{Chain, Instance};
use bad_econ_compute::{gpu::tensor::word_slice, system::Tiling};
use bad_econ_core::{
    operator::{Pool, Room, Unspent},
    system,
    system::Config,
};
use bad_econ_world::{
    host::{Books, EconomyHost},
    tables::{actor, firm},
};
use burn_wgpu::CubeTensor;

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

#[derive(CubeType, CubeLaunch, FrameArg)]
pub struct Purse {
    #[cube(comptime)]
    rule: PurseRule,
    shares: Words,
    first_needs: Words,
    first_share: u32,
    first_buyer: u32,
    tier: u32,
}

#[cube]
impl Purse {
    pub fn spendable(&self, buyer: u32, power: Ticks) -> Ticks {
        match comptime!(self.rule) {
            PurseRule::Earmarked => power,
            PurseRule::Shared => {
                ratio_fixed(
                    power,
                    self.shares.get(self.first_share + buyer - self.first_buyer),
                    WHOLE,
                )
                .value
            }
        }
    }

    pub fn opening(&self, buyer: u32, power: Ticks) -> Ticks {
        select(
            self.first_needs.get(buyer - self.first_buyer) == self.tier,
            self.spendable(buyer, power),
            zero(),
        )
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
            count: config.first_firm as usize,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum Estimate {
    Cost = 0,
    Wanted = 2,
    Power = 4,
    Needed = 6,
    End = 8,
}

#[derive(CubeType, CubeLaunch, FrameArg)]
pub struct Estimates {
    words: Words,
    buyers: u32,
}

#[cube]
impl Estimates {
    fn at(&self, market: u32, row: u32, #[comptime] estimate: Estimate) -> u32 {
        (market * comptime!(Estimate::End as u32) + comptime!(estimate as u32)) * self.buyers
            + row * comptime!(TICK_WORDS as u32)
    }

    fn store(&mut self, row: u32, order: &PurchaseRequest, cost: u64) {
        let cost_at = self.at(0u32, row, comptime!(Estimate::Cost));
        let wanted_at = self.at(0u32, row, comptime!(Estimate::Wanted));
        let power_at = self.at(0u32, row, comptime!(Estimate::Power));
        let needed_at = self.at(0u32, row, comptime!(Estimate::Needed));
        self.words.set_amount(
            cost_at,
            ticks(u32::cast_from(cost), u32::cast_from(cost >> 32u64)),
        );
        self.words.set_amount(wanted_at, order.wanted);
        self.words
            .set_amount(needed_at, minimum(order.needed, order.wanted));
        self.words.set_amount(
            power_at,
            select(order.search, order.purchasing_power, zero()),
        );
    }

    fn cost(&self, market: u32, row: u32) -> u64 {
        native(
            self.words
                .amount(self.at(market, row, comptime!(Estimate::Cost))),
        )
    }

    pub fn wanted(&self, row: u32) -> Ticks {
        self.words
            .amount(self.at(0u32, row, comptime!(Estimate::Wanted)))
    }

    pub fn power(&self, row: u32) -> Ticks {
        self.power_of(0u32, row)
    }

    fn wanted_of(&self, market: u32, row: u32) -> Ticks {
        self.words
            .amount(self.at(market, row, comptime!(Estimate::Wanted)))
    }

    fn needed_of(&self, market: u32, row: u32) -> Ticks {
        self.words
            .amount(self.at(market, row, comptime!(Estimate::Needed)))
    }

    fn power_of(&self, market: u32, row: u32) -> Ticks {
        self.words
            .amount(self.at(market, row, comptime!(Estimate::Power)))
    }
}

#[derive(Clone)]
pub struct Budgeted {
    pub parameters: EconomyParameters,
    pub tier: u32,
}

pub struct Purses {
    estimates: CubeTensor,
    shares: CubeTensor,
    floors: CubeTensor,
    reserves: CubeTensor,
    gates: CubeTensor,
    first_needs: CubeTensor,
    tiers: Vec<u32>,
    buyers: BuyerRows,
    rule: PurseRule,
    unspent: Unspent,
}

impl Purses {
    pub fn earmarked(host: &EconomyHost<'_>) -> Self {
        Self {
            estimates: host.device().empty(1),
            shares: host.device().empty(1),
            floors: host.device().empty(1),
            reserves: host.device().empty(1),
            gates: host.device().empty(1),
            first_needs: host.device().empty(1),
            tiers: Vec::new(),
            buyers: BuyerRows { first: 0, count: 0 },
            rule: PurseRule::Earmarked,
            unspent: Unspent::Kept,
        }
    }

    pub fn shared(
        host: &EconomyHost<'_>,
        spatial: &CubeTensor,
        buyers: BuyerRows,
        markets: &[Budgeted],
        alarms: &Alarms,
        unspent: Unspent,
        budgeting: Budgeting,
    ) -> Self {
        let device = host.device();
        let estimates = device.empty(markets.len() * buyers.count * Estimate::End as usize);
        let shares = device.empty(markets.len() * buyers.count);
        let [floors, reserves] =
            [(); 2].map(|()| device.empty(markets.len() * buyers.count * TICK_WORDS));
        let gates = device.empty(markets.len() * buyers.count);
        let first_needs = device.empty(buyers.count);
        let tiers = markets.iter().map(|market| market.tier).collect::<Vec<_>>();
        let estimating = |stand: usize, quotes: QuoteSource| {
            Instance::of::<CostInput>(
                buyers.count,
                CostInputLaunch {
                    tables: host.config().tables(),
                    spatial: spatial.buffer_arg(),
                    estimates: estimates_of(&estimates, buyers, stand),
                    alarm: alarms.of(stand).buffer_arg(),
                    first_buyer: buyers.first as u32,
                    parameters: markets[stand].parameters.launch(),
                    quotes,
                },
            )
        };
        let source = |stand: usize| price_source(host.config(), markets[stand].parameters.market);
        let (posted, indexed) = (0..markets.len())
            .partition::<Vec<_>, _>(|&stand| source(stand) == QuoteSource::FromLedger);
        let estimated = Chain::on(host).items(estimate_costs);
        estimated.launch(
            posted
                .into_iter()
                .map(|stand| estimating(stand, QuoteSource::FromLedger)),
        );
        indexed.into_iter().for_each(|stand| {
            let parameters = &markets[stand].parameters;
            let quotes = source(stand);
            index_prices(host, spatial, parameters);
            if quotes == QuoteSource::Masked {
                mask_prices(host, spatial, parameters);
            }
            estimated.launch([estimating(stand, quotes)]);
        });
        host.dispatch::<_, ShareInput>(share_purses, Tiling::items(buyers.count), |_| {
            ShareInputLaunch {
                estimates: EstimatesLaunch {
                    words: estimates.buffer_arg(),
                    buyers: buyers.count as u32,
                },
                shares: shares.buffer_arg(),
                floors: floors.buffer_arg(),
                reserves: reserves.buffer_arg(),
                gates: gates.buffer_arg(),
                first_needs: first_needs.buffer_arg(),
                tiers: device.tensor(&tiers).buffer_arg(),
                markets: markets.len() as u32,
                budgeting,
            }
        });
        Self {
            estimates,
            shares,
            floors,
            reserves,
            gates,
            first_needs,
            tiers,
            buyers,
            rule: PurseRule::Shared,
            unspent,
        }
    }

    pub fn rule(&self) -> PurseRule {
        self.rule
    }

    pub fn estimates(&self, market: usize) -> EstimatesLaunch {
        estimates_of(&self.estimates, self.buyers, market)
    }

    pub fn tiers(&self) -> &[u32] {
        &self.tiers
    }

    pub fn pool<'a>(&'a self, room: &'a Room) -> Pool<'a> {
        Pool {
            shares: &self.shares,
            floors: &self.floors,
            buyers: self.buyers.count,
            room,
            reserves: &self.reserves,
            gates: &self.gates,
            tiers: &self.tiers,
            unspent: self.unspent,
        }
    }

    pub fn purse(&self, market: usize) -> PurseLaunch {
        PurseLaunch {
            rule: self.rule,
            shares: self.shares.buffer_arg(),
            first_needs: self.first_needs.buffer_arg(),
            first_share: (market * self.buyers.count) as u32,
            first_buyer: self.buyers.first as u32,
            tier: self.tiers.get(market).copied().unwrap_or(0),
        }
    }
}

fn estimates_of(estimates: &CubeTensor, buyers: BuyerRows, market: usize) -> EstimatesLaunch {
    let words = buyers.count * Estimate::End as usize;
    EstimatesLaunch {
        words: word_slice(estimates, market * words, words).buffer_arg(),
        buyers: buyers.count as u32,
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

pub fn index_prices(host: &EconomyHost<'_>, spatial: &CubeTensor, parameters: &EconomyParameters) {
    let device = host.device();
    let firms = BuyerRows::firms(host.config()).count;
    host.dispatch::<_, PriceInput>(
        index_luxury_prices,
        Tiling::items(firms.div_ceil(QUOTE_BLOCK as usize) * device.workgroup() as usize),
        |_| PriceInputLaunch {
            tables: host.config().tables(),
            spatial: spatial.buffer_arg(),
            parameters: parameters.launch(),
        },
    );
}

pub fn mask_prices(host: &EconomyHost<'_>, spatial: &CubeTensor, parameters: &EconomyParameters) {
    host.dispatch::<_, PriceInput>(
        mask_shop_prices,
        Tiling::items(BuyerRows::firms(host.config()).count),
        |_| PriceInputLaunch {
            tables: host.config().tables(),
            spatial: spatial.buffer_arg(),
            parameters: parameters.launch(),
        },
    );
}

#[derive(CubeType, CubeLaunch)]
struct PriceInput {
    tables: MarketTables,
    spatial: Words,
    parameters: EconomyParameters,
}

#[system(threads)]
#[access(reads(
    Actor::batch_crew,
    Actor::basic_output_ticks,
    Firm::brokerage,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::food_need,
    Actor::grain_quote,
    Actor::grain_reserve,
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
fn index_luxury_prices(mut books: Books, mut input: Config<PriceInput>, members: Members) {
    input.value.parameters.refresh(&mut books.config);
    quotes::index_offer_prices(
        &input.value.tables,
        &EconomyView::of(&books),
        &mut input.value.spatial,
        &input.value.parameters,
        &members,
    );
}

#[system(threads)]
fn mask_shop_prices(books: Books, mut input: Config<PriceInput>, members: Members) {
    let firms = SpatialView::single_cell(&input.value.spatial, &books.config).firm_count();
    quotes::index_quote_masks(
        &mut input.value.spatial,
        firms,
        comptime!(input.value.parameters.market),
        &members,
    );
}

#[derive(CubeType, CubeLaunch, FrameArg)]
struct CostInput {
    tables: MarketTables,
    spatial: Words,
    estimates: Estimates,
    alarm: Box<[u32]>,
    first_buyer: u32,
    parameters: EconomyParameters,
    #[cube(comptime)]
    quotes: QuoteSource,
}

#[system(threads)]
#[access(reads(
    Actor::batch_crew,
    Actor::opening_minutes,
    Actor::premises_rent,
    Actor::storage_space,
    Actor::installed_tools,
    Actor::plant_method,
    Actor::pending_capacity,
    Actor::reserved_plots,
    Actor::active_method,
    Actor::baking_remainder,
    Actor::basic_labor_minutes,
    Actor::basic_output_ticks,
    Firm::brokerage,
    Actor::cartage_payable,
    Actor::cash,
    Actor::construction_remaining,
    Actor::requested_work,
    Actor::crop_work,
    Actor::demand,
    Actor::enterprise_model,
    Actor::enterprise_status,
    Actor::farm_hectares,
    Actor::first_input,
    Actor::first_input_cost,
    Actor::food_need,
    Actor::food_price,
    Actor::goods_transit,
    Actor::grain_quote,
    Actor::grain_reserve,
    Actor::grain_sales,
    Actor::heating_need,
    Actor::hours,
    Actor::household_budget,
    Actor::housing_available,
    Actor::income_forecast,
    Actor::first_input_ticks,
    Actor::second_input_ticks,
    Actor::inventory,
    Actor::labor_minutes,
    Actor::land_plots,
    Actor::landlord,
    Actor::living_members,
    Actor::maintenance_days,
    Actor::maintenance_work,
    Actor::mill_steam_access,
    Actor::nutrition_need,
    Actor::occupied_plots,
    Actor::output_ticks,
    Actor::pipeline,
    Actor::plan,
    Actor::price,
    Actor::project_status,
    Actor::purchased,
    Actor::rail_built,
    Actor::rail_ledger,
    Actor::rent_arrears,
    Actor::replacement_cost,
    Firm::retail_cost,
    Firm::retail_demand,
    Firm::retail_earmarked,
    Actor::retail_margin,
    Actor::retail_open,
    Firm::retail_position,
    Firm::retail_quote,
    Firm::retail_rival,
    Actor::sales,
    Actor::second_input,
    Actor::second_input_cost,
    Actor::slots,
    Actor::stock_coverage,
    Actor::wage,
    Actor::workers_per_plot
))]
fn estimate_costs(mut books: Books, mut input: Config<CostInput>, members: Members) {
    input.value.parameters.refresh(&mut books.config);
    let row = members.item;
    if row < input.value.estimates.buyers {
        let buyer = input.value.first_buyer + row;
        let mut economy = EconomyView::of(&books);
        let order = PurchaseRequest::with_quotes(
            &input.value.tables,
            &mut economy,
            &input.value.spatial,
            &mut input.value.alarm,
            &input.value.parameters,
            buyer,
            comptime!(ConsumerQuotes {
                source: input.value.quotes,
                purse: PurseRule::Shared,
            }),
        );
        let mut cost = 0u64;
        if order.search {
            cost = max(
                expected_cost(
                    &input.value.tables,
                    &economy,
                    &mut input.value.alarm,
                    &input.value.parameters,
                    buyer,
                    &order,
                ),
                1u64,
            );
        }
        input.value.estimates.store(row, &order, cost);
    }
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

#[derive(CubeType, CubeLaunch)]
struct ShareInput {
    estimates: Estimates,
    shares: Words,
    floors: Words,
    reserves: Words,
    gates: Words,
    first_needs: Words,
    tiers: Words,
    markets: u32,
    #[cube(comptime)]
    budgeting: Budgeting,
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
impl ShareInput {
    fn past(&self, first: u32) -> u32 {
        let mut past = first + 1;
        while past < self.markets && self.tiers.get(past) == self.tiers.get(first) {
            past += 1;
        }
        past
    }

    fn cash(&self, row: u32) -> u64 {
        let mut cash = 0u64;
        for market in 0..self.markets {
            cash = max(cash, native(self.estimates.power_of(market, row)));
        }
        cash
    }

    fn first_need(&self, row: u32) -> u32 {
        let mut need = no_actor();
        for market in 0..self.markets {
            if self.estimates.cost(market, row) > 0u64 {
                need = min(need, self.tiers.get(market));
            }
        }
        need
    }

    fn need_cost(&self, market: u32, row: u32) -> u64 {
        match comptime!(self.budgeting) {
            Budgeting::ByCost => 0u64,
            Budgeting::NeedsFirst => scaled(
                self.estimates.cost(market, row),
                fraction(
                    native(self.estimates.needed_of(market, row)),
                    native(self.estimates.wanted_of(market, row)),
                ),
            ),
        }
    }

    fn split(&mut self, row: u32, cash: u64, first: u32, past: u32) {
        let mut cost = 0u64;
        let mut needs = 0u64;
        for market in first..past {
            cost += self.estimates.cost(market, row);
            needs += self.need_cost(market, row);
        }
        let extras = cost - needs;
        let covered = min(cash, needs);
        let spare = min(cash - covered, extras);
        let urgent = fraction(covered, covered + spare);
        let whole = u64::cast_from(WHOLE);
        for market in first..past {
            let need = self.need_cost(market, row);
            let extra = self.estimates.cost(market, row) - need;
            let share = (urgent * fraction(need, needs)
                + (whole - urgent) * fraction(extra, extras))
                / whole;
            self.shares
                .set(market * self.estimates.buyers + row, u32::cast_from(share));
        }
    }

    fn bound(&mut self, row: u32, cash: u64) {
        for market in 0..self.markets {
            let at = (market * self.estimates.buyers + row) * comptime!(TICK_WORDS as u32);
            let floor = cash - native(self.estimates.power_of(market, row));
            let reserve = self.estimates.cost(market, row) * HEADROOM;
            self.floors.set_amount(
                at,
                ticks(u32::cast_from(floor), u32::cast_from(floor >> 32u64)),
            );
            self.reserves.set_amount(
                at,
                ticks(u32::cast_from(reserve), u32::cast_from(reserve >> 32u64)),
            );
            let spare = native(self.estimates.wanted_of(market, row))
                - native(self.estimates.needed_of(market, row));
            self.gates.set(
                market * self.estimates.buyers + row,
                u32::cast_from(min(spare, comptime!(u64::from(u32::MAX)))),
            );
        }
    }
}

#[system(threads)]
fn share_purses(mut input: Config<ShareInput>, members: Members) {
    let row = members.item;
    if row < input.value.estimates.buyers {
        let cash = input.value.cash(row);
        let need = input.value.first_need(row);
        input.value.bound(row, cash);
        input.value.first_needs.set(row, need);
        let mut first = 0u32;
        while first < input.value.markets {
            let past = input.value.past(first);
            input.value.split(row, cash, first, past);
            first = past;
        }
    }
}
