use crate::market::{
    patronage::{Patronage, Visits},
    search::quotes::{QuoteSamples, QuoteSource, Shops},
};
use bad_econ_core::{
    system::Group,
    table::{At, ColumnMarker, Pick, Reading},
};

use crate::*;
use bad_econ_compute::storage::codes::code_word;
use bad_econ_domain::{
    Economy, calendar::DAYS_PER_YEAR, codes::word_codes, enterprise::EnterpriseState,
};
use bad_econ_world::{
    business::{self, PriceQuote},
    columns::{INPUT_SLOTS, TradeCells},
    stock::{each_good, stock_with_transit},
    tables::{ActorRow, ActorView, InputCosts, InputTicks, Inputs, actor},
};
use eligibility::{Marketplace, Trader};

word_codes! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum InventoryPolicy {
        Producer = 0 => PRODUCER_WORD,
        Distributor = 1 => DISTRIBUTOR_WORD,
        Seasonal = 2,
    }
}

word_codes! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum QuoteRule {
        Market = 0,
        DiscountToCost = 1 => DISCOUNT_TO_COST_WORD,
        CostPlusMargin = 2 => COST_PLUS_MARGIN_WORD,
        Scarcity = 3,
    }
}

word_codes! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum FinishedStockPolicy {
        Market = 0,
        FirstOffer = 1 => FIRST_OFFER_WORD,
        Clearance = 2 => CLEARANCE_WORD,
    }
}

#[derive(CubeType)]
pub struct ProductOrders {
    pub good: u32,
    pub requested: Ticks,
    pub unfilled: Ticks,
}

#[cube]
impl ProductOrders {
    pub fn of(config: &EconomyConfig, trader: &Trader, good: u32, control: &mut [u32]) -> Self {
        let firm = &trader.actor;
        let mut unfilled = firm.unfilled();
        let mut requested = plus(firm.sales(), unfilled).record(control);
        if business::merchant(firm) {
            let ordered = trader.retail.retail_orders(each_good(good));
            unfilled = firm.primary_retail_unfilled();
            let stock = firm.inventory(each_good(good));
            requested = sensed_demand(config, ordered, positive(ordered, unfilled), stock, control);
        } else if good == good_word(Good::Wood) {
            let stock = firm.inventory(each_good(good));
            requested = sensed_demand(config, requested, firm.sales(), stock, control);
        }
        ProductOrders {
            good,
            requested,
            unfilled,
        }
    }
}

#[cube]
pub fn sensed_demand(
    config: &EconomyConfig,
    ordered: Ticks,
    sold: Ticks,
    stock: Ticks,
    control: &mut [u32],
) -> Ticks {
    let missed = positive(ordered, sold);
    let missed_daily =
        CheckedTicks::ceiling_ratio(missed, 1, config.coverage + config.ring).record(control);
    select(
        lt(stock, missed),
        plus(sold, missed_daily).record(control),
        ordered,
    )
}

#[cube]
pub(super) fn secondary_coverage(config: &EconomyConfig, firm: &ActorView) -> u32 {
    min(config.coverage, firm.stock_coverage().extract(LOW_WORD))
}

#[derive(CubeType)]
pub(crate) struct MerchantCoverage {
    primary: u32,
    secondary: u32,
    harvest: u32,
    delivery: u32,
}

#[cube]
impl MerchantCoverage {
    pub fn new(config: &EconomyConfig, firm: &ActorView, day: u32) -> Self {
        let reserve = firm.stock_coverage().extract(LOW_WORD);
        let harvest = if reserve > 1 && business::distributor(firm) {
            let date = day % comptime!(DAYS_PER_YEAR);
            min(
                reserve,
                config
                    .market
                    .at(Ref::new(
                        comptime!(configuration::HARVEST_CALENDAR_START as u32) + date,
                    ))
                    .value(),
            )
        } else {
            0u32
        };
        MerchantCoverage {
            primary: reserve,
            secondary: secondary_coverage(config, firm),
            harvest,
            delivery: config.ring,
        }
    }

    fn days(&self, good: u32, ordinary: u32) -> u32 {
        select(
            farming::harvested(good) && self.harvest > 0,
            self.harvest,
            ordinary,
        ) + self.delivery
    }

    pub fn secondary_days(&self, good: u32) -> u32 {
        self.days(good, self.secondary)
    }

    pub fn season(&self, good: u32) -> u32 {
        select(
            farming::harvested(good) && self.harvest > 0,
            self.harvest,
            0u32,
        )
    }
}

#[cube]
pub fn pressure_multiplier(
    tables: &MarketTables,
    unfilled: Ticks,
    excess: Ticks,
    demand: Ticks,
    response: u32,
) -> u32 {
    let raise = !lt(unfilled, excess);
    let magnitude = select(raise, minus(unfilled, excess), minus(excess, unfilled));
    let scaled = fraction_index(magnitude, maximum(demand, ticks(1, 0))) * response / POLICY_SCALE;
    tables.multiplier(select(
        raise,
        PRICE_INDEX_LIMIT + scaled,
        PRICE_INDEX_LIMIT - scaled,
    ))
}

#[cube]
fn packet_cost(config: &EconomyConfig, firm: &ActorView, good: u32, control: &mut [u32]) -> Ticks {
    let payroll = business::batch_payroll(firm);
    let mut cost = select(
        farming::is_farm(firm, good) && config.home.seasonal(),
        divide(
            times(payroll, farming::CropCalendar::new(config).paid_days(good)).record(control),
            365,
        ),
        payroll,
    );
    for input in 0..INPUT_SLOTS {
        if firm.inputs(At::<Inputs>::new(input)).extract(LOW_WORD) > 0 {
            cost = plus(
                cost,
                times32(
                    firm.input_ticks(At::<InputTicks>::new(input))
                        .extract(LOW_WORD),
                    firm.input_costs(At::<InputCosts>::new(input))
                        .extract(LOW_WORD),
                ),
            )
            .record(control);
        }
    }
    if business::merchant(firm) {
        cost = plus(
            cost,
            times32(
                firm.output_ticks().extract(LOW_WORD),
                firm.replacement_cost().extract(LOW_WORD),
            ),
        )
        .record(control);
    }
    cost
}

#[cube]
pub(crate) fn covers_batch(
    config: &EconomyConfig,
    firm: &ActorView,
    good: u32,
    control: &mut [u32],
) -> bool {
    let revenue = times32(
        firm.price().extract(LOW_WORD),
        firm.output_ticks().extract(LOW_WORD),
    );
    !lt(revenue, packet_cost(config, firm, good, control))
}

#[cube]
fn quote_rule(firm: &ActorView, orders: &ProductOrders, excess: Ticks) -> Code<QuoteRule> {
    let rule = if equal(excess, zero()) {
        let fulfilled = equal(orders.unfilled, zero())
            && (orders.good <= good_word(Good::Bread) || equal(orders.requested, zero()));
        select(
            fulfilled,
            code_word::<QuoteRule>(QuoteRule::CostPlusMargin),
            code_word::<QuoteRule>(QuoteRule::Scarcity),
        )
    } else {
        let dealer = business::merchant(firm);
        let stale_retail = dealer
            && equal(orders.requested, zero())
            && lt(firm.demand(), firm.basic_output_ticks());
        let operating = (firm.first_input().extract(LOW_WORD) > 0 || dealer)
            && !stale_retail
            && eligibility::operating(firm);
        select(
            operating,
            code_word::<QuoteRule>(QuoteRule::DiscountToCost),
            code_word::<QuoteRule>(QuoteRule::Market),
        )
    };
    Code::<QuoteRule>::load(rule)
}

#[cube]
fn price_response(
    config: &EconomyConfig,
    firm: &ActorView,
    orders: &ProductOrders,
    excess: Ticks,
    inventory_response: u32,
    control: &mut [u32],
) -> u32 {
    let mut response = inventory_response;
    let repricing = quote_rule(firm, orders, excess);
    if comptime!(config.economy == Economy::Industrial)
        && comptime!(config.home_production == HomeProduction::Available)
        && config.price_response > 0
        && repricing.is_not(QuoteRule::Market)
    {
        let cost = packet_cost(config, firm, orders.good, control);
        let labor = business::batch_payroll(firm);
        let margin_base = select(
            orders.good <= good_word(Good::Bread)
                && (firm.first_input().extract(LOW_WORD) > 0 || business::merchant(firm)),
            labor,
            cost,
        );
        let target = select(
            repricing.is(QuoteRule::DiscountToCost),
            cost,
            plus(cost, divide(margin_base, 4)).record(control),
        );
        let output = max(firm.output_ticks().extract(LOW_WORD), 1);
        let quote = minimum(
            divide_up(target, output, control),
            ticks(comptime!(PRICE_LIMIT), 0),
        );
        let price = max(firm.price().extract(LOW_WORD), 1);
        let next = plus(
            times32(price, POLICY_SCALE - config.price_response),
            times(quote, config.price_response).record(control),
        )
        .record(control);
        let correction = minimum(
            divide(
                times(next, PRICE_SCALE / POLICY_SCALE).record(control),
                price,
            ),
            ticks(u32::MAX, 0),
        )
        .extract(LOW_WORD);
        response = match repricing.bits() {
            QuoteRule::DISCOUNT_TO_COST_WORD => max(
                inventory_response,
                select(
                    equal(orders.requested, zero()),
                    min(correction, PRICE_SCALE),
                    correction,
                ),
            ),
            QuoteRule::COST_PLUS_MARGIN_WORD => correction,
            _ => max(inventory_response, correction),
        };
    }
    response
}

#[cube]
fn finished_stock_policy(
    config: &EconomyConfig,
    firm: &ActorView,
    firms: u32,
    orders: &ProductOrders,
) -> Code<FinishedStockPolicy> {
    let stock = firm.inventory(each_good(orders.good));
    let policy = if comptime!(config.economy == Economy::Industrial)
        && firm.first_input().extract(LOW_WORD) > 0
        && !equal(stock, zero())
        && equal(orders.requested, zero())
        && lt(
            firm.demand(),
            times32(firm.output_ticks().extract(LOW_WORD), firms),
        ) {
        select(
            equal(stock, firm.finished_today()),
            code_word::<FinishedStockPolicy>(FinishedStockPolicy::FirstOffer),
            code_word::<FinishedStockPolicy>(FinishedStockPolicy::Clearance),
        )
    } else {
        code_word::<FinishedStockPolicy>(FinishedStockPolicy::Market)
    };
    Code::<FinishedStockPolicy>::load(policy)
}

#[derive(CubeType)]
pub struct Balance {
    pub excess: Ticks,
    pub shortage: Ticks,
    pub demand: Ticks,
}

#[cube]
fn output_response(
    tables: &MarketTables,
    config: &EconomyConfig,
    firm: &ActorView,
    firms: u32,
    orders: &ProductOrders,
    balance: &Balance,
    control: &mut [u32],
) -> u32 {
    let inventory_response = pressure_multiplier(
        tables,
        maximum(orders.unfilled, balance.shortage),
        balance.excess,
        balance.demand,
        config.price_response,
    );
    match finished_stock_policy(config, firm, firms, orders).bits() {
        FinishedStockPolicy::FIRST_OFFER_WORD => u32::new(comptime!(i64::from(PRICE_SCALE))),
        FinishedStockPolicy::CLEARANCE_WORD => {
            PRICE_SCALE
                - (PRICE_SCALE - tables.multiplier(0u32)) * config.price_response / POLICY_SCALE
        }
        _ => price_response(
            config,
            firm,
            orders,
            balance.excess,
            inventory_response,
            control,
        ),
    }
}

#[cube]
pub fn reprice_output(
    tables: &MarketTables,
    config: &EconomyConfig,
    firm: &mut ActorRow,
    orders: &ProductOrders,
    balance: &Balance,
    patronage: &Patronage,
    control: &mut [u32],
) {
    let mut total = 0u64;
    for kind in 0..comptime!(Visits::KINDS) {
        let visits = Code::<Visits>::load(kind);
        let firms = patronage.count(visits);
        if firms > 0 {
            let response = output_response(
                tables,
                config,
                &firm.view(),
                patronage.firms,
                &patronage.orders(orders, visits, control),
                balance,
                control,
            );
            total += u64::cast_from(response) * u64::cast_from(firms);
        }
    }
    let response = u32::cast_from(quotient(total, u64::cast_from(max(patronage.firms, 1))));
    let quote = PriceQuote::of(&firm.view());
    quote.adjust(config, firm, response, control);
}

#[cube]
pub(crate) fn distributor_target(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &ActorView,
    good: u32,
    demand: Ticks,
    day: u32,
    control: &mut [u32],
) -> Ticks {
    let coverage = MerchantCoverage::new(config, firm, day);
    let days = if good == good_word(Good::Grain) && business::shop(firm) {
        min(
            coverage.primary,
            farming::CropCalendar::new(config).on(day).days_to_harvest(),
        ) + config.ring
    } else {
        coverage.days(good, coverage.primary)
    };
    let daily = if good == good_word(Good::Grain) {
        let units = firm.basic_output_ticks().extract(LOW_WORD);
        let capacity = business::daily_handling_capacity(config, profiles, firm);
        minimum(capacity, maximum(demand, ticks(units, 0)))
    } else {
        demand
    };
    times(daily, days).record(control)
}

#[cube]
pub fn inventory_target(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &ActorView,
    good: u32,
    demand: Ticks,
    day: u32,
    control: &mut [u32],
) -> Ticks {
    let policy = Code::<InventoryPolicy>::select(
        farming::is_farm(firm, good),
        Code::<InventoryPolicy>::of(InventoryPolicy::Seasonal),
        Code::<InventoryPolicy>::select(
            business::merchant(firm),
            Code::<InventoryPolicy>::of(InventoryPolicy::Distributor),
            Code::<InventoryPolicy>::of(InventoryPolicy::Producer),
        ),
    );
    match policy.bits() {
        InventoryPolicy::PRODUCER_WORD => {
            let daily = select(
                good <= good_word(Good::Bread),
                farming::production_target(control, demand),
                demand,
            );
            let batch = firm.output_ticks().extract(LOW_WORD);
            let firms = profiles.at(Ref::beside(firm.id())).firms();
            plus(
                times(daily, config.coverage).record(control),
                times32(max(batch, 1) - 1, firms),
            )
            .record(control)
        }
        InventoryPolicy::DISTRIBUTOR_WORD => {
            distributor_target(config, profiles, firm, good, demand, day, control)
        }
        _ => farming::CropCalendar::new(config)
            .on(day)
            .inventory_target(control, demand),
    }
}

#[cube]
pub(crate) fn stocked(actor: &ActorView, good: u32) -> bool {
    good == good_word(Good::Housing)
        || good == good_word(Good::Railway)
        || !equal(actor.inventory(each_good(good)), zero())
}

#[cube]
pub fn offered_price(market: &Marketplace<'_>, seller: &Trader, good: u32) -> u32 {
    let status = seller.actor.code::<EnterpriseState>();
    let offered = if good == good_word(Good::Construction) {
        status.is(EnterpriseState::Operating)
    } else {
        eligibility::offers(market, seller, good)
    };
    let available = (market.kind(&seller.actor).bits() == good
        || business::merchant(&seller.actor))
        && status.before(EnterpriseState::Liquidating)
        && offered;
    if available {
        posted_price(market.profiles, seller, good)
    } else {
        0u32
    }
}

#[cube]
pub(crate) fn posted_price(profiles: &Profiles<Reading>, seller: &Trader, good: u32) -> u32 {
    TradeCells::of(profiles, &seller.actor, &seller.retail, good).price()
}

pub const REPLACEMENT_QUOTES: usize = 3;

#[cube]
pub fn replacement_cell(buyer: &ActorView, input: u32) -> Pick {
    buyer
        .pick(actor::replacement_cost::ID, 0u32)
        .or(input == 0, &buyer.pick(actor::first_input_cost::ID, 0u32))
        .or(input == 1, &buyer.pick(actor::second_input_cost::ID, 0u32))
}

#[derive(CubeType)]
struct NearbyCells {
    first: u32,
    last: u32,
}

#[cube]
impl NearbyCells {
    fn around(position: u32, config: &EconomyConfig) -> Self {
        let center = position / config.search_radius;
        NearbyCells {
            first: max(center, 1u32) - 1,
            last: min(center + 1, config.spatial_side - 1),
        }
    }
}

#[derive(CubeType)]
pub struct ReplacementMarket<'a, 'b> {
    market: &'a Marketplace<'b>,
    shops: &'a Shops<'b>,
    timetables: &'a routing::Timetables,
    day: u32,
    group: Group,
}

#[cube]
impl<'a, 'b> ReplacementMarket<'a, 'b> {
    pub fn new(
        market: &'a Marketplace<'b>,
        shops: &'a Shops<'b>,
        timetables: &'a routing::Timetables,
        day: u32,
        group: Group,
    ) -> Self {
        ReplacementMarket::<'a, 'b> {
            market,
            shops,
            timetables,
            day,
            group,
        }
    }

    pub fn replacement(&self, buyer: &Trader, input: u32, control: &mut [u32]) -> u32 {
        let firm = &buyer.actor;
        let output = self.market.kind(firm).bits();
        let good = match input {
            0 | 1 => firm.inputs(At::<Inputs>::new(input)).extract(LOW_WORD),
            _ => select(
                business::merchant(firm) && output != good_word(Good::Grain),
                output,
                0,
            ),
        };
        let mut quote = 0u32;
        if good > 0 && output != 0 && eligibility::trading(firm) {
            let stock = stock_with_transit(firm, good).record(control);
            let batch = max(
                select(
                    input < 2,
                    firm.input_ticks(At::<InputTicks>::new(min(input, 1)))
                        .extract(LOW_WORD),
                    0,
                ),
                1,
            );
            let stocked = comptime!(self.market.config.economy == Economy::Industrial)
                && input < 2
                && !lt(stock, ticks(batch, 0))
                && replacement_cell(firm, input)
                    .get::<Ticks>()
                    .extract(LOW_WORD)
                    > 0;
            let orders = !equal(firm.sales(), zero()) || !equal(firm.unfilled(), zero());
            if !stocked || orders {
                quote = self.quote(buyer, good, comptime!(QuoteSource::Posted), control);
            }
        }
        quote
    }

    fn next(&self, samples: &QuoteSamples, start: u32, #[comptime] quotes: QuoteSource) -> u32 {
        let mut next = start;
        if self.group.width() == 1 {
            next = samples.next(self.shops.quotes, start, comptime!(quotes));
        }
        next
    }

    pub(crate) fn quote(
        &self,
        buyer: &Trader,
        good: u32,
        #[comptime] quotes: QuoteSource,
        control: &mut [u32],
    ) -> u32 {
        let market = self.market;
        let shops = self.shops;
        let config = market.config;
        let grid = SpatialGrid::trading(config);
        let profile = market.profiles.at(Ref::beside(buyer.actor.id()));
        let buyer_at = profile.location();
        let columns = NearbyCells::around(buyer_at.x, config);
        let rows = NearbyCells::around(buyer_at.y, config);
        let mut quote = 0u32;
        let mut best = ticks(u32::MAX, u32::MAX);
        let mut order = max_word();
        let mut visited = 0u32;
        let mut row = rows.first;
        while row <= rows.last {
            let mut column = columns.first;
            while column <= columns.last {
                let cell = row * grid.side + column;
                let begin = shops.firms.first(cell);
                let length = shops.firms.past(cell) - begin;
                let samples = QuoteSamples::new(length, self.day + profile.sequence());
                let mut sample = self.next(&samples, self.group.lane(), comptime!(quotes));
                while sample < samples.count() {
                    let place = begin + samples.member(sample);
                    let seller = shops.keeper(place);
                    let price = match comptime!(quotes) {
                        QuoteSource::Indexed | QuoteSource::Masked => shops.quote(place).primary(),
                        QuoteSource::Posted => offered_price(market, &seller, good),
                    };
                    if price > 0 && seller.row() != buyer.row() {
                        let seller_at = market
                            .profiles
                            .at(Ref::beside(seller.actor.id()))
                            .location();
                        let trip = buyer_at.distance(&seller_at);
                        let construction = good == good_word(Good::Construction);
                        if trip <= config.search_radius
                            && eligibility::counterparty(
                                market,
                                self.timetables,
                                buyer,
                                &seller,
                                good,
                                price,
                                trip,
                            )
                        {
                            let shelf_price = profile.kind().is_household();
                            let mut days = 0u32;
                            let mut delivered = price;
                            if !construction && !shelf_price {
                                let shipment = routing::Shipment::new(
                                    config,
                                    self.timetables,
                                    &routing::Delivery {
                                        buyer: buyer.row(),
                                        seller: seller.row(),
                                        trip,
                                        good,
                                    },
                                );
                                days = shipment.route.days;
                                delivered = shipment.buyer_price(price);
                            }
                            let score =
                                plus(ticks(delivered, 0), times32(days, config.delivery_penalty))
                                    .record(control);
                            if lt(score, best) {
                                quote = delivered;
                                best = score;
                                order = visited + sample;
                            }
                        }
                    }
                    sample = self.next(&samples, sample + self.group.width(), comptime!(quotes));
                }
                visited += comptime!(HOUSEHOLD_SEARCH_SAMPLES);
                column += 1;
            }
            row += 1;
        }
        let leads = equal(best, self.group.least(best));
        let first = self.group.minimum(select(leads, order, u32::MAX));
        self.group.minimum(select(order == first, quote, u32::MAX))
    }
}
