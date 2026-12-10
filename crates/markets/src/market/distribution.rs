use super::feedback::{FeedbackRecord, StapleJournal};
pub use bad_econ_world::firms::{daily_handling_capacity, handling_demand};

use crate::*;
use bad_econ_compute::gpu::random::mix;
use bad_econ_compute::storage::codes::field_word;
use bad_econ_domain::codes::word_codes;
use bad_econ_domain::{
    Economy, RetailAccount, RetailHistory,
    enterprise::{EnterpriseState, MarginTrend, MerchantSite},
};

#[cube]
pub(crate) fn profitable_resale(
    economy: &EconomyView<'_>,
    buyer: u32,
    seller: u32,
    good: u32,
    quote: u32,
    trip: u32,
) -> bool {
    let ledger = &economy.ledger;
    let request = routing::Delivery::new(buyer, seller, trip);
    let cost = routing::Shipment::new(economy, &request).buyer_price(quote);
    buyer != seller
        && quote > 0
        && ledger
            .code::<EnterpriseState>(buyer)
            .before(EnterpriseState::Liquidating)
        && ledger
            .code::<EnterpriseState>(seller)
            .is(EnterpriseState::Operating)
        && cost < resale_ceiling(economy, buyer, good)
}

#[cube]
pub(crate) fn resale_ceiling(economy: &EconomyView<'_>, buyer: u32, good: u32) -> u32 {
    let ledger = &economy.ledger;
    let ask = pricing::posted_price(economy, buyer, good);
    let handling = ceildiv(
        ledger.number(Field::Wage, buyer) * ledger.number(Field::BasicLaborMinutes, buyer),
        max(ledger.number(Field::BasicOutputTicks, buyer), 1),
    );
    ask - min(ask, handling)
}

#[derive(CubeType)]
pub(super) struct FlourClearance {
    forecast_reserve: Ticks,
    surplus: bool,
    stagnant: bool,
    pub(super) marked_down: bool,
}

#[cube]
impl FlourClearance {
    pub(super) fn new(
        tables: &MarketTables,
        ledger: &Ledger<'_>,
        firm: u32,
        output: u32,
        good: u32,
        ask: u32,
    ) -> Self {
        let config = ledger.config;
        let mut clearance = FlourClearance {
            forecast_reserve: zero(),
            surplus: false,
            stagnant: false,
            marked_down: false,
        };
        if comptime!(
            config.economy == Economy::Industrial
                && config.home_production == HomeProduction::Available
                && config.store_network == StoreNetwork::Separate
        ) && good == good_word(Good::Flour)
            && output != good
            && config.price_response > 0
            && ask > 0
            && pricing::merchant(ledger, firm)
            && ledger
                .code::<EnterpriseState>(firm)
                .is(EnterpriseState::Operating)
        {
            let demand = ledger.value_at(
                pricing::retail_field(config, good, comptime!(RetailAccount::Demand)),
                firm,
            );
            let coverage = pricing::secondary_coverage(ledger, firm) + config.ring;
            let target = times(demand, coverage);
            let stock = ledger.value_at(good, firm);
            let reserve = select(
                target.faults.is_empty(),
                minimum(target.value, stock),
                stock,
            );
            let units = max(ledger.number(Field::OutputTicks, firm), 1);
            let cost = ledger.number_at(pricing::cost_field(config, output, good), firm);
            let booked = select(cost == 0, tables.opening_price(good - 1), cost);
            let basis = plus(pricing::batch_pay(ledger, firm), times32(booked, units));
            clearance.forecast_reserve = reserve;
            clearance.surplus = lt(reserve, stock);
            clearance.stagnant = lt(demand, ledger.value(Field::BasicOutputTicks, firm));
            clearance.marked_down = basis.faults.is_empty() && lt(times32(ask, units), basis.value);
        }
        clearance
    }

    fn preserves_opening_quote(&self) -> bool {
        self.surplus && (self.stagnant || self.marked_down)
    }

    fn preserves_closing_quote(&self) -> bool {
        self.marked_down && self.surplus
    }
}

#[cube]
pub(crate) fn flour_reserve(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    firm: u32,
    good: u32,
) -> Ticks {
    let ledger = &economy.ledger;
    let mut reserve = zero();
    if good == good_word(Good::Flour) {
        let output = economy.actors.kind(firm).bits();
        let field = pricing::retail_field(ledger.config, good, comptime!(RetailAccount::Quote));
        let ask = ledger.number_at(field, firm);
        let clearance = FlourClearance::new(tables, ledger, firm, output, good, ask);
        reserve = select(clearance.marked_down, clearance.forecast_reserve, zero());
    }
    reserve
}

word_codes! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum RetailQuoteRule {
        Carry = 0,
        Discount = 1 => DISCOUNT_WORD,
        CoverCost = 2 => COVER_COST_WORD,
    }
}

#[cube]
fn reviewing(firm: u32, day: u32) -> bool {
    (day + firm).is_multiple_of(comptime!(MerchantSite::MARGIN_REVIEW_DAYS))
}

#[cube]
fn rival(economy: &EconomyView<'_>, firm: u32, day: u32) -> u32 {
    let config = economy.ledger.config;
    let firms = max(config.actors - config.first_firm, 1);
    let kind = economy.actors.kind(firm).bits();
    let model = economy.ledger.number(Field::EnterpriseModel, firm);
    let mut peer = firm;
    let mut draw = 0u32;
    while draw < comptime!(MerchantSite::RIVAL_DRAWS) && peer == firm {
        let candidate =
            config.first_firm + mix(firm ^ mix(day ^ mix(config.checkout_seed + draw))) % firms;
        let comparable = candidate != firm
            && economy.actors.kind(candidate).bits() == kind
            && economy.ledger.number(Field::EnterpriseModel, candidate) == model
            && economy.ledger.number(Field::Plan, candidate) > 0
            && !reviewing(candidate, day);
        peer = select(comparable, candidate, peer);
        draw += 1;
    }
    peer
}

#[cube]
fn chase_profit(economy: &mut EconomyView<'_>, control: &mut [u32], firm: u32, day: u32) {
    let peer = rival(&*economy, firm, day);
    let ledger = &mut economy.ledger;
    let books = enterprises::FirmPolicy::new(firm).retail_books(control, &*ledger);
    let midpoint = ticks(0u32, comptime!(1u32 << 31));
    let trial = ledger.value(Field::MarginTrial, firm);
    let opened = select(equal(trial, zero()), midpoint, trial);
    let earned = minus(plus(opened, books.revenue).record(control), books.costs);
    let baseline = ledger.value(Field::MarginBaseline, firm);
    let improved = equal(baseline, zero()) || !lt(earned, baseline);
    let trend = ledger.code::<MarginTrend>(firm);
    let reversed = Code::<MarginTrend>::select(
        trend.is(MarginTrend::Widening),
        Code::<MarginTrend>::of(MarginTrend::Narrowing),
        Code::<MarginTrend>::of(MarginTrend::Widening),
    );
    let explored = Code::<MarginTrend>::select(improved, trend, reversed);
    let margin = ledger.number(Field::RetailMargin, firm);
    let ceiling = comptime!(MerchantSite::MARGIN_CEILING);
    let step = comptime!(MerchantSite::MARGIN_STEP);
    let tried = match explored.bits() {
        MarginTrend::WIDENING_WORD => margin + min(step, ceiling - min(margin, ceiling)),
        _ => margin - min(step, margin),
    };
    let peer_margin = ledger.number(Field::RetailMargin, peer);
    let peer_profit = ledger.value(Field::MarginBaseline, peer);
    let outdone = peer != firm && !equal(peer_profit, zero()) && lt(earned, peer_profit);
    let higher = peer_margin > margin;
    let imitated = select(
        higher,
        margin + ceildiv(peer_margin - min(peer_margin, margin), 2),
        margin - ceildiv(margin - min(margin, peer_margin), 2),
    );
    let followed = Code::<MarginTrend>::select(
        higher,
        Code::<MarginTrend>::of(MarginTrend::Widening),
        Code::<MarginTrend>::of(MarginTrend::Narrowing),
    );
    let next = Code::<MarginTrend>::select(outdone, followed, explored);
    let review = reviewing(firm, day);
    ledger.set_number(
        Field::RetailMargin,
        firm,
        select(review, select(outdone, imitated, tried), margin),
    );
    ledger.set_code(firm, Code::<MarginTrend>::select(review, next, trend));
    ledger.set(
        Field::MarginBaseline,
        firm,
        select(review, earned, baseline),
    );
    ledger.set(Field::MarginTrial, firm, select(review, zero(), earned));
}

#[derive(Clone, Copy)]
enum QuoteBasis {
    Clearance,
    BreakEven,
    TargetMargin,
}

#[derive(CubeType)]
struct RetailVolumes {
    orders: Ticks,
    target: Ticks,
    demand: Ticks,
}

#[derive(CubeType)]
struct RetailTerms {
    firm: u32,
    output: u32,
    handling: Ticks,
    freight: Ticks,
    margin: u32,
}

#[cube]
impl RetailTerms {
    fn new(economy: &EconomyView<'_>, control: &mut [u32], firm: u32) -> Self {
        let ledger = &economy.ledger;
        let payroll = pricing::batch_pay(ledger, firm);
        RetailTerms {
            firm,
            output: economy.actors.kind(firm).bits(),
            handling: CheckedTicks::ceiling_ratio(
                payroll,
                1,
                max(ledger.number(Field::OutputTicks, firm), 1),
            )
            .record(control),
            freight: pricing::FirmPricing::freight_per_unit(ledger, firm),
            margin: ledger.number(Field::RetailMargin, firm),
        }
    }

    fn quote(
        &self,
        tables: &MarketTables,
        ledger: &Ledger<'_>,
        control: &mut [u32],
        good: u32,
        #[comptime] basis: QuoteBasis,
    ) -> u32 {
        let config = ledger.config;
        let handling = plus(self.handling, self.freight).record(control);
        let mut quote = handling;
        if !comptime!(matches!(basis, QuoteBasis::Clearance)) {
            let cost = ledger.number_at(pricing::cost_field(config, self.output, good), self.firm);
            let replacement = select(cost == 0, tables.opening_price(good - 1), cost);
            quote = plus(ticks(replacement, 0), handling).record(control);
        }
        if comptime!(matches!(basis, QuoteBasis::TargetMargin)) {
            quote = CheckedTicks::ceiling_ratio(quote, POLICY_SCALE + self.margin, POLICY_SCALE)
                .record(control);
        }
        minimum(
            maximum(ticks(config.minimum_price, 0), quote),
            ticks(config.maximum_price, 0),
        )
        .extract(LOW_WORD)
    }

    fn pass_through_replacement_cost(
        &self,
        tables: &MarketTables,
        ledger: &mut Ledger<'_>,
        control: &mut [u32],
        good: u32,
    ) {
        let config = ledger.config;
        let incoming = ledger.good_value(GoodAccount::Transit, good, self.firm);
        if !equal(incoming, zero()) {
            let field = select(
                good == self.output,
                field_word(Field::Price),
                pricing::retail_field(config, good, comptime!(RetailAccount::Quote)),
            );
            let posted = ledger.number_at(field, self.firm);
            let target = self.quote(
                tables,
                &*ledger,
                control,
                good,
                comptime!(QuoteBasis::TargetMargin),
            );
            let premium = posted - min(posted, target);
            let discount = ceildiv(premium * config.price_response, POLICY_SCALE);
            ledger.set_number_at(field, self.firm, posted - discount);
        }
    }

    fn reprice(
        &self,
        tables: &MarketTables,
        ledger: &mut Ledger<'_>,
        control: &mut [u32],
        good: u32,
        volumes: &RetailVolumes,
    ) {
        let config = ledger.config;
        let firm = self.firm;
        let stock = ledger.value_at(good, firm);
        let field = pricing::retail_field(config, good, comptime!(RetailAccount::Quote));
        let price = ledger.number_at(field, firm);
        if config.price_response > 0 && price > 0 {
            let stale = lt(volumes.target, stock)
                && lt(volumes.demand, ledger.value(Field::BasicOutputTicks, firm));
            let clearance = FlourClearance::new(tables, &*ledger, firm, self.output, good, price);
            let carry_clearance = clearance.preserves_closing_quote();
            let rule = Code::<RetailQuoteRule>::select(
                !equal(volumes.orders, zero()) && !carry_clearance,
                Code::<RetailQuoteRule>::of(RetailQuoteRule::CoverCost),
                Code::<RetailQuoteRule>::select(
                    equal(volumes.orders, zero()) && stale,
                    Code::<RetailQuoteRule>::of(RetailQuoteRule::Discount),
                    Code::<RetailQuoteRule>::of(RetailQuoteRule::Carry),
                ),
            );
            let next = match rule.bits() {
                RetailQuoteRule::DISCOUNT_WORD => {
                    let step = ceildiv(price * config.price_response, 20 * POLICY_SCALE);
                    let handling =
                        minimum(self.handling, ticks(config.maximum_price, 0)).extract(LOW_WORD);
                    let min_price = select(
                        carry_clearance,
                        max(config.minimum_price, handling),
                        config.minimum_price,
                    );
                    max(price, min_price + step) - step
                }
                RetailQuoteRule::COVER_COST_WORD => {
                    let goal = self.quote(
                        tables,
                        &*ledger,
                        control,
                        good,
                        comptime!(QuoteBasis::TargetMargin),
                    );
                    let movement = ceildiv(
                        (max(goal, price) - min(goal, price)) * config.price_response,
                        POLICY_SCALE,
                    );
                    let adjusted = select(goal > price, price + movement, price - movement);
                    let cost = ledger.number_at(
                        pricing::retail_field(config, good, comptime!(RetailAccount::Cost)),
                        firm,
                    );
                    max(adjusted, min(cost, config.maximum_price))
                }
                _ => price,
            };
            ledger.set_number_at(field, firm, next);
        }
    }
}

#[cube]
pub fn index_stores(ledger: &Ledger<'_>, stores: &mut Words, block: u32) {
    let config = ledger.config;
    let begin = config.first_firm + block * WORD_BITS;
    if block < ceildiv(config.actors - config.first_firm, WORD_BITS) {
        let mut mask = 0u32;
        for offset in 0..min(WORD_BITS, config.actors - begin) {
            let firm = begin + offset;
            let open = pricing::shop(ledger, firm)
                && ledger
                    .code::<EnterpriseState>(firm)
                    .is(EnterpriseState::Operating);
            mask |= u32::cast_from(open) << offset;
        }
        stores.set(block, mask);
    }
}

#[cube]
fn delivery_to_store(economy: &EconomyView<'_>, stores: &Words, warehouse: u32) -> Ticks {
    let config = economy.ledger.config;
    let blocks = ceildiv(config.actors - config.first_firm, WORD_BITS);
    let mut nearest = config.search_radius + 1;
    let mut store = warehouse;
    let mut block = 0u32;
    while block < blocks && nearest > 0 {
        let mut mask = stores.get(block);
        while mask != 0 && nearest > 0 {
            let firm = config.first_firm + block * WORD_BITS + mask.trailing_zeros();
            let trip = economy.actors.distance(warehouse, firm);
            if trip < nearest {
                nearest = trip;
                store = firm;
            }
            mask &= mask - 1;
        }
        block += 1;
    }
    let mut fare = 0u32;
    if nearest > 0 && nearest <= config.search_radius {
        let road = cartage::trip_rate(config, nearest);
        let route = routing::route(
            config,
            &routing::Delivery::new(store, warehouse, economy.actors.distance(store, warehouse)),
        );
        fare = select(route.networked(), min(road, route.fee), road);
    }
    ticks(fare, 0)
}

#[cube]
pub fn open(
    tables: &MarketTables,
    economy: &mut EconomyView<'_>,
    stores: &Words,
    control: &mut [u32],
    firm: u32,
) {
    let mut terms = RetailTerms::new(&*economy, control, firm);
    let wholesale = comptime!(economy.ledger.config.store_network == StoreNetwork::Separate)
        && pricing::distributor(&economy.ledger, firm)
        && economy.ledger.config.price_response > 0;
    if wholesale {
        terms.freight = maximum(terms.freight, delivery_to_store(&*economy, stores, firm));
    }
    let ledger = &mut economy.ledger;
    let config = ledger.config;
    ledger.set_number_at(
        config.fields - comptime!(RetailHistory::PriorSales.offset() as u32),
        firm,
        0,
    );
    ledger.set_number_at(
        config.fields - comptime!(RetailHistory::PriorUnfilled.offset() as u32),
        firm,
        0,
    );
    ledger.set_number_at(
        config.fields - comptime!(RetailHistory::ReplacementExpense.offset() as u32),
        firm,
        0,
    );
    ledger.set_number(Field::BusinessRevenue, firm, 0);
    ledger.set_number(Field::PrimaryRetailUnfilled, firm, 0);
    for good in 1..Good::COUNT as u32 + 1 {
        let orders = pricing::retail_field(config, good, comptime!(RetailAccount::Orders));
        ledger.set_number_at(orders, firm, 0);
        let field = pricing::retail_field(config, good, comptime!(RetailAccount::Quote));
        let quote_field = select(
            wholesale && good == terms.output,
            field_word(Field::Price),
            field,
        );
        let posted = ledger.number_at(quote_field, firm);
        if posted == 0 && (wholesale || good != terms.output) {
            let initial = terms.quote(
                tables,
                &*ledger,
                control,
                good,
                comptime!(QuoteBasis::TargetMargin),
            );
            ledger.set_number_at(quote_field, firm, initial);
        } else {
            let clearance = FlourClearance::new(tables, &*ledger, firm, terms.output, good, posted);
            let exhausted_clearance = clearance.marked_down && !clearance.surplus;
            if wholesale || exhausted_clearance {
                let floor = if wholesale && clearance.preserves_opening_quote() {
                    terms.quote(
                        tables,
                        &*ledger,
                        control,
                        good,
                        comptime!(QuoteBasis::Clearance),
                    )
                } else {
                    terms.quote(
                        tables,
                        &*ledger,
                        control,
                        good,
                        comptime!(QuoteBasis::BreakEven),
                    )
                };
                ledger.set_number_at(quote_field, firm, max(posted, floor));
            }
        }
    }
}

#[cube]
pub fn record(economy: &mut EconomyView<'_>, feedback: &mut [u32], good: u32, firm: u32) {
    let config = economy.ledger.config;
    if firm < config.actors && pricing::merchant(&economy.ledger, firm) {
        let output = economy.actors.kind(firm).bits();
        let terms = eligibility::TradeFields::new(&economy.actors, config, firm, good);
        let ledger = &mut economy.ledger;
        let sales = ledger.value(Field::Sales, firm);
        let prior_sales = config.fields - comptime!(RetailHistory::PriorSales.offset() as u32);
        let units = minus(sales, ledger.value_at(prior_sales, firm));
        ledger.set_at(prior_sales, firm, sales);
        let unfilled =
            FeedbackRecord::at(market::feedback::unfilled_offset(firm)).count(&*feedback);
        let prior_unfilled =
            config.fields - comptime!(RetailHistory::PriorUnfilled.offset() as u32);
        let legacy = minus(unfilled, ledger.value_at(prior_unfilled, firm));
        let rejected = if comptime!(config.store_network == StoreNetwork::Separate) {
            StapleJournal::new(config.actors).corrected(feedback, firm, legacy)
        } else {
            legacy
        };
        if good == output {
            ledger.increase(feedback, Field::PrimaryRetailUnfilled, firm, rejected);
        }
        ledger.set_at(prior_unfilled, firm, unfilled);
        let orders = pricing::retail_field(config, good, comptime!(RetailAccount::Orders));
        let ordered = plus(units, rejected).record(feedback);
        ledger.increase_at(feedback, orders, firm, ordered);
        let price = ledger.number_at(terms.price, firm);
        let cost = ledger.number_at(pricing::cost_field(config, output, good), firm);
        let revenue = times(units, price).record(feedback);
        ledger.increase(feedback, Field::BusinessRevenue, firm, revenue);
        let expense = times(units, cost).record(feedback);
        ledger.increase_at(
            feedback,
            config.fields - comptime!(RetailHistory::ReplacementExpense.offset() as u32),
            firm,
            expense,
        );
    }
}

#[cube]
pub fn plan_shifts(
    tables: &mut MarketTables,
    economy: &mut EconomyView<'_>,
    control: &mut [u32],
    firm: u32,
    day: u32,
) -> Ticks {
    let batch_minutes = economy.ledger.number(Field::BasicLaborMinutes, firm);
    let batch_units = economy.ledger.number(Field::BasicOutputTicks, firm);
    let workers = max(economy.actors.capacity(firm), 1);
    let mut demand = handling_demand(&*economy, control, firm);
    if comptime!(
        economy.ledger.config.commercial_networks
            == bad_econ_domain::enterprise::CommercialNetworks::Enabled
    ) && pricing::distributor(&economy.ledger, firm)
    {
        let service = market::search::exchange::relationships::staffing(
            tables,
            &economy.ledger,
            control,
            firm,
            day,
        );
        demand = plus(demand, service).record(control);
    }
    let units = minimum(demand, daily_handling_capacity(&*economy, firm));
    let needed = CheckedTicks::ceiling_ratio(units, 1, batch_units).record(control);
    economy
        .ledger
        .set_number(Field::LaborMinutes, firm, batch_minutes);
    employment::post_wage(&mut economy.ledger, control, firm);
    let budget = employment::ShiftBudget::new(&economy.ledger, control, firm);
    let funded = divide(budget.cash, budget.pay);
    let batches = minimum(needed, funded).extract(LOW_WORD);
    let per_worker = max(ceildiv(batches, workers), 1);
    economy
        .ledger
        .set_number(Field::LaborMinutes, firm, batch_minutes * per_worker);
    economy
        .ledger
        .set_number(Field::OutputTicks, firm, batch_units * per_worker);
    minimum(
        ticks(ceildiv(batches, per_worker), 0),
        divide(funded, per_worker),
    )
}

#[cube]
pub fn close(
    tables: &MarketTables,
    economy: &mut EconomyView<'_>,
    control: &mut [u32],
    firm: u32,
    day: u32,
) {
    let config = economy.ledger.config;
    let terms = RetailTerms::new(&*economy, control, firm);
    let coverage = pricing::MerchantCoverage::new(&economy.ledger, firm, day);
    let capacity = daily_handling_capacity(&*economy, firm);
    let wholesale = pricing::distributor(&economy.ledger, firm) && config.price_response > 0;
    for good in 1..Good::COUNT as u32 + 1 {
        let field = pricing::retail_field(config, good, comptime!(RetailAccount::Demand));
        let requested = economy.ledger.value_at(
            pricing::retail_field(config, good, comptime!(RetailAccount::Orders)),
            firm,
        );
        let observed = minimum(requested, capacity);
        let prior = economy.ledger.value_at(field, firm);
        let forecast = blend(prior, observed, max(config.forecast_weight, 1), control);
        let demand = maximum(observed, forecast);
        economy.ledger.set_at(field, firm, demand);
        if good != terms.output {
            let target = times(demand, coverage.secondary_days(good)).record(control);
            terms.reprice(
                tables,
                &mut economy.ledger,
                control,
                good,
                &RetailVolumes {
                    orders: requested,
                    target,
                    demand,
                },
            );
        }
        if wholesale {
            terms.pass_through_replacement_cost(tables, &mut economy.ledger, control, good);
        }
    }
    chase_profit(economy, control, firm, day);
}
