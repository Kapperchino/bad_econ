use super::feedback::{FeedbackRecord, StapleJournal};
pub use bad_econ_world::firms::{daily_handling_capacity, handling_demand};

use crate::*;
use bad_econ_core::system::Group;
use bad_econ_domain::codes::word_codes;
use bad_econ_domain::{
    Economy, RetailAccount, RetailHistory,
    enterprise::{EnterpriseState, MerchantSite},
    position::PositionState,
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

#[cube]
pub(crate) fn restock_ceiling(economy: &EconomyView<'_>, dealer: u32, good: u32) -> u32 {
    let ledger = &economy.ledger;
    let own = u64::cast_from(pricing::posted_price(economy, dealer, good));
    let output = economy.actors.kind(dealer).bits();
    let rival = u64::cast_from(ledger.number_at(
        LedgerField::retail(ledger.config, output, comptime!(RetailAccount::Rival)),
        dealer,
    ));
    let scale = u64::cast_from(POLICY_SCALE);
    let resale = select(
        rival > 0,
        max(rival, own),
        own * (scale + u64::cast_from(comptime!(MerchantSite::MARGIN_CEILING))) / scale,
    );
    let margin = u64::cast_from(ledger.number(Field::RetailMargin, dealer));
    let affordable = resale * scale / (scale + margin);
    let handling = u64::cast_from(ceildiv(
        ledger.number(Field::Wage, dealer) * ledger.number(Field::BasicLaborMinutes, dealer),
        max(ledger.number(Field::BasicOutputTicks, dealer), 1),
    ));
    u32::cast_from(min(
        affordable - min(affordable, handling),
        u64::cast_from(ledger.config.maximum_price),
    ))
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
                LedgerField::retail(config, good, comptime!(RetailAccount::Demand)),
                firm,
            );
            let coverage = pricing::secondary_coverage(ledger, firm) + config.ring;
            let target = times(demand, coverage);
            let stock = ledger.good_value(GoodAccount::Inventory, good, firm);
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
        let field = LedgerField::retail(ledger.config, good, comptime!(RetailAccount::Quote));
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
pub fn survey_rivals(
    economy: &mut EconomyView<'_>,
    tables: &MarketTables,
    firm: u32,
    good: u32,
    day: u32,
    group: &Group,
) {
    let config = economy.ledger.config;
    let output = economy.actors.kind(firm).bits();
    let rival_field = LedgerField::retail(config, good, comptime!(RetailAccount::Rival));
    let demand_field = LedgerField::retail(config, good, comptime!(RetailAccount::Demand));
    let watched = good == output
        || !equal(economy.ledger.value_at(demand_field, firm), zero())
        || !equal(
            economy
                .ledger
                .good_value(GoodAccount::Inventory, good, firm),
            zero(),
        );
    let refresh = pricing::merchant(&economy.ledger, firm) && watched && reviewing(firm, day);
    if refresh {
        let rivals = market::rivals::Rivals::around(&*economy, tables, firm, good, group);
        let contested = rivals.count > 0 && rivals.delivered < u32::MAX;
        let freight = cartage::trip_rate(config, rivals.nearest);
        if group.leader() {
            let ledger = &mut economy.ledger;
            ledger.set_number_at(rival_field, firm, select(contested, rivals.delivered, 0u32));
            if good == output {
                ledger.set_number(Field::RivalFreight, firm, select(contested, freight, 0u32));
            }
        }
    }
}

#[cube]
fn compete(economy: &mut EconomyView<'_>, unit_cost: u32, firm: u32, day: u32) {
    let review = reviewing(firm, day);
    let output = economy.actors.kind(firm).bits();
    let ledger = &mut economy.ledger;
    let rival = ledger.number_at(
        LedgerField::retail(ledger.config, output, comptime!(RetailAccount::Rival)),
        firm,
    );
    let margin = ledger.number(Field::RetailMargin, firm);
    let ceiling = comptime!(MerchantSite::MARGIN_CEILING);
    let scale = u64::cast_from(POLICY_SCALE);
    let cost = u64::cast_from(max(unit_cost, 1));
    let sheltered = cost + u64::cast_from(ledger.number(Field::RivalFreight, firm));
    let undercut = u64::cast_from(rival - min(rival, 1));
    let price = max(min(sheltered, undercut), cost);
    let contested = price * scale / cost;
    let target = select(
        rival > 0,
        u32::cast_from(min(contested - scale, u64::cast_from(ceiling))),
        ceiling,
    );
    let next = select(
        target > margin,
        margin + ceildiv(target - min(target, margin), 2),
        margin - (margin - min(margin, target)) / 2,
    );
    ledger.set_number(Field::RetailMargin, firm, select(review, next, margin));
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
        let mut quote = self.handling;
        if !comptime!(matches!(basis, QuoteBasis::Clearance)) {
            let cost = ledger.number_at(pricing::cost_field(config, self.output, good), self.firm);
            let replacement = select(cost == 0, tables.opening_price(good - 1), cost);
            quote = plus(ticks(replacement, 0), self.handling).record(control);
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

    fn unit_cost(&self, tables: &MarketTables, ledger: &Ledger<'_>, control: &mut [u32]) -> u32 {
        let config = ledger.config;
        let firm = self.firm;
        let books = enterprises::FirmPolicy::new(firm).retail_books(control, ledger);
        let plan = ledger.number(Field::Plan, firm);
        let staffed = (plan - min(plan, ledger.number(Field::Slots, firm)))
            * ledger.number(Field::OutputTicks, firm);
        let volume = u64::cast_from(max(max(ledger.number(Field::Demand, firm), staffed), 1));
        let overhead = native(books.overhead).div_ceil(volume);
        let cost = ledger.number_at(pricing::cost_field(config, self.output, self.output), firm);
        let replacement = select(cost == 0, tables.opening_price(self.output - 1), cost);
        u32::cast_from(min(
            u64::cast_from(replacement) + overhead,
            u64::cast_from(config.maximum_price),
        ))
    }

    fn post_price(&self, ledger: &mut Ledger<'_>, unit_cost: u32) {
        let config = ledger.config;
        let firm = self.firm;
        let margin = ledger.number(Field::RetailMargin, firm);
        let scale = u64::cast_from(POLICY_SCALE);
        let marked = (u64::cast_from(unit_cost) * (scale + u64::cast_from(margin))).div_ceil(scale);
        let target = u32::cast_from(min(
            max(marked, u64::cast_from(config.minimum_price)),
            u64::cast_from(config.maximum_price),
        ));
        let posted = ledger.number(Field::Price, firm);
        let easing = ceildiv(
            (posted - min(posted, target)) * config.price_response,
            2 * POLICY_SCALE,
        );
        pricing::PriceQuote::post(
            ledger,
            firm,
            select(target >= posted, target, posted - easing),
        );
    }

    fn clear(&self, ledger: &mut Ledger<'_>, good: u32, floor: u32) {
        let config = ledger.config;
        let field = LedgerField::retail(config, good, comptime!(RetailAccount::Quote));
        let price = ledger.number_at(field, self.firm);
        let step = ceildiv(price * config.price_response, 20 * POLICY_SCALE);
        ledger.set_number_at(field, self.firm, max(price, floor + step) - step);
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
            let field = LedgerField::retail(config, good, comptime!(RetailAccount::Quote));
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
        let stock = ledger.good_value(GoodAccount::Inventory, good, firm);
        let field = LedgerField::retail(config, good, comptime!(RetailAccount::Quote));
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
                        LedgerField::retail(config, good, comptime!(RetailAccount::Cost)),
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
pub fn open(tables: &MarketTables, economy: &mut EconomyView<'_>, control: &mut [u32], firm: u32) {
    let terms = RetailTerms::new(&*economy, control, firm);
    let wholesale = comptime!(economy.ledger.config.store_network == StoreNetwork::Separate)
        && pricing::distributor(&economy.ledger, firm)
        && economy.ledger.config.price_response > 0;
    let ledger = &mut economy.ledger;
    let config = ledger.config;
    ledger.set_number_at(
        LedgerField::history(config, RetailHistory::PriorUnfilled),
        firm,
        0,
    );
    ledger.set_number_at(
        LedgerField::history(config, RetailHistory::ReplacementExpense),
        firm,
        0,
    );
    ledger.set_number(Field::BusinessRevenue, firm, 0);
    ledger.set_number(Field::PrimaryRetailUnfilled, firm, 0);
    for good in 1..Good::COUNT as u32 + 1 {
        let orders = LedgerField::retail(config, good, comptime!(RetailAccount::Orders));
        ledger.set_number_at(orders, firm, 0);
        let field = LedgerField::retail(config, good, comptime!(RetailAccount::Quote));
        let quote_field = LedgerField::either(
            wholesale && good == terms.output,
            LedgerField::of(config, Field::Price),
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
    if firm < config.actors {
        let units = record_sales(economy, feedback, good, firm);
        if pricing::merchant(&economy.ledger, firm) {
            record_orders(economy, feedback, good, firm, units);
        }
    }
}

#[cube]
fn record_sales(
    economy: &mut EconomyView<'_>,
    feedback: &mut [u32],
    good: u32,
    firm: u32,
) -> Ticks {
    let config = economy.ledger.config;
    let seller =
        pricing::merchant(&economy.ledger, firm) || economy.actors.kind(firm).bits() == good;
    let ledger = &mut economy.ledger;
    let sales = ledger.value(Field::Sales, firm);
    let prior_sales = LedgerField::history(config, RetailHistory::PriorSales);
    let units = minus(sales, ledger.value_at(prior_sales, firm));
    ledger.set_at(prior_sales, firm, sales);
    if seller {
        ledger.increase_at(
            feedback,
            LedgerField::retail(config, good, comptime!(RetailAccount::Sold)),
            firm,
            units,
        );
    }
    units
}

#[cube]
fn record_orders(
    economy: &mut EconomyView<'_>,
    feedback: &mut [u32],
    good: u32,
    firm: u32,
    units: Ticks,
) {
    let config = economy.ledger.config;
    let output = economy.actors.kind(firm).bits();
    let terms = eligibility::TradeFields::new(&economy.actors, config, firm, good);
    let ledger = &mut economy.ledger;
    let unfilled = FeedbackRecord::at(market::feedback::unfilled_offset(firm)).count(&*feedback);
    let prior_unfilled = LedgerField::history(config, RetailHistory::PriorUnfilled);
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
    let orders = LedgerField::retail(config, good, comptime!(RetailAccount::Orders));
    let ordered = plus(units, rejected).record(feedback);
    ledger.increase_at(feedback, orders, firm, ordered);
    let price = ledger.number_at(terms.price, firm);
    let cost = ledger.number_at(pricing::cost_field(config, output, good), firm);
    let revenue = times(units, price).record(feedback);
    ledger.increase(feedback, Field::BusinessRevenue, firm, revenue);
    let expense = times(units, cost).record(feedback);
    ledger.increase_at(
        feedback,
        LedgerField::history(config, RetailHistory::ReplacementExpense),
        firm,
        expense,
    );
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
        let service =
            market::exchange::desks::staffing(tables, &economy.ledger, control, firm, day);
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
        let field = LedgerField::retail(config, good, comptime!(RetailAccount::Demand));
        let requested = economy.ledger.value_at(
            LedgerField::retail(config, good, comptime!(RetailAccount::Orders)),
            firm,
        );
        let sold = economy.ledger.value_at(
            LedgerField::retail(config, good, comptime!(RetailAccount::Sold)),
            firm,
        );
        let observed = minimum(pricing::sensed_demand(control, requested, sold), capacity);
        let prior = economy.ledger.value_at(field, firm);
        let forecast = blend(prior, observed, max(config.forecast_weight, 1), control);
        let demand = maximum(observed, forecast);
        economy.ledger.set_at(field, firm, demand);
        if good != terms.output {
            let ledger = &economy.ledger;
            let evidence = market::positions::PositionEvidence {
                demand,
                stock: ledger.stock_with_transit(good, firm).record(control),
                sold: ledger.value_at(
                    LedgerField::retail(config, good, comptime!(RetailAccount::Sold)),
                    firm,
                ),
                price: ledger.number_at(
                    LedgerField::retail(config, good, comptime!(RetailAccount::Quote)),
                    firm,
                ),
                cost: ledger.number_at(
                    LedgerField::retail(config, good, comptime!(RetailAccount::Cost)),
                    firm,
                ),
                handling: minimum(terms.handling, ticks(config.maximum_price, 0)).extract(LOW_WORD),
                review: market::positions::reviewing(firm, good, day),
                dormant: market::positions::dormant(config, good),
                day,
            };
            let position = evidence.advance(market::positions::Position::load(ledger, firm, good));
            position.store(&mut economy.ledger, firm, good);
            match position.state.bits() {
                PositionState::LIQUIDATING_WORD => {
                    let floor = position.clearance_floor(config, evidence.cost, day);
                    terms.clear(&mut economy.ledger, good, floor);
                }
                PositionState::HOLDING_WORD => {}
                _ => {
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
            }
            if wholesale && !position.liquidating() {
                terms.pass_through_replacement_cost(tables, &mut economy.ledger, control, good);
            }
        }
    }
    let unit_cost = terms.unit_cost(tables, &economy.ledger, control);
    compete(economy, unit_cost, firm, day);
    terms.post_price(&mut economy.ledger, unit_cost);
}
