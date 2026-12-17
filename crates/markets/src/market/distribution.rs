use super::feedback::FeedbackRecord;
pub use bad_econ_world::firms::{daily_handling_capacity, handling_demand};

use crate::*;
use bad_econ_core::system::Group;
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
    let request = routing::Delivery::new(buyer, seller, trip, good);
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
            clearance.marked_down = basis.faults.is_empty() && lt(times32(ask, units), basis.value);
        }
        clearance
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
        if group.leader() {
            economy.ledger.set_number_at(
                rival_field,
                firm,
                select(contested, rivals.delivered, 0u32),
            );
        }
    }
}

#[derive(CubeType)]
struct RetailVolumes {
    orders: Ticks,
    sold: Ticks,
    stock: Ticks,
    target: Ticks,
    demand: Ticks,
    season: u32,
}

#[cube]
impl RetailVolumes {
    fn load(ledger: &Ledger<'_>, firm: u32, good: u32, target: Ticks, season: u32) -> Self {
        let config = ledger.config;
        RetailVolumes {
            orders: ledger.value_at(
                LedgerField::retail(config, good, comptime!(RetailAccount::Orders)),
                firm,
            ),
            sold: ledger.value_at(
                LedgerField::retail(config, good, comptime!(RetailAccount::Sold)),
                firm,
            ),
            stock: ledger.good_value(GoodAccount::Inventory, good, firm),
            target,
            demand: ledger.value_at(
                LedgerField::retail(config, good, comptime!(RetailAccount::Demand)),
                firm,
            ),
            season,
        }
    }

    fn selling(&self, tables: &MarketTables, response: u32) -> u32 {
        let seasonal = self.season > 0;
        let days = max(self.season, 1);
        let shortfall = select(
            seasonal,
            divide(positive(self.target, self.stock), days),
            zero(),
        );
        let unfilled = maximum(positive(self.orders, self.sold), shortfall);
        let surplus = positive(self.stock, self.target);
        let excess = select(seasonal, divide(surplus, days), surplus);
        let raise = !lt(unfilled, excess);
        let magnitude = select(raise, minus(unfilled, excess), minus(excess, unfilled));
        let scaled =
            fraction_index(magnitude, maximum(self.demand, ticks(1, 0))) * response / POLICY_SCALE;
        tables.price_table[select(
            raise,
            PRICE_INDEX_LIMIT + scaled,
            PRICE_INDEX_LIMIT - scaled,
        ) as usize]
    }

    fn discovering(&self, tables: &MarketTables, response: u32, price: u32, going: u32) -> u32 {
        let reach = PRICE_INDEX_LIMIT * response / POLICY_SCALE;
        let ratio = min(
            u64::cast_from(going) * u64::cast_from(PRICE_SCALE) / u64::cast_from(max(price, 1)),
            u64::cast_from(tables.price_table[(PRICE_INDEX_LIMIT + reach) as usize]),
        );
        let bounded = max(
            u32::cast_from(ratio),
            tables.price_table[(PRICE_INDEX_LIMIT - reach) as usize],
        );
        select(going > 0, bounded, PRICE_SCALE)
    }

    fn multiplier(&self, tables: &MarketTables, response: u32, price: u32, going: u32) -> u32 {
        select(
            equal(self.stock, zero()),
            self.discovering(tables, response, price, going),
            self.selling(tables, response),
        )
    }
}

#[derive(CubeType)]
struct RetailTerms {
    firm: u32,
    output: u32,
    handling: Ticks,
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
        }
    }

    fn going(&self, tables: &MarketTables, ledger: &Ledger<'_>, good: u32) -> u32 {
        let config = ledger.config;
        let rival = ledger.number_at(
            LedgerField::retail(config, good, comptime!(RetailAccount::Rival)),
            self.firm,
        );
        let booked = ledger.number_at(pricing::cost_field(config, self.output, good), self.firm);
        let supply = select(booked > 0, booked, tables.opening_price(good - 1));
        let handling = minimum(self.handling, ticks(comptime!(PRICE_LIMIT), 0)).extract(LOW_WORD);
        max(rival, min(supply + handling, comptime!(PRICE_LIMIT)))
    }

    fn reprice(
        &self,
        tables: &MarketTables,
        ledger: &mut Ledger<'_>,
        good: u32,
        volumes: &RetailVolumes,
    ) {
        let config = ledger.config;
        let field = LedgerField::retail(config, good, comptime!(RetailAccount::Quote));
        let price = ledger.number_at(field, self.firm);
        let multiplier = volumes.multiplier(
            tables,
            config.price_response,
            price,
            self.going(tables, &*ledger, good),
        );
        let scaled = u64::cast_from(price) * u64::cast_from(multiplier);
        let scale = u64::cast_from(PRICE_SCALE);
        let next = select(
            multiplier >= PRICE_SCALE,
            scaled.div_ceil(scale),
            scaled / scale,
        );
        let bounded = min(
            max(next, u64::cast_from(config.minimum_price)),
            u64::cast_from(comptime!(PRICE_LIMIT)),
        );
        ledger.set_number_at(
            field,
            self.firm,
            select(price > 0, u32::cast_from(bounded), 0u32),
        );
    }

    fn reprice_primary(
        &self,
        tables: &MarketTables,
        ledger: &mut Ledger<'_>,
        control: &mut [u32],
        volumes: &RetailVolumes,
    ) {
        let price = ledger.number(Field::Price, self.firm);
        let going = self.going(tables, &*ledger, self.output);
        let multiplier = volumes.multiplier(tables, ledger.config.price_response, price, going);
        let quote = pricing::PriceQuote::load(&*ledger, self.firm);
        quote.adjust(ledger, control, multiplier);
    }
}

#[cube]
pub fn open(tables: &MarketTables, economy: &mut EconomyView<'_>, control: &mut [u32], firm: u32) {
    let terms = RetailTerms::new(&*economy, control, firm);
    let output = terms.output;
    let ledger = &mut economy.ledger;
    let config = ledger.config;
    ledger.set_number_at(
        LedgerField::history(config, RetailHistory::PriorUnfilled),
        firm,
        0,
    );
    ledger.set_number(Field::BusinessRevenue, firm, 0);
    ledger.set_number(Field::PrimaryRetailUnfilled, firm, 0);
    for good in 1..Good::COUNT as u32 + 1 {
        let orders = LedgerField::retail(config, good, comptime!(RetailAccount::Orders));
        ledger.set_number_at(orders, firm, 0);
        let field = LedgerField::either(
            good == output,
            LedgerField::of(config, Field::Price),
            LedgerField::retail(config, good, comptime!(RetailAccount::Quote)),
        );
        let posted = ledger.number_at(field, firm);
        let going = terms.going(tables, &*ledger, good);
        ledger.set_number_at(field, firm, select(posted == 0, going, posted));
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
    let rejected = minus(unfilled, ledger.value_at(prior_unfilled, firm));
    if good == output {
        ledger.increase(feedback, Field::PrimaryRetailUnfilled, firm, rejected);
    }
    ledger.set_at(prior_unfilled, firm, unfilled);
    let orders = LedgerField::retail(config, good, comptime!(RetailAccount::Orders));
    let ordered = plus(units, rejected).record(feedback);
    ledger.increase_at(feedback, orders, firm, ordered);
    let price = ledger.number_at(terms.price, firm);
    let revenue = times(units, price).record(feedback);
    ledger.increase(feedback, Field::BusinessRevenue, firm, revenue);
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
    let mut wanted = zero();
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
        let stock = economy
            .ledger
            .good_value(GoodAccount::Inventory, good, firm);
        let observed = minimum(
            pricing::sensed_demand(control, requested, sold, stock),
            capacity,
        );
        let prior = economy.ledger.value_at(field, firm);
        let forecast = blend(prior, observed, max(config.forecast_weight, 1), control);
        let demand = maximum(observed, forecast);
        economy.ledger.set_at(field, firm, demand);
        if good != terms.output {
            let ledger = &economy.ledger;
            let evidence = market::positions::PositionEvidence {
                demand,
                stock: ledger.stock_with_transit(good, firm).record(control),
                sold,
                price: ledger.number_at(
                    LedgerField::retail(config, good, comptime!(RetailAccount::Quote)),
                    firm,
                ),
                cost: ledger.number_at(
                    LedgerField::retail(config, good, comptime!(RetailAccount::Cost)),
                    firm,
                ),
                handling: minimum(terms.handling, ticks(comptime!(PRICE_LIMIT), 0))
                    .extract(LOW_WORD),
                review: market::positions::reviewing(firm, good, day),
                dormant: market::positions::dormant(config, good),
                day,
            };
            let position = evidence.advance(market::positions::Position::load(ledger, firm, good));
            position.store(&mut economy.ledger, firm, good);
            let target = times(demand, coverage.secondary_days(good)).record(control);
            let restock = select(position.stocks(), positive(target, evidence.stock), zero());
            let space = times(
                restock,
                bad_econ_world::firms::storage_decilitres(config, good),
            )
            .record(control);
            wanted = plus(wanted, space).record(control);
            match position.state.bits() {
                PositionState::HOLDING_WORD => {}
                PositionState::LIQUIDATING_WORD => {
                    let volumes = RetailVolumes::load(&economy.ledger, firm, good, zero(), 0u32);
                    terms.reprice(tables, &mut economy.ledger, good, &volumes);
                }
                _ => {
                    let volumes = RetailVolumes::load(
                        &economy.ledger,
                        firm,
                        good,
                        target,
                        coverage.season(good),
                    );
                    terms.reprice(tables, &mut economy.ledger, good, &volumes);
                }
            }
        }
    }
    let demand = economy.ledger.value_at(
        LedgerField::retail(config, terms.output, comptime!(RetailAccount::Demand)),
        firm,
    );
    let target = pricing::FirmPricing::new(firm, terms.output)
        .inventory_target(control, &*economy, demand, day);
    let volumes = RetailVolumes::load(
        &economy.ledger,
        firm,
        terms.output,
        target,
        coverage.season(terms.output),
    );
    terms.reprice_primary(tables, &mut economy.ledger, control, &volumes);
    let held = economy
        .ledger
        .stock_with_transit(terms.output, firm)
        .record(control);
    let primary = times(
        positive(target, held),
        bad_econ_world::firms::storage_decilitres(config, terms.output),
    )
    .record(control);
    economy.ledger.set(
        Field::StorageWanted,
        firm,
        plus(wanted, primary).record(control),
    );
}
