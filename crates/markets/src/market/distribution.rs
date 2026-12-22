use super::feedback::{Refusal, Refusals};
use super::rivals::{Contest, Rivals};
use crate::*;
use bad_econ_core::{
    system::Group,
    table::{ColumnMarker, Reading, Ref},
};
use bad_econ_domain::{
    Economy,
    codes::word_codes,
    enterprise::{CommercialNetworks, EnterpriseState, MerchantSite},
    position::PositionState,
};
use bad_econ_world::{
    business::{self, HandlingBatch, PriceQuote, ShiftBudget},
    columns::{TradeCells, cost_cell},
    stock::{each_good, stock_with_transit},
    tables::{ActorRow, ActorView, FirmRow, FirmView, Portfolios, actor, firm},
};
use eligibility::{Marketplace, Trader};

#[cube]
pub(crate) fn profitable_resale(
    market: &Marketplace<'_>,
    timetables: &routing::Timetables,
    buyer: &Trader,
    seller: &Trader,
    good: u32,
    quote: u32,
    trip: u32,
) -> bool {
    let request = routing::Delivery::new(buyer.row(), seller.row(), trip, good);
    let cost = routing::Shipment::new(market.config, timetables, &request).buyer_price(quote);
    buyer.row() != seller.row()
        && quote > 0
        && buyer
            .actor
            .code::<EnterpriseState>()
            .before(EnterpriseState::Liquidating)
        && seller
            .actor
            .code::<EnterpriseState>()
            .is(EnterpriseState::Operating)
        && cost < resale_ceiling(market.profiles, buyer, good)
}

#[cube]
pub(crate) fn resale_ceiling(profiles: &Profiles<Reading>, buyer: &Trader, good: u32) -> u32 {
    let actor = &buyer.actor;
    let ask = pricing::posted_price(profiles, buyer, good);
    let handling = ceildiv(
        actor.wage().extract(LOW_WORD) * actor.basic_labor_minutes().extract(LOW_WORD),
        max(actor.basic_output_ticks().extract(LOW_WORD), 1),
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
        market: &Marketplace<'_>,
        trader: &Trader,
        output: u32,
        good: u32,
        ask: u32,
    ) -> Self {
        let config = market.config;
        let firm = &trader.actor;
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
            && business::merchant(firm)
            && firm
                .code::<EnterpriseState>()
                .is(EnterpriseState::Operating)
        {
            let demand = trader.retail.retail_demand(each_good(good));
            let coverage = pricing::secondary_coverage(config, firm) + config.ring;
            let target = times(demand, coverage);
            let stock = firm.inventory(each_good(good));
            let reserve = select(
                target.faults.is_empty(),
                minimum(target.value, stock),
                stock,
            );
            let units = max(firm.output_ticks().extract(LOW_WORD), 1);
            let cost = cost_cell(firm, &trader.retail, output, good)
                .get::<Ticks>()
                .extract(LOW_WORD);
            let booked = select(cost == 0, market.tables.opening_price(good - 1), cost);
            let basis = plus(business::batch_payroll(firm), times32(booked, units));
            clearance.forecast_reserve = reserve;
            clearance.marked_down = basis.faults.is_empty() && lt(times32(ask, units), basis.value);
        }
        clearance
    }
}

#[cube]
pub(crate) fn flour_reserve(market: &Marketplace<'_>, trader: &Trader, good: u32) -> Ticks {
    let mut reserve = zero();
    if good == good_word(Good::Flour) {
        let output = market
            .profiles
            .at(Ref::beside(trader.actor.id()))
            .kind()
            .bits();
        let ask = trader
            .retail
            .retail_quote(each_good(good))
            .extract(LOW_WORD);
        let clearance = FlourClearance::new(market, trader, output, good, ask);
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
    contest: &Contest<'_>,
    firm: ActorView,
    retail: &mut FirmRow,
    good: u32,
    day: u32,
    group: &Group,
) {
    if business::merchant(&firm) && reviewing(firm.id().row(), day) {
        let rivals = Rivals::around(contest, &firm, good, group);
        if group.leader() {
            post_rivals(retail, &rivals, good);
        }
    }
}

#[cube]
fn post_rivals(retail: &mut FirmRow, rivals: &Rivals, good: u32) {
    let contested = rivals.count > 0 && rivals.delivered < u32::MAX;
    retail.set_retail_rival(
        each_good(good),
        ticks(select(contested, rivals.delivered, 0u32), 0),
    );
}

word_codes! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Shelf {
        Stocked = 0,
        SoldOut = 1 => SOLD_OUT_WORD,
        Empty = 2 => EMPTY_WORD,
    }
}

#[derive(CubeType)]
struct RetailVolumes {
    orders: Ticks,
    sold: Ticks,
    stock: Ticks,
    arriving: Ticks,
    target: Ticks,
    demand: Ticks,
    season: u32,
}

#[cube]
impl RetailVolumes {
    fn of(firm: &ActorView, retail: &FirmView, good: u32, target: Ticks, season: u32) -> Self {
        let at = each_good(good);
        RetailVolumes {
            orders: retail.retail_orders(at),
            sold: retail.retail_sold(at),
            stock: firm.inventory(at),
            arriving: firm.goods_transit(at),
            target,
            demand: retail.retail_demand(at),
            season,
        }
    }

    fn selling(&self, tables: &MarketTables, response: u32) -> u32 {
        let unfilled = positive(self.orders, self.sold);
        let excess = divide(positive(self.stock, self.target), max(self.season, 1));
        let raise = !lt(unfilled, excess);
        let magnitude = select(raise, minus(unfilled, excess), minus(excess, unfilled));
        let scaled =
            fraction_index(magnitude, maximum(self.demand, ticks(1, 0))) * response / POLICY_SCALE;
        tables.multiplier(select(
            raise,
            PRICE_INDEX_LIMIT + scaled,
            PRICE_INDEX_LIMIT - scaled,
        ))
    }

    fn discovering(&self, tables: &MarketTables, response: u32, price: u32, going: u32) -> u32 {
        let reach = PRICE_INDEX_LIMIT * response / POLICY_SCALE;
        let ratio = min(
            u64::cast_from(going) * u64::cast_from(PRICE_SCALE) / u64::cast_from(max(price, 1)),
            u64::cast_from(tables.multiplier(PRICE_INDEX_LIMIT + reach)),
        );
        let bounded = max(
            u32::cast_from(ratio),
            tables.multiplier(PRICE_INDEX_LIMIT - reach),
        );
        select(going > 0, bounded, PRICE_SCALE)
    }

    fn shelf(&self) -> Code<Shelf> {
        Code::<Shelf>::select(
            equal(self.stock, zero()),
            Code::<Shelf>::select(
                lt(self.arriving, positive(self.orders, self.sold)),
                Code::<Shelf>::of(Shelf::SoldOut),
                Code::<Shelf>::of(Shelf::Empty),
            ),
            Code::<Shelf>::of(Shelf::Stocked),
        )
    }

    fn multiplier(&self, tables: &MarketTables, response: u32, price: u32, going: u32) -> u32 {
        let selling = self.selling(tables, response);
        let discovering = self.discovering(tables, response, price, going);
        match self.shelf().bits() {
            Shelf::SOLD_OUT_WORD => max(selling, discovering),
            Shelf::EMPTY_WORD => discovering,
            _ => selling,
        }
    }
}

#[derive(CubeType)]
struct RetailTerms {
    output: u32,
    handling: Ticks,
}

#[cube]
impl RetailTerms {
    fn new(profiles: &Profiles<Reading>, firm: &ActorView, control: &mut [u32]) -> Self {
        RetailTerms {
            output: profiles.at(Ref::beside(firm.id())).kind().bits(),
            handling: CheckedTicks::ceiling_ratio(
                business::batch_payroll(firm),
                1,
                max(firm.output_ticks().extract(LOW_WORD), 1),
            )
            .record(control),
        }
    }

    fn going(&self, tables: &MarketTables, firm: &ActorView, retail: &FirmView, good: u32) -> u32 {
        let rival = retail.retail_rival(each_good(good)).extract(LOW_WORD);
        let booked = cost_cell(firm, retail, self.output, good)
            .get::<Ticks>()
            .extract(LOW_WORD);
        let supply = select(booked > 0, booked, tables.opening_price(good - 1));
        let handling = minimum(self.handling, ticks(comptime!(PRICE_LIMIT), 0)).extract(LOW_WORD);
        max(rival, min(supply + handling, comptime!(PRICE_LIMIT)))
    }

    fn reprice(
        &self,
        tables: &MarketTables,
        config: &EconomyConfig,
        firm: &ActorView,
        retail: &mut FirmRow,
        good: u32,
        volumes: &RetailVolumes,
    ) {
        let at = each_good(good);
        let price = retail.retail_quote(at).extract(LOW_WORD);
        let multiplier = volumes.multiplier(
            tables,
            config.price_response,
            price,
            self.going(tables, firm, &retail.view(), good),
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
        retail.set_retail_quote(
            at,
            ticks(select(price > 0, u32::cast_from(bounded), 0u32), 0),
        );
    }

    fn reprice_primary(
        &self,
        tables: &MarketTables,
        config: &EconomyConfig,
        firm: &mut ActorRow,
        retail: &FirmView,
        volumes: &RetailVolumes,
        control: &mut [u32],
    ) {
        let price = firm.price().extract(LOW_WORD);
        let going = self.going(tables, &firm.view(), retail, self.output);
        let multiplier = volumes.multiplier(tables, config.price_response, price, going);
        let quote = PriceQuote::of(&firm.view());
        quote.adjust(config, firm, multiplier, control);
    }
}

#[cube]
pub fn open_trading(
    tables: &MarketTables,
    profiles: &Profiles<Reading>,
    firm: &mut ActorRow,
    retail: &mut FirmRow,
    control: &mut [u32],
) {
    let terms = RetailTerms::new(profiles, &firm.view(), control);
    retail.set_prior_unfilled(zero());
    firm.set_business_revenue(zero());
    firm.set_primary_retail_unfilled(zero());
    for good in 1..Good::COUNT as u32 + 1 {
        retail.set_retail_orders(each_good(good), zero());
        let mut quote = retail
            .pick(firm::retail_quote::ID, good - 1)
            .or(good == terms.output, &firm.pick(actor::price::ID, 0u32));
        let posted = quote.get::<Ticks>().extract(LOW_WORD);
        let going = terms.going(tables, &firm.view(), &retail.view(), good);
        quote.set::<Ticks>(ticks(select(posted == 0, going, posted), 0));
    }
}

#[cube]
pub fn record(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    refusals: &Refusals,
    seller: &mut ActorRow,
    retail: &mut FirmRow,
    good: u32,
    control: &mut [u32],
) {
    let firm = seller.id().row();
    if firm < config.actors && !profiles.at(Ref::beside(seller.id())).kind().is_household() {
        let units = record_sales(profiles, seller, retail, good);
        if business::merchant(&seller.view()) {
            record_orders(profiles, refusals, seller, retail, good, units, control);
        }
    }
}

#[cube]
fn record_sales(
    profiles: &Profiles<Reading>,
    seller: &mut ActorRow,
    retail: &mut FirmRow,
    good: u32,
) -> Ticks {
    let selling = business::merchant(&seller.view())
        || profiles.at(Ref::beside(seller.id())).kind().bits() == good;
    let sales = seller.sales();
    let units = minus(sales, retail.prior_sales());
    retail.set_prior_sales(sales);
    if selling {
        retail.add_retail_sold(each_good(good), units);
    }
    units
}

#[cube]
fn record_orders(
    profiles: &Profiles<Reading>,
    refusals: &Refusals,
    seller: &mut ActorRow,
    retail: &mut FirmRow,
    good: u32,
    units: Ticks,
    control: &mut [u32],
) {
    let output = profiles.at(Ref::beside(seller.id())).kind().bits();
    let unfilled = refusals.live(Ref::<Refusal>::beside(seller.id())).units();
    let rejected = minus(unfilled, retail.prior_unfilled());
    if good == output {
        seller.add_primary_retail_unfilled(rejected);
    }
    retail.set_prior_unfilled(unfilled);
    let ordered = plus(units, rejected).record(control);
    retail.add_retail_orders(each_good(good), ordered);
    let price = TradeCells::of(profiles, &seller.view(), &retail.view(), good).price();
    let revenue = times(units, price).record(control);
    seller.add_business_revenue(revenue);
}

#[cube]
pub fn plan_shifts(
    portfolios: &Portfolios,
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &mut ActorRow,
    retail: &FirmView,
    day: u32,
    control: &mut [u32],
) -> Ticks {
    let batch = HandlingBatch::of(config, &firm.view());
    let mut demand = business::handling_demand(profiles, &firm.view(), retail, control);
    if comptime!(config.commercial_networks == CommercialNetworks::Enabled)
        && business::distributor(&firm.view())
    {
        let service = market::exchange::desks::staffing(
            config,
            portfolios,
            &firm.view(),
            retail,
            day,
            control,
        );
        demand = plus(demand, service).record(control);
    }
    let units = minimum(
        demand,
        business::daily_handling_capacity(config, profiles, &firm.view()),
    );
    let needed = CheckedTicks::ceiling_ratio(units, 1, batch.units).record(control);
    firm.set_labor_minutes(ticks(batch.minutes, 0));
    employment::post_wage(config, firm, control);
    let workers = max(profiles.at(Ref::beside(firm.id())).capacity(), 1);
    let budget = ShiftBudget::of(config, &firm.view(), control);
    let funded = divide(budget.cash, budget.pay);
    let batches = minimum(needed, funded).extract(LOW_WORD);
    let per_worker = clamp(ceildiv(batches, workers), 1, batch.longest);
    firm.set_labor_minutes(ticks(batch.minutes * per_worker, 0));
    firm.set_output_ticks(ticks(batch.units * per_worker, 0));
    minimum(
        ticks(ceildiv(batches, per_worker), 0),
        divide(funded, per_worker),
    )
}

#[cube]
pub fn close_trading(
    tables: &MarketTables,
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &mut ActorRow,
    retail: &mut FirmRow,
    day: u32,
    control: &mut [u32],
) {
    let terms = RetailTerms::new(profiles, &firm.view(), control);
    let coverage = pricing::MerchantCoverage::new(config, &firm.view(), day);
    let capacity = business::daily_handling_capacity(config, profiles, &firm.view());
    let mut wanted = zero();
    for good in 1..Good::COUNT as u32 + 1 {
        let at = each_good(good);
        let requested = retail.retail_orders(at);
        let sold = retail.retail_sold(at);
        let stock = firm.inventory(at);
        let observed = minimum(
            pricing::sensed_demand(config, requested, sold, stock, control),
            capacity,
        );
        let prior = retail.retail_demand(at);
        let forecast = blend(prior, observed, max(config.forecast_weight, 1), control);
        let demand = maximum(observed, forecast);
        retail.set_retail_demand(at, demand);
        if good != terms.output {
            let evidence = market::positions::PositionEvidence {
                demand,
                stock: stock_with_transit(&firm.view(), good).record(control),
                sold,
                price: retail.retail_quote(at).extract(LOW_WORD),
                cost: retail.retail_cost(at).extract(LOW_WORD),
                handling: minimum(terms.handling, ticks(comptime!(PRICE_LIMIT), 0))
                    .extract(LOW_WORD),
                review: market::positions::reviewing(firm.id().row(), good, day),
                dormant: market::positions::dormant(config, good),
                day,
            };
            let position = evidence.advance(market::positions::Position::of(&retail.view(), good));
            position.store(retail, good);
            let target = times(demand, coverage.secondary_days(good)).record(control);
            let restock = select(position.stocks(), positive(target, evidence.stock), zero());
            let space = times(restock, business::storage_decilitres(config, good)).record(control);
            wanted = plus(wanted, space).record(control);
            match position.state.bits() {
                PositionState::HOLDING_WORD => {}
                PositionState::LIQUIDATING_WORD => {
                    let volumes =
                        RetailVolumes::of(&firm.view(), &retail.view(), good, zero(), 0u32);
                    terms.reprice(tables, config, &firm.view(), retail, good, &volumes);
                }
                _ => {
                    let volumes = RetailVolumes::of(
                        &firm.view(),
                        &retail.view(),
                        good,
                        target,
                        coverage.season(good),
                    );
                    terms.reprice(tables, config, &firm.view(), retail, good, &volumes);
                }
            }
        }
    }
    let demand = retail.retail_demand(each_good(terms.output));
    let target = pricing::inventory_target(
        config,
        profiles,
        &firm.view(),
        terms.output,
        demand,
        day,
        control,
    );
    let volumes = RetailVolumes::of(
        &firm.view(),
        &retail.view(),
        terms.output,
        target,
        coverage.season(terms.output),
    );
    terms.reprice_primary(tables, config, firm, &retail.view(), &volumes, control);
    let held = stock_with_transit(&firm.view(), terms.output).record(control);
    let primary = times(
        positive(target, held),
        business::storage_decilitres(config, terms.output),
    )
    .record(control);
    firm.set_storage_wanted(plus(wanted, primary).record(control));
}
