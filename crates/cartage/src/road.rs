use bad_econ_domain::arithmetic::PRICE_LIMIT;
use bad_econ_domain::codes::word_codes;
use bad_econ_domain::measures::GRAMS_PER_KILOGRAM;
use bad_econ_domain::railway::{CART_FEED_PER_SHIFT, CART_LOAD_KILOGRAMS, MAXIMUM_CREW_CAPACITY};
use bad_econ_world::columns::{TradeFields, input_ticks_of};
use bad_econ_world::configuration::{CART_FREIGHT_TABLE_START, WAGON_FREIGHT_TABLE_START};
use bad_econ_world::service::{Service, ServiceBook, going_price};
use bad_econ_world::transport::{OperatorDemand, Route};
use bad_econ_world::*;

const GRAMS: u32 = GRAMS_PER_KILOGRAM;
const CART_GRAMS: u32 = CART_LOAD_KILOGRAMS * GRAMS_PER_KILOGRAM;

word_codes! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Consignee {
        Household = 0,
        Merchant = 1 => MERCHANT_WORD,
        Producer = 2 => PRODUCER_WORD,
        Carter = 3 => CARTER_WORD,
    }
}

#[cube]
fn consignee(economy: &EconomyView<'_>, client: u32) -> Code<Consignee> {
    let kind = economy.profiles.at(Ref::new(client)).kind();
    let business = Code::<Consignee>::select(
        firms::merchant(&economy.ledger, client),
        Code::<Consignee>::of(Consignee::Merchant),
        Code::<Consignee>::of(Consignee::Producer),
    );
    let firm = Code::<Consignee>::select(
        kind.produces(Good::Railway),
        Code::<Consignee>::of(Consignee::Carter),
        business,
    );
    Code::<Consignee>::select(
        kind.is_household(),
        Code::<Consignee>::of(Consignee::Household),
        firm,
    )
}

#[cube]
fn output_per_input(ledger: &Ledger<'_>, client: u32, good: u32) -> u32 {
    let revenue = u64::cast_from(ledger.number(Field::Price, client))
        * u64::cast_from(ledger.number(Field::OutputTicks, client));
    let inputs = u64::cast_from(max(input_ticks_of(ledger, client, good), 1));
    u32::cast_from(min(revenue / inputs, comptime!(PRICE_LIMIT as u64)))
}

#[cube]
pub fn worth(tables: &MarketTables, economy: &EconomyView<'_>, client: u32, good: u32) -> u32 {
    let ledger = &economy.ledger;
    let opening = tables.opening_price(good - 1);
    let value = match consignee(economy, client).bits() {
        Consignee::MERCHANT_WORD => ledger.number_at(
            TradeFields::new(economy.profiles, ledger.config, client, good).price,
            client,
        ),
        Consignee::PRODUCER_WORD => select(
            input_ticks_of(ledger, client, good) > 0,
            output_per_input(ledger, client, good),
            0u32,
        ),
        Consignee::CARTER_WORD => select(
            good == good_word(Good::Fodder),
            ledger.number(Field::Price, client) / comptime!(CART_FEED_PER_SHIFT),
            0u32,
        ),
        _ => 0u32,
    };
    select(value > 0, value, opening)
}

#[cube]
pub fn load_day_value(worth: Ticks, kilogram_days: Ticks) -> u32 {
    let load_days = minimum(kilogram_days, ticks(u32::MAX, 0)).extract(LOW_WORD);
    minimum(
        ratio(worth, comptime!(CART_LOAD_KILOGRAMS), max(load_days, 1)).value,
        ticks(comptime!(PRICE_LIMIT), 0),
    )
    .extract(LOW_WORD)
}

#[cube]
pub fn cart_grams(config: &EconomyConfig, good: u32) -> u32 {
    config
        .market
        .at(Ref::new(
            comptime!(CART_FREIGHT_TABLE_START as u32) + good - 1,
        ))
        .value()
}

#[cube]
pub fn wagon_grams(config: &EconomyConfig, good: u32) -> u32 {
    config
        .market
        .at(Ref::new(
            comptime!(WAGON_FREIGHT_TABLE_START as u32) + good - 1,
        ))
        .value()
}

#[cube]
pub fn freight_load(
    config: &EconomyConfig,
    good: u32,
    quantity: Ticks,
    control: &mut [u32],
) -> Ticks {
    CheckedTicks::ceiling_ratio(quantity, cart_grams(config, good), comptime!(GRAMS))
        .record(control)
}

#[cube]
pub fn rail_load(config: &EconomyConfig, good: u32, quantity: Ticks, control: &mut [u32]) -> Ticks {
    CheckedTicks::ceiling_ratio(quantity, wagon_grams(config, good), comptime!(GRAMS))
        .record(control)
}

#[cube]
pub fn load_rate(config: &EconomyConfig, days: u32) -> u32 {
    days * max(
        going_price(config, comptime!(Service::Haulage)),
        billable_minutes(config) * config.starting_wage,
    )
}

#[cube]
pub fn kilogram_rate(config: &EconomyConfig, days: u32) -> u32 {
    ceildiv(load_rate(config, days), comptime!(CART_LOAD_KILOGRAMS))
}

#[cube]
fn per_unit(value: u32, grams: u32, divisor: u32) -> u32 {
    minimum(
        CheckedTicks::ceiling_ratio(ticks(value, 0), grams, divisor).value,
        ticks(u32::MAX, 0),
    )
    .extract(LOW_WORD)
}

#[cube]
pub fn rate(config: &EconomyConfig, good: u32, days: u32) -> u32 {
    per_unit(
        load_rate(config, days),
        cart_grams(config, good),
        comptime!(CART_GRAMS),
    )
}

#[cube]
pub fn rail_fare(config: &EconomyConfig, good: u32, fee: u32) -> u32 {
    per_unit(fee, wagon_grams(config, good), comptime!(GRAMS))
}

#[cube]
pub fn road_cost(config: &EconomyConfig, good: u32, days: u32) -> Ticks {
    divide(
        times32(load_rate(config, days), cart_grams(config, good)),
        comptime!(CART_LOAD_KILOGRAMS),
    )
}

#[cube]
pub fn rail_cost(config: &EconomyConfig, good: u32, fee: u32) -> Ticks {
    times32(fee, wagon_grams(config, good))
}

#[cube]
pub fn deposit(config: &EconomyConfig, good: u32, days: u32) -> u32 {
    per_unit(
        days * billable_minutes(config) * config.starting_wage,
        cart_grams(config, good),
        comptime!(CART_GRAMS),
    )
}

#[cube]
pub fn charge(
    config: &EconomyConfig,
    good: u32,
    load: Ticks,
    days: u32,
    price: u32,
    control: &mut [u32],
) -> Ticks {
    let carried = freight_load(config, good, times(load, days).record(control), control);
    CheckedTicks::ceiling_ratio(carried, price, comptime!(CART_LOAD_KILOGRAMS)).record(control)
}

#[cube]
pub fn affordable(
    config: &EconomyConfig,
    good: u32,
    funds: Ticks,
    days: u32,
    price: u32,
    control: &mut [u32],
) -> Ticks {
    let kilograms =
        ratio(funds, comptime!(CART_LOAD_KILOGRAMS), max(days * price, 1)).record(control);
    ratio(kilograms, comptime!(GRAMS), cart_grams(config, good)).record(control)
}

#[cube]
pub fn billable_minutes(config: &EconomyConfig) -> u32 {
    config.cart_minutes * 3 / 2
}

#[cube]
pub fn haul_minutes(config: &EconomyConfig, kilogram_days: Ticks, control: &mut [u32]) -> Ticks {
    CheckedTicks::ceiling_ratio(
        kilogram_days,
        config.cart_minutes,
        comptime!(CART_LOAD_KILOGRAMS),
    )
    .record(control)
}

#[cube]
pub fn haul_capacity(config: &EconomyConfig, good: u32, minutes: u32, days: u32) -> Ticks {
    divide(
        divide(
            times32(minutes, comptime!(CART_GRAMS)),
            cart_grams(config, good),
        ),
        max(days * config.cart_minutes, 1),
    )
}

#[cube]
pub fn carting_crews(economy: &EconomyView<'_>, firm: u32) -> u32 {
    1 + min(
        economy.ledger.number(Field::Demand, firm),
        comptime!(MAXIMUM_CREW_CAPACITY),
    )
}

#[cube]
pub fn fed_crews(ledger: &Ledger<'_>, firm: u32) -> u32 {
    minimum(
        divide(feed(ledger, firm), comptime!(CART_FEED_PER_SHIFT)),
        ticks(comptime!(MAXIMUM_CREW_CAPACITY), 0),
    )
    .extract(LOW_WORD)
}

#[cube]
pub fn feed_demand(economy: &EconomyView<'_>, firm: u32, good: u32) -> OperatorDemand {
    let carter = good == good_word(Good::Fodder)
        && economy
            .profiles
            .at(Ref::new(firm))
            .kind()
            .produces(Good::Railway);
    OperatorDemand::running(times32(
        select(
            carter,
            carting_crews(economy, firm) * comptime!(CART_FEED_PER_SHIFT),
            0u32,
        ),
        economy.ledger.config.coverage,
    ))
}

#[cube]
pub fn feed(ledger: &Ledger<'_>, carter: u32) -> Ticks {
    ledger.good_value(GoodAccount::Inventory, good_word(Good::Fodder), carter)
}

#[cube]
pub fn fed_minutes(ledger: &Ledger<'_>, carter: u32) -> u32 {
    minimum(
        divide(
            times(feed(ledger, carter), ledger.config.cart_minutes).value,
            comptime!(CART_FEED_PER_SHIFT),
        ),
        ticks(u32::MAX, 0),
    )
    .extract(LOW_WORD)
}

#[cube]
pub fn eaten(ledger: &Ledger<'_>, carter: u32, minutes: u32) -> Ticks {
    minimum(
        ticks(
            ceildiv(
                minutes * comptime!(CART_FEED_PER_SHIFT),
                ledger.config.cart_minutes,
            ),
            0,
        ),
        feed(ledger, carter),
    )
}

#[cube]
pub fn haulage_book(economy: &EconomyView<'_>, firm: u32) -> ServiceBook {
    let ledger = &economy.ledger;
    let served = ledger.value(Field::CartageMinutes, firm);
    let idle = min(
        ledger.number(Field::CrewMinutes, firm),
        fed_minutes(ledger, firm),
    );
    ServiceBook::new(
        plus(served, ticks(idle, 0)).value,
        served,
        ledger.value(Field::Unfilled, firm),
    )
}

#[cube]
pub fn trip_rate(config: &EconomyConfig, good: u32, distance: u32) -> u32 {
    rate(config, good, ceildiv(distance, config.shipment_speed))
}

#[cube]
pub fn trip_deposit(config: &EconomyConfig, good: u32, distance: u32) -> u32 {
    deposit(config, good, ceildiv(distance, config.shipment_speed))
}

#[cube]
pub fn route_fare(config: &EconomyConfig, good: u32, trip: u32, route: &Route) -> u32 {
    select(
        route.networked(),
        rail_fare(config, good, route.fee),
        trip_rate(config, good, trip),
    )
}

#[cube]
pub fn waiting_field(config: &EconomyConfig, good: u32, days: u32) -> LedgerField {
    LedgerField::awaiting(config, good - 1, days)
}

#[cube]
pub fn booking_field(
    config: &EconomyConfig,
    good: u32,
    day: u32,
    days: u32,
    distance: u32,
) -> LedgerField {
    LedgerField::either(
        distance == 0,
        LedgerField::shipment(config, good - 1, (day + days) % config.ring),
        waiting_field(config, good, days),
    )
}
