use bad_econ_core::table::Reading;
use bad_econ_domain::arithmetic::PRICE_LIMIT;
use bad_econ_domain::codes::word_codes;
use bad_econ_domain::measures::GRAMS_PER_KILOGRAM;
use bad_econ_domain::railway::{
    CART_FEED_PER_SHIFT, CART_LOAD_KILOGRAMS, MAXIMUM_CREW_CAPACITY, MOST_CREWED_FIRMS,
};
use bad_econ_world::business::{input_ticks_of, merchant};
use bad_econ_world::columns::TradeCells;
use bad_econ_world::configuration::{CART_FREIGHT_TABLE_START, WAGON_FREIGHT_TABLE_START};
use bad_econ_world::service::{Service, ServiceBook, going_price, nominal_fare};
use bad_econ_world::stock::each_good;
use bad_econ_world::tables::{ActorView, FirmView};
use bad_econ_world::transport::Route;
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
fn consignee(profiles: &Profiles<Reading>, client: &ActorView) -> Code<Consignee> {
    let kind = profiles.at(Ref::beside(client.id())).kind();
    let business = Code::<Consignee>::select(
        merchant(client),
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
fn output_per_input(client: &ActorView, good: u32) -> u32 {
    let revenue = u64::cast_from(client.price().extract(LOW_WORD))
        * u64::cast_from(client.output_ticks().extract(LOW_WORD));
    let inputs = u64::cast_from(max(input_ticks_of(client, good), 1));
    u32::cast_from(min(
        quotient(revenue, inputs),
        comptime!(PRICE_LIMIT as u64),
    ))
}

#[cube]
pub fn worth(
    tables: &MarketTables,
    profiles: &Profiles<Reading>,
    client: &ActorView,
    retail: &FirmView,
    good: u32,
) -> u32 {
    let opening = tables.opening_price(good - 1);
    let value = match consignee(profiles, client).bits() {
        Consignee::MERCHANT_WORD => TradeCells::of(profiles, client, retail, good).price(),
        Consignee::PRODUCER_WORD => select(
            input_ticks_of(client, good) > 0,
            output_per_input(client, good),
            0u32,
        ),
        Consignee::CARTER_WORD => select(
            good == good_word(Good::Fodder),
            client.price().extract(LOW_WORD) / comptime!(CART_FEED_PER_SHIFT),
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
    CheckedTicks::ceiling_ratio_fixed(quantity, cart_grams(config, good), comptime!(GRAMS))
        .record(control)
}

#[cube]
pub fn rail_load(config: &EconomyConfig, good: u32, quantity: Ticks, control: &mut [u32]) -> Ticks {
    CheckedTicks::ceiling_ratio_fixed(quantity, wagon_grams(config, good), comptime!(GRAMS))
        .record(control)
}

#[cube]
pub fn load_rate(config: &EconomyConfig, days: u32) -> u32 {
    days * going_price(config, comptime!(Service::Haulage))
}

#[cube]
pub fn kilogram_rate(config: &EconomyConfig, days: u32) -> u32 {
    ceildiv(load_rate(config, days), comptime!(CART_LOAD_KILOGRAMS))
}

#[cube]
fn per_unit(value: u32, grams: u32, #[comptime] divisor: u32) -> u32 {
    minimum(
        CheckedTicks::ceiling_ratio_fixed(ticks(value, 0), grams, divisor).value,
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
        days * nominal_fare(config),
        cart_grams(config, good),
        comptime!(CART_GRAMS),
    )
}

#[cube]
pub fn prepaid(config: &EconomyConfig, good: u32, days: u32) -> u32 {
    min(deposit(config, good, days), rate(config, good, days))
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
    freight_charge(carried, price, control)
}

#[cube]
pub(crate) fn freight_charge(carried: Ticks, price: u32, control: &mut [u32]) -> Ticks {
    CheckedTicks::ceiling_ratio_fixed(carried, price, comptime!(CART_LOAD_KILOGRAMS))
        .record(control)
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
pub fn haul_minutes(config: &EconomyConfig, kilogram_days: Ticks, control: &mut [u32]) -> Ticks {
    CheckedTicks::ceiling_ratio_fixed(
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
pub fn most_crews(firms: u32) -> u32 {
    min(firms, comptime!(MOST_CREWED_FIRMS)) * comptime!(MAXIMUM_CREW_CAPACITY)
}

#[cube]
pub fn carting_crews(firm: &ActorView, firms: u32) -> u32 {
    firms + min(firm.demand().extract(LOW_WORD), most_crews(firms))
}

#[cube]
pub fn fed_crews(firm: &ActorView, firms: u32) -> u32 {
    minimum(
        divide(feed(firm), comptime!(CART_FEED_PER_SHIFT)),
        ticks(most_crews(firms), 0),
    )
    .extract(LOW_WORD)
}

#[cube]
pub fn feed_demand(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    firm: &ActorView,
    good: u32,
) -> Ticks {
    let profile = profiles.at(Ref::beside(firm.id()));
    let carter = good == good_word(Good::Fodder) && profile.kind().produces(Good::Railway);
    times32(
        select(
            carter,
            carting_crews(firm, profile.firms()) * comptime!(CART_FEED_PER_SHIFT),
            0u32,
        ),
        config.coverage,
    )
}

#[cube]
pub fn feed(carter: &ActorView) -> Ticks {
    carter.inventory(each_good(good_word(Good::Fodder)))
}

#[cube]
pub fn fed_minutes(config: &EconomyConfig, carter: &ActorView) -> u32 {
    minimum(
        divide(
            times(feed(carter), config.cart_minutes).value,
            comptime!(CART_FEED_PER_SHIFT),
        ),
        ticks(u32::MAX, 0),
    )
    .extract(LOW_WORD)
}

#[cube]
pub fn eaten(config: &EconomyConfig, carter: &ActorView, minutes: u32) -> Ticks {
    minimum(
        CheckedTicks::ceiling_ratio(
            ticks(minutes, 0),
            comptime!(CART_FEED_PER_SHIFT),
            config.cart_minutes,
        )
        .value,
        feed(carter),
    )
}

#[cube]
pub fn haulage_book(config: &EconomyConfig, firm: &ActorView) -> ServiceBook {
    let served = firm.cartage_minutes();
    let idle = min(
        firm.crew_minutes().extract(LOW_WORD),
        fed_minutes(config, firm),
    );
    ServiceBook::new(plus(served, ticks(idle, 0)).value, served, firm.unfilled())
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
pub fn trip_prepaid(config: &EconomyConfig, good: u32, distance: u32) -> u32 {
    prepaid(config, good, ceildiv(distance, config.shipment_speed))
}

#[cube]
pub fn route_fare(config: &EconomyConfig, good: u32, trip: u32, route: &Route) -> u32 {
    select(
        route.networked(),
        rail_fare(config, good, route.fee),
        trip_rate(config, good, trip),
    )
}
