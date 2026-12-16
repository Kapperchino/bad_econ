use bad_econ_domain::railway::{
    CART_BILLABLE_MINUTES_PER_LOAD_DAY, CART_FEED_PER_SHIFT, CART_LOAD_UNITS,
    CART_MINUTES_PER_LOAD_DAY, MAXIMUM_CREW_CAPACITY,
};
use bad_econ_world::service::{Service, ServiceBook, going_price};
use bad_econ_world::transport::Route;
use bad_econ_world::*;

#[cube]
pub fn rate(config: &EconomyConfig, days: u32) -> u32 {
    ceildiv(
        days * going_price(config, comptime!(Service::Haulage)),
        comptime!(CART_LOAD_UNITS),
    )
}

#[cube]
pub fn deposit(config: &EconomyConfig, days: u32) -> u32 {
    ceildiv(
        days * comptime!(CART_BILLABLE_MINUTES_PER_LOAD_DAY) * config.starting_wage,
        comptime!(CART_LOAD_UNITS),
    )
}

#[cube]
pub fn charge(load: Ticks, days: u32, price: u32, control: &mut [u32]) -> Ticks {
    divide_up(
        times(times(load, days).record(control), price).record(control),
        comptime!(CART_LOAD_UNITS),
        control,
    )
}

#[cube]
pub fn affordable(funds: Ticks, days: u32, price: u32, control: &mut [u32]) -> Ticks {
    divide(
        times(funds, comptime!(CART_LOAD_UNITS)).record(control),
        max(days * price, 1),
    )
}

#[cube]
pub fn haul_minutes(unit_days: Ticks, control: &mut [u32]) -> Ticks {
    divide_up(
        times(unit_days, comptime!(CART_MINUTES_PER_LOAD_DAY)).record(control),
        comptime!(CART_LOAD_UNITS),
        control,
    )
}

#[cube]
pub fn haul_capacity(minutes: u32, days: u32) -> Ticks {
    divide(
        times32(minutes, comptime!(CART_LOAD_UNITS)),
        days * comptime!(CART_MINUTES_PER_LOAD_DAY),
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
pub fn feed_wanted(economy: &EconomyView<'_>, firm: u32, good: u32) -> Ticks {
    let carter =
        good == good_word(Good::Grain) && economy.actors.kind(firm).produces(Good::Railway);
    times32(
        select(
            carter,
            carting_crews(economy, firm) * comptime!(CART_FEED_PER_SHIFT),
            0u32,
        ),
        economy.ledger.config.coverage,
    )
}

#[cube]
pub fn feed(ledger: &Ledger<'_>, carter: u32) -> Ticks {
    positive(
        ledger.good_value(GoodAccount::Inventory, good_word(Good::Grain), carter),
        ledger.value(Field::GrainReserve, carter),
    )
}

#[cube]
pub fn fed_minutes(ledger: &Ledger<'_>, carter: u32) -> u32 {
    minimum(
        divide(
            times(feed(ledger, carter), comptime!(CART_MINUTES_PER_LOAD_DAY)).value,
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
                comptime!(CART_MINUTES_PER_LOAD_DAY),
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
pub fn trip_rate(config: &EconomyConfig, distance: u32) -> u32 {
    rate(config, ceildiv(distance, config.shipment_speed))
}

#[cube]
pub fn trip_deposit(config: &EconomyConfig, distance: u32) -> u32 {
    deposit(config, ceildiv(distance, config.shipment_speed))
}

#[cube]
pub fn route_fare(config: &EconomyConfig, trip: u32, route: &Route) -> u32 {
    select(route.networked(), route.fee, trip_rate(config, trip))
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
