use bad_econ_domain::railway::CART_BILLABLE_MINUTES_PER_UNIT_DAY;
use bad_econ_world::transport::Route;
use bad_econ_world::*;

#[cube]
pub fn rate(config: &EconomyConfig, days: u32) -> u32 {
    days * comptime!(CART_BILLABLE_MINUTES_PER_UNIT_DAY) * config.starting_wage
}

#[cube]
pub fn trip_rate(config: &EconomyConfig, distance: u32) -> u32 {
    rate(config, ceildiv(distance, config.shipment_speed))
}

#[derive(CubeType)]
pub struct FreightPayment {
    pub account: LedgerField,
    pub buyer_rate: u32,
}

#[cube]
impl FreightPayment {
    pub fn new(economy: &EconomyView<'_>, buyer: u32, distance: u32) -> Self {
        let prepaid = !economy.actors.kind(buyer).is_household();
        FreightPayment {
            account: LedgerField::either(
                prepaid,
                LedgerField::of(economy.ledger.config, Field::DeliveryEscrow),
                LedgerField::of(economy.ledger.config, Field::CartagePayable),
            ),
            buyer_rate: select(prepaid, trip_rate(economy.ledger.config, distance), 0),
        }
    }

    pub fn buyer_cost(&self, quantity: Ticks, quote: u32, control: &mut [u32]) -> Ticks {
        plus(
            times(quantity, quote).record(control),
            times(quantity, self.buyer_rate).record(control),
        )
        .record(control)
    }

    pub fn fare(config: &EconomyConfig, trip: u32, route: &Route) -> u32 {
        select(route.networked(), route.fee, trip_rate(config, trip))
    }
}

#[cube]
pub fn road_price(
    config: &EconomyConfig,
    control: &mut [u32],
    quote: Ticks,
    distance: u32,
    days: u32,
) -> Ticks {
    plus(quote, ticks(select(distance > 0, rate(config, days), 0), 0)).record(control)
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
