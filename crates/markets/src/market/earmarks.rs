use crate::market::eligibility::{Marketplace, Trader};
use crate::*;
use bad_econ_world::{
    columns::cost_cell,
    policy::MATCHING_ROUNDS,
    stock::{each_good, stock_with_transit},
    tables::{FirmRow, FirmView},
};

const SHARE_SCALE: u32 = 1_000_000;

#[cube]
pub fn stock_target(
    config: &EconomyConfig,
    profiles: &Profiles<Reading>,
    trader: &Trader,
    good: u32,
    day: u32,
    control: &mut [u32],
) -> Ticks {
    let firm = &trader.actor;
    let output = profiles.at(Ref::beside(firm.id())).kind().bits();
    if good == output {
        let firms = profiles.at(Ref::beside(firm.id())).firms();
        let forecast = maximum(firm.demand(), ticks(firms, 0));
        pricing::distributor_target(config, profiles, firm, output, forecast, day, control)
    } else {
        let position = market::positions::Position::of(&trader.retail, good);
        let demand = trader.retail.retail_demand(each_good(good));
        let coverage = pricing::MerchantCoverage::new(config, firm, day);
        select(
            position.stocks(),
            times(demand, coverage.secondary_days(good)).record(control),
            zero(),
        )
    }
}

#[cube]
fn claim(
    market: &Marketplace<'_>,
    trader: &Trader,
    good: u32,
    day: u32,
    control: &mut [u32],
) -> u64 {
    let target = stock_target(market.config, market.profiles, trader, good, day, control);
    let held = stock_with_transit(&trader.actor, good).record(control);
    restocking_cost(market, trader, good, positive(target, held), 1u32, control)
}

#[cube]
pub fn restocking_cost(
    market: &Marketplace<'_>,
    trader: &Trader,
    good: u32,
    want: Ticks,
    visits: u32,
    control: &mut [u32],
) -> u64 {
    let firm = &trader.actor;
    let retail = &trader.retail;
    let output = market.kind(firm).bits();
    let booked = cost_cell(firm, retail, output, good)
        .get::<Ticks>()
        .extract(LOW_WORD);
    let price = pricing::posted_price(market.profiles, trader, good);
    let expected = u32::cast_from(quotient(
        u64::cast_from(price) * u64::cast_from(POLICY_SCALE),
        u64::cast_from(POLICY_SCALE + firm.retail_margin().extract(LOW_WORD)),
    ));
    let quoted = select(price == 0, market.tables.opening_price(good - 1), expected);
    let cost = max(select(booked == 0, quoted, booked), 1);
    let daily = select(
        good == output,
        firm.demand(),
        retail.retail_demand(each_good(good)),
    );
    let gap = native(times(want, cost).record(control));
    let turnover = native(times(daily, cost).record(control)) * u64::cast_from(visits);
    min(gap, turnover)
}

#[cube]
pub fn earmark_restocking(
    market: &Marketplace<'_>,
    trader: &Trader,
    retail: &mut FirmRow,
    day: u32,
    control: &mut [u32],
) {
    let mut later = 0u64;
    for step in 0..Good::COUNT as u32 {
        let good = Good::COUNT as u32 - step;
        let own = claim(market, trader, good, day, control);
        let total = own + later;
        let shift = select(total > comptime!(1u64 << 40), 20u64, 0u64);
        let share = quotient(
            (later >> shift) * u64::cast_from(SHARE_SCALE),
            max(total >> shift, 1),
        );
        retail.set_retail_earmarked(each_good(good), ticks(u32::cast_from(share), 0));
        later += own;
    }
}

#[cube]
pub fn spendable(
    retail: &FirmView,
    good: u32,
    power: Ticks,
    visits: u32,
    control: &mut [u32],
) -> Ticks {
    let share = min(
        retail.retail_earmarked(each_good(good)).extract(LOW_WORD),
        SHARE_SCALE,
    );
    let mut kept = power;
    for _ in 0..visits {
        kept = ratio(kept, share, SHARE_SCALE).record(control);
    }
    positive(power, kept)
}

#[cube]
pub fn restocking_visits(parameters: &EconomyParameters) -> u32 {
    let good = parameters.traded_good();
    let staple = good == good_word(Good::Grain)
        || good == good_word(Good::Flour)
        || good == good_word(Good::Bread)
        || good == good_word(Good::Coal)
        || good == good_word(Good::Wood);
    select(
        staple && parameters.matching_round == 0,
        comptime!(MATCHING_ROUNDS as u32 - 1),
        1u32,
    )
}
