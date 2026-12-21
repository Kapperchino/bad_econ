use crate::*;
use bad_econ_domain::RetailAccount;
use bad_econ_world::policy::MATCHING_ROUNDS;

const SHARE_SCALE: u32 = 1_000_000;

#[cube]
fn earmarked_field(config: &EconomyConfig, good: u32) -> LedgerField {
    LedgerField::retail(config, good, comptime!(RetailAccount::Earmarked))
}

#[cube]
pub fn stock_target(
    economy: &EconomyView<'_>,
    control: &mut [u32],
    firm: u32,
    good: u32,
    day: u32,
) -> Ticks {
    let ledger = &economy.ledger;
    let config = ledger.config;
    let output = economy.profiles.at(Ref::new(firm)).kind().bits();
    if good == output {
        let forecast = maximum(ledger.value(Field::Demand, firm), ticks(1, 0));
        pricing::FirmPricing::new(firm, output).distributor_target(control, economy, forecast, day)
    } else {
        let position = market::positions::Position::load(ledger, firm, good);
        let demand = ledger.value_at(
            LedgerField::retail(config, good, comptime!(RetailAccount::Demand)),
            firm,
        );
        let coverage = pricing::MerchantCoverage::new(ledger, firm, day);
        select(
            position.stocks(),
            times(demand, coverage.secondary_days(good)).record(control),
            zero(),
        )
    }
}

#[cube]
fn claim(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    control: &mut [u32],
    firm: u32,
    good: u32,
    day: u32,
) -> u64 {
    let target = stock_target(economy, control, firm, good, day);
    let held = economy
        .ledger
        .stock_with_transit(good, firm)
        .record(control);
    restocking_cost(
        tables,
        economy,
        control,
        firm,
        good,
        positive(target, held),
        1u32,
    )
}

#[cube]
pub fn restocking_cost(
    tables: &MarketTables,
    economy: &EconomyView<'_>,
    control: &mut [u32],
    firm: u32,
    good: u32,
    want: Ticks,
    visits: u32,
) -> u64 {
    let ledger = &economy.ledger;
    let config = ledger.config;
    let output = economy.profiles.at(Ref::new(firm)).kind().bits();
    let booked = ledger.number_at(pricing::cost_field(config, output, good), firm);
    let price = pricing::posted_price(economy, firm, good);
    let expected = u32::cast_from(
        u64::cast_from(price) * u64::cast_from(POLICY_SCALE)
            / u64::cast_from(POLICY_SCALE + ledger.number(Field::RetailMargin, firm)),
    );
    let quoted = select(price == 0, tables.opening_price(good - 1), expected);
    let cost = max(select(booked == 0, quoted, booked), 1);
    let daily = select(
        good == output,
        ledger.value(Field::Demand, firm),
        ledger.value_at(
            LedgerField::retail(config, good, comptime!(RetailAccount::Demand)),
            firm,
        ),
    );
    let gap = native(times(want, cost).record(control));
    let turnover = native(times(daily, cost).record(control)) * u64::cast_from(visits);
    min(gap, turnover)
}

#[cube]
pub fn earmark(
    tables: &MarketTables,
    economy: &mut EconomyView<'_>,
    control: &mut [u32],
    firm: u32,
    day: u32,
) {
    let mut later = 0u64;
    for step in 0..Good::COUNT as u32 {
        let good = Good::COUNT as u32 - step;
        let own = claim(tables, &*economy, control, firm, good, day);
        let total = own + later;
        let shift = select(total > comptime!(1u64 << 40), 20u64, 0u64);
        let share = (later >> shift) * u64::cast_from(SHARE_SCALE) / max(total >> shift, 1);
        let config = economy.ledger.config;
        economy
            .ledger
            .set_number_at(earmarked_field(config, good), firm, u32::cast_from(share));
        later += own;
    }
}

#[cube]
pub fn spendable(
    ledger: &Ledger<'_>,
    control: &mut [u32],
    firm: u32,
    good: u32,
    power: Ticks,
    visits: u32,
) -> Ticks {
    let share = min(
        ledger.number_at(earmarked_field(ledger.config, good), firm),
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
