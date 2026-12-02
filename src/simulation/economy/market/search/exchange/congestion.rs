use super::*;
use crate::domain::commerce::{
    FAILED_DAY, FAILED_GOOD, FAILED_PEER, FLOW_WORDS, RECOVERY_DAYS, SUPPLIER_FLOW,
};

#[cube]
pub(super) fn household_good(good: u32) -> bool {
    good == comptime!(Good::Grain as u32) || good == comptime!(Good::Bread as u32)
}

#[cube]
fn household_risk(config: &EconomyConfig, seller: u32) -> usize {
    request_mask(config) + (ceildiv(config.actors - config.first_firm, 256) * 8 + seller) as usize
}

#[cube]
fn account(config: &EconomyConfig, seller: u32, good: u32) -> usize {
    if seller < config.first_firm {
        let homes = (ceildiv(config.actors - config.first_firm, 256) * 256) as usize
            * comptime!(crate::domain::commerce::PORTFOLIO_WORDS);
        homes
            + seller as usize * comptime!(crate::domain::commerce::HOUSEHOLD_FLOW_WORDS)
            + u32::cast_from(good == comptime!(Good::Bread as u32)) as usize * comptime!(FLOW_WORDS)
    } else {
        relationships::portfolio(config, seller)
            + comptime!(SUPPLIER_FLOW)
            + (good - 1) as usize * comptime!(FLOW_WORDS)
    }
}

#[cube]
pub(super) fn observe(
    config: &EconomyConfig,
    seller: u32,
    good: u32,
    day: u32,
    shipped: Ticks,
    missing: Ticks,
    control: &[Atomic<u32>],
) {
    let at = account(config, seller, good);
    let requested = plus(shipped, missing).record(control);
    if !equal(requested, zero()) {
        config.commercial().portfolios[at].store(day);
        accumulate(&config.commercial().portfolios, at + 1, requested, control);
        accumulate(&config.commercial().portfolios, at + 3, shipped, control);
    }
}

#[cube]
fn forecast(
    config: &EconomyConfig,
    parameters: &EconomyParameters,
    seller: u32,
    stock: Ticks,
) -> u32 {
    let good = parameters.traded_good();
    let at = account(config, seller, good);
    let words = &config.commercial().portfolios;
    let day = parameters.day;
    let previous = words[at].load();
    let mut flow = Array::<u64>::new(2usize);
    for i in 0..2usize {
        let pos = at + 1 + 2 * i;
        let total = native(ticks(words[pos].load(), words[pos + 1].load()));
        flow[i] = total;
        if previous != day {
            let age = day - min(day, previous);
            let recent = select(age >= 64, 0u64, total >> u64::cast_from(min(age, 63)));
            words[pos].store(recent as u32);
            words[pos + 1].store((recent >> 32) as u32);
            flow[i] = recent;
        }
    }
    words[at].store(day);
    let mut risk = 0u32;
    if flow[0usize] > 0 {
        let demand = flow[0usize];
        let effective = min(min(native(stock), flow[1usize]), demand);
        let shift = u64::cast_from(10 - min(demand.leading_zeros(), 10));
        let rate = ((effective >> shift) * 1000) / max(demand >> shift, 1);
        risk = 1000 - min(rate as u32, 1000);
    }
    risk
}

#[cube]
pub(super) fn refresh_household(
    economy: &EconomyView<'_>,
    parameters: &EconomyParameters,
    seller: u32,
) {
    let config = economy.ledger.config;
    let good = parameters.traded_good();
    let at = account(config, seller, good);
    let history = &config.commercial().portfolios;
    let mut risk = 0u32;
    if history[at + 1].load() != 0 || history[at + 2].load() != 0 {
        let supply = index::Supply::new(economy, seller, good);
        risk = forecast(
            config,
            parameters,
            seller,
            select(supply.offered, supply.available, zero()),
        );
    }
    config.price_table[household_risk(config, seller)].store(risk);
}

#[cube]
pub(in crate::simulation::economy::market::search) fn supply(
    economy: &EconomyView<'_>,
    seller: u32,
    good: u32,
) -> index::Supply {
    let config = economy.ledger.config;
    let mut supply = index::Supply {
        quote: 0u32,
        available: zero(),
        offered: false,
        producer: false,
    };
    if seller < config.first_firm {
        let local = index::Supply::new(economy, seller, good);
        supply.quote = local.quote;
        supply.available = local.available;
        supply.offered = local.offered;
        supply.producer = local.producer;
    } else {
        let flags = read(config, seller, comptime!(Column::LiveFlags));
        supply.quote = read(config, seller, comptime!(Column::LiveAsk));
        supply.available = ticks(
            read(config, seller, comptime!(Column::LiveStockLow)),
            read(config, seller, comptime!(Column::LiveStockHigh)),
        );
        supply.offered = flags & 1 != 0;
        supply.producer = flags & 2 != 0;
    }
    supply
}

#[cube]
pub(super) fn refresh(economy: &EconomyView<'_>, parameters: &EconomyParameters, seller: u32) {
    let config = economy.ledger.config;
    let good = parameters.traded_good();
    let day = parameters.day;
    let words = &config.commercial().portfolios;
    let supply = index::Supply::new(economy, seller, good);
    let stock = select(supply.offered, supply.available, zero());
    let risk = forecast(config, parameters, seller, stock);
    write(config, seller, risk, comptime!(Column::SupplierRisk));
    write(config, seller, supply.quote, comptime!(Column::LiveAsk));
    write(
        config,
        seller,
        supply.available.extract(LOW_WORD),
        comptime!(Column::LiveStockLow),
    );
    write(
        config,
        seller,
        supply.available.extract(HIGH_WORD),
        comptime!(Column::LiveStockHigh),
    );
    write(
        config,
        seller,
        u32::cast_from(supply.offered) | u32::cast_from(supply.producer) << 1,
        comptime!(Column::LiveFlags),
    );
    let book = relationships::portfolio(config, seller);
    let date = words[book + comptime!(FAILED_DAY)].load();
    let age = min(day + 1 - min(day + 1, date), comptime!(RECOVERY_DAYS));
    let household = select(
        date > 0 && words[book + comptime!(FAILED_GOOD)].load() == good,
        words[book + comptime!(FAILED_PEER)].load(),
        u32::MAX,
    );
    write(config, seller, household, comptime!(Column::HouseholdPeer));
    write(
        config,
        seller,
        1000 - age * 1000 / comptime!(RECOVERY_DAYS),
        comptime!(Column::HouseholdRisk),
    );
}

#[cube]
pub(in crate::simulation::economy) fn risk(config: &EconomyConfig, buyer: u32, seller: u32) -> u32 {
    let mut loss = 0u32;
    if seller >= config.first_firm && seller < config.actors {
        loss = read(config, seller, comptime!(Column::SupplierRisk));
    } else if seller < config.first_firm {
        loss = config.price_table[household_risk(config, seller)].load();
        if seller == read(config, buyer, comptime!(Column::HouseholdPeer)) {
            loss = max(loss, read(config, buyer, comptime!(Column::HouseholdRisk)));
        }
    }
    min(loss, 1000)
}

#[cube]
pub(in crate::simulation::economy) fn expected(amount: Ticks, risk: u32) -> Ticks {
    let retention = 1000 - min(risk, 1000);
    let mut result = amount;
    if risk > 0 {
        let units = amount.extract(LOW_WORD);
        if amount.extract(HIGH_WORD) == 0 {
            result = ticks(
                (units / 1000) * retention + ((units % 1000) * retention) / 1000,
                0,
            );
        } else {
            result = ratio_fixed(amount, retention, 1000u32).value;
        }
    }
    result
}

#[cube]
pub(in crate::simulation::economy) fn risk_price(price: Ticks, risk: u32) -> Ticks {
    let raw = u64::cast_from(price.extract(LOW_WORD));
    ticks(
        min(
            raw + raw * u64::cast_from(risk) / 1000,
            u64::cast_from(u32::MAX),
        ) as u32,
        0,
    )
}
