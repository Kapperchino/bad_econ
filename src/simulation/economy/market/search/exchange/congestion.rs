use super::*;
use crate::domain::commerce::{
    FAILED_DAY, FAILED_GOOD, FAILED_PEER, FLOW_WORDS, RECOVERY_DAYS, SUPPLIER_FLOW,
};

const RISK_SCALE: u32 = 1000;
const LIVE_OFFERED: u32 = 1;
const PRODUCER_SHIFT: u32 = 1;
const LIVE_PRODUCER: u32 = LIVE_OFFERED << PRODUCER_SHIFT;

#[cube]
pub(super) fn household_good(good: u32) -> bool {
    good == good_word(Good::Grain) || good == good_word(Good::Bread)
}

#[cube]
fn household_risk(config: &EconomyConfig, seller: u32) -> usize {
    PriceTable::new(config).household_risk(seller)
}

#[cube]
fn account(config: &EconomyConfig, seller: u32, good: u32) -> usize {
    if seller < config.first_firm {
        let homes = (ceildiv(config.actors - config.first_firm, 256) * 256) as usize
            * comptime!(crate::domain::commerce::PORTFOLIO_WORDS);
        homes
            + seller as usize * comptime!(crate::domain::commerce::HOUSEHOLD_FLOW_WORDS)
            + u32::cast_from(good == good_word(Good::Bread)) as usize * comptime!(FLOW_WORDS)
    } else {
        relationships::portfolio(config, seller)
            + comptime!(SUPPLIER_FLOW)
            + (good - 1) as usize * comptime!(FLOW_WORDS)
    }
}

#[cube]
pub(super) fn observe(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    seller: u32,
    good: u32,
    day: u32,
    requested: &Wide,
    shipped: &Wide,
    control: &mut [u32],
) {
    if seller < config.actors && (requested.value != 0 || requested.overflow != 0) {
        let at = account(config, seller, good);
        let words = &mut tables.commercial_mut().portfolios;
        let demand = requested.onto(load_tick_pair(&*words, at, 1usize));
        let delivered = shipped.onto(load_tick_pair(&*words, at, 3usize));
        words[at] = day;
        store_tick_pair(words, at, 1usize, demand.value);
        store_tick_pair(words, at, 3usize, delivered.value);
        demand.faults.record(control);
        delivered.faults.record(control);
    }
}

#[cube]
fn forecast(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    parameters: &EconomyParameters,
    seller: u32,
    stock: Ticks,
) -> u32 {
    let good = parameters.traded_good();
    let at = account(config, seller, good);
    let words = &mut tables.commercial_mut().portfolios;
    let day = parameters.day;
    let previous = words[at];
    let mut flow = Array::<u64>::new(2usize);
    for i in 0..2usize {
        let pos = at + 1 + 2 * i;
        let total = native(ticks(words[pos], words[pos + 1]));
        flow[i] = total;
        if previous != day {
            let age = day - min(day, previous);
            let recent = select(age >= 64, 0u64, total >> u64::cast_from(min(age, 63)));
            words[pos] = recent as u32;
            words[pos + 1] = (recent >> 32) as u32;
            flow[i] = recent;
        }
    }
    words[at] = day;
    let mut risk = 0u32;
    if flow[0usize] > 0 {
        let demand = flow[0usize];
        let effective = min(min(native(stock), flow[1usize]), demand);
        let shift = u64::cast_from(10 - min(demand.leading_zeros(), 10));
        let rate = ((effective >> shift) * (RISK_SCALE as u64)) / max(demand >> shift, 1);
        risk = RISK_SCALE - min(rate as u32, RISK_SCALE);
    }
    risk
}

#[cube]
pub(super) fn refresh_household(
    tables: &mut MarketTables,
    economy: &EconomyView<'_>,
    parameters: &EconomyParameters,
    seller: u32,
) {
    let config = economy.ledger.config;
    let good = parameters.traded_good();
    let at = account(config, seller, good);
    let history = &tables.commercial().portfolios;
    let mut risk = 0u32;
    if history[at + 1] != 0 || history[at + 2] != 0 {
        let supply = index::Supply::new(tables, economy, seller, good);
        risk = forecast(
            config,
            tables,
            parameters,
            seller,
            select(supply.offered, supply.available, zero()),
        );
    }
    tables.price_table[household_risk(config, seller)] = risk;
}

#[cube]
pub(in crate::simulation::economy::market::search) fn supply(
    tables: &MarketTables,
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
        let local = index::Supply::new(tables, economy, seller, good);
        supply.quote = local.quote;
        supply.available = local.available;
        supply.offered = local.offered;
        supply.producer = local.producer;
    } else {
        let flags = read(config, tables, seller, comptime!(Column::LiveFlags));
        supply.quote = read(config, tables, seller, comptime!(Column::LiveAsk));
        supply.available = read_wide(config, tables, seller, comptime!(WideColumn::LiveStock));
        supply.offered = flags & LIVE_OFFERED != 0;
        supply.producer = flags & LIVE_PRODUCER != 0;
    }
    supply
}

#[cube]
pub(super) fn refresh(
    tables: &mut MarketTables,
    economy: &EconomyView<'_>,
    parameters: &EconomyParameters,
    seller: u32,
) {
    let config = economy.ledger.config;
    let good = parameters.traded_good();
    let day = parameters.day;
    let supply = index::Supply::new(tables, economy, seller, good);
    let stock = select(supply.offered, supply.available, zero());
    let risk = forecast(config, tables, parameters, seller, stock);
    write(
        config,
        tables,
        seller,
        risk,
        comptime!(Column::SupplierRisk),
    );
    write(
        config,
        tables,
        seller,
        supply.quote,
        comptime!(Column::LiveAsk),
    );
    write_wide(
        config,
        tables,
        seller,
        supply.available,
        comptime!(WideColumn::LiveStock),
    );
    write(
        config,
        tables,
        seller,
        u32::cast_from(supply.offered) | u32::cast_from(supply.producer) << PRODUCER_SHIFT,
        comptime!(Column::LiveFlags),
    );
    let book = relationships::portfolio(config, seller);
    let words = &tables.commercial().portfolios;
    let date = words[book + comptime!(FAILED_DAY)];
    let age = min(day + 1 - min(day + 1, date), comptime!(RECOVERY_DAYS));
    let household = select(
        date > 0 && words[book + comptime!(FAILED_GOOD)] == good,
        words[book + comptime!(FAILED_PEER)],
        no_actor(),
    );
    write(
        config,
        tables,
        seller,
        household,
        comptime!(Column::HouseholdPeer),
    );
    write(
        config,
        tables,
        seller,
        RISK_SCALE - age * RISK_SCALE / comptime!(RECOVERY_DAYS),
        comptime!(Column::HouseholdRisk),
    );
}

#[cube]
pub(in crate::simulation::economy) fn risk(
    config: &EconomyConfig,
    tables: &MarketTables,
    buyer: u32,
    seller: u32,
) -> u32 {
    let mut loss = 0u32;
    if seller >= config.first_firm && seller < config.actors {
        loss = read(config, tables, seller, comptime!(Column::SupplierRisk));
    } else if seller < config.first_firm {
        loss = tables.price_table[household_risk(config, seller)];
        if seller == read(config, tables, buyer, comptime!(Column::HouseholdPeer)) {
            loss = max(
                loss,
                read(config, tables, buyer, comptime!(Column::HouseholdRisk)),
            );
        }
    }
    min(loss, RISK_SCALE)
}

#[cube]
pub(in crate::simulation::economy) fn expected(amount: Ticks, risk: u32) -> Ticks {
    let retention = RISK_SCALE - min(risk, RISK_SCALE);
    let mut result = amount;
    if risk > 0 {
        let units = amount.extract(LOW_WORD);
        if amount.extract(HIGH_WORD) == 0 {
            result = ticks(
                (units / RISK_SCALE) * retention + ((units % RISK_SCALE) * retention) / RISK_SCALE,
                0,
            );
        } else {
            result = ratio_fixed(amount, retention, comptime!(RISK_SCALE)).value;
        }
    }
    result
}

#[cube]
pub(in crate::simulation::economy) fn risk_price(price: Ticks, risk: u32) -> Ticks {
    let raw = u64::cast_from(price.extract(LOW_WORD));
    ticks(
        min(
            raw + raw * u64::cast_from(risk) / (RISK_SCALE as u64),
            u64::cast_from(u32::MAX),
        ) as u32,
        0,
    )
}
