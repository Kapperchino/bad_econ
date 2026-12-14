use super::*;
use crate::market::search::quotes::SearchLanes;
use bad_econ_domain::{CommercialAccount, commerce::*, enterprise::CommercialNetworks};

pub(super) const DESK_MINUTES: u64 = 15;

#[cube]
pub(super) fn portfolio(config: &EconomyConfig, buyer: u32) -> usize {
    (buyer - config.first_firm) as usize * comptime!(PORTFOLIO_WORDS)
}

#[cube]
pub(super) fn commission_rate(config: &EconomyConfig, tables: &MarketTables, broker: u32) -> u32 {
    let rate =
        tables.commercial().portfolios[portfolio(config, broker) + comptime!(COMMISSION_RATE)];
    if comptime!(config.commercial_networks == CommercialNetworks::Information) {
        u32::new(0)
    } else {
        select(
            rate > 0,
            rate,
            comptime!(CommercialNetworks::COMMISSION_PER_MILLE),
        )
    }
}

#[cube]
fn take(tables: &mut MarketTables, at: usize) -> u32 {
    let value = tables.commercial().portfolios[at];
    tables.commercial_mut().portfolios[at] = 0;
    value
}

#[cube]
fn take_daily(tables: &mut MarketTables, at: usize) -> Ticks {
    ticks(take(tables, at), take(tables, at + 1))
}

#[cube]
fn sustainable_rate(turnover: u64, cost: u64, markup: u32) -> u32 {
    let mut low = 5u32;
    let mut high = 150u32;
    while low < high {
        let mid = (low + high) / 2;
        let gross = (turnover / 1000) * u64::cast_from(mid)
            + ((turnover % 1000) * u64::cast_from(mid)) / 1000;
        let factor = u64::cast_from(1000 + markup);
        let covered = (gross / factor) * 1000 + ((gross % factor) * 1000) / factor;
        if covered >= cost {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    low
}

#[cube]
pub(super) fn adjust_rate(
    tables: &mut MarketTables,
    ledger: &Ledger<'_>,
    broker: u32,
    pressure: u32,
    units: Ticks,
) {
    let config = ledger.config;
    let row = portfolio(config, broker);
    let previous = tables.commercial().portfolios[row + comptime!(PREVIOUS_ORDERS)];
    let orders = take(tables, row + comptime!(SETTLED_ORDERS));
    let returning = take(tables, row + comptime!(REPEAT_ORDERS));
    let turnover = take_daily(tables, row + comptime!(TURNOVER));
    let referrals = take_daily(tables, row + comptime!(REFERRAL_EXPENSE));
    let rate = commission_rate(config, tables, broker);
    let mut next = rate;
    let quiet = tables.commercial().portfolios[row + comptime!(QUIET_DAYS)];
    let mut stalled = equal(turnover, zero());
    if !equal(turnover, zero()) {
        let minutes = max(ledger.number(Field::BasicLaborMinutes, broker), 1);
        let output = max(ledger.number(Field::BasicOutputTicks, broker), 1);
        let mut faults = KernelFaults::none();
        let handling = CheckedTicks::ceiling_ratio(units, minutes, output).accumulate(&mut faults);
        let administration = plus(ticks(orders, 0), ticks(comptime!(DESK_MINUTES as u32), 0)).value;
        let work = plus(handling, administration).accumulate(&mut faults);
        let wages = times(work, max(ledger.number(Field::Wage, broker), 1)).accumulate(&mut faults);
        let cost = plus(wages, referrals).accumulate(&mut faults);
        let margin = min(ledger.number(Field::RetailMargin, broker), 1000);
        let retained = returning >= ceildiv(previous, 2) && orders >= previous;
        let markup = select(
            pressure >= 850 && retained,
            margin + margin / 2,
            select(pressure <= 250 || !retained, margin / 2, margin),
        );
        let target = sustainable_rate(
            native(turnover),
            select(faults.is_empty(), native(cost), u64::MAX),
            markup,
        );
        let gross = ratio_fixed(turnover, rate, comptime!(POLICY_SCALE)).value;
        stalled = rate == 150 && (lt(gross, cost) || !faults.is_empty());
        let step = ceildiv(max(rate, target) - min(rate, target), 4);
        next = select(rate < target, rate + step, rate - step);
    }
    let experienced = quiet > 0
        || previous > 0
        || orders > 0
        || tables.commercial().portfolios[row + comptime!(FORECAST_ORDERS)] > 0;
    let days = select(stalled && experienced, min(quiet, 65534) + 1, 0);
    if equal(turnover, zero()) && days > 0 && days.is_multiple_of(7) {
        next = max(rate - max(rate / 10, 1), 5);
    }
    tables.commercial_mut().portfolios[row + comptime!(QUIET_DAYS)] = days;
    tables.commercial_mut().portfolios[row + comptime!(COMMISSION_RATE)] = next;
    tables.commercial_mut().portfolios[row + comptime!(PREVIOUS_ORDERS)] = orders;
}

#[cube]
pub(super) fn open_desk(
    config: &EconomyConfig,
    tables: &MarketTables,
    broker: u32,
    day: u32,
) -> bool {
    let quiet = tables.commercial().portfolios[portfolio(config, broker) + comptime!(QUIET_DAYS)];
    quiet < 14 || day % 7 == broker % 7
}

#[cube]
pub(crate) fn staffing(
    tables: &mut MarketTables,
    ledger: &Ledger<'_>,
    control: &mut [u32],
    broker: u32,
    day: u32,
) -> Ticks {
    let config = ledger.config;
    let row = portfolio(config, broker);
    let requests = take_daily(tables, row + comptime!(REQUESTED_ORDERS));
    let units = take_daily(tables, row + comptime!(REQUESTED_UNITS));
    let fees = take_daily(tables, row + comptime!(EXPECTED_FEES));
    let history = &mut tables.commercial_mut().portfolios;
    let sold = ledger.value_at(
        LedgerField::commercial(config, comptime!(CommercialAccount::BrokerageUnits)),
        broker,
    );
    let orders = history[row + comptime!(SETTLED_ORDERS)];
    let minutes = max(ledger.number(Field::BasicLaborMinutes, broker), 1);
    let output = max(ledger.number(Field::BasicOutputTicks, broker), 1);
    let wage = max(ledger.number(Field::Wage, broker), 1);
    let observed_units = maximum(units, sold);
    let observed_orders = maximum(requests, ticks(orders, 0));
    let handling = CheckedTicks::ceiling_ratio(observed_units, minutes, output).record(control);
    let work = plus(
        plus(handling, observed_orders).record(control),
        ticks(comptime!(DESK_MINUTES as u32), 0),
    )
    .record(control);
    let earned = ledger.value_at(
        LedgerField::commercial(config, comptime!(CommercialAccount::Commission)),
        broker,
    );
    let viable = !lt(divide(maximum(earned, fees), wage), work);
    let mut forecasts = Array::<u32>::new(2usize);
    for i in 0..2usize {
        let observed = select(
            viable,
            select(i == 0, observed_units, observed_orders),
            zero(),
        );
        let old = history[row + comptime!(FORECAST_UNITS) + i];
        let recent = min(native(observed), u64::cast_from(u32::MAX)) as u32;
        let forecast = max(
            recent,
            ((3 * u64::cast_from(old) + u64::cast_from(recent)) / 4) as u32,
        );
        history[row + comptime!(FORECAST_UNITS) + i] = forecast;
        forecasts[i] = forecast;
    }
    let quiet = history[row + comptime!(QUIET_DAYS)];
    if quiet >= 14 {
        forecasts[0usize] = max(forecasts[0usize], 1);
        forecasts[1usize] = max(forecasts[1usize], 1);
    }
    let mut service = zero();
    if open_desk(config, tables, broker, day) && forecasts[1usize] > 0 {
        let admin = plus(
            ticks(forecasts[1usize], 0),
            ticks(comptime!(DESK_MINUTES as u32), 0),
        )
        .value;
        service = plus(
            ticks(forecasts[0usize], 0),
            CheckedTicks::ceiling_ratio(admin, output, minutes).record(control),
        )
        .record(control);
    }
    service
}

#[cube]
pub(super) fn fulfillment_age(
    config: &EconomyConfig,
    tables: &MarketTables,
    owner: u32,
    peer: u32,
    good: u32,
    day: u32,
) -> u32 {
    let book = portfolio(config, owner);
    let history = &tables.commercial().portfolios;
    let mut last = 0u32;
    if history[book + comptime!(FAILED_GOOD)] == good
        && history[book + comptime!(FAILED_PEER)] == peer
    {
        last = history[book + comptime!(FAILED_DAY)];
    }
    if peer >= config.first_firm {
        last = max(
            last,
            history[portfolio(config, peer) + comptime!(SUPPLY_SHORTFALLS) + good as usize - 1],
        );
    }
    select(
        last > 0 && last - 1 <= day,
        min(day - (last - 1), comptime!(RECOVERY_DAYS)),
        comptime!(RECOVERY_DAYS),
    )
}

#[cube]
pub fn missed(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    owner: u32,
    peer: u32,
    good: u32,
    day: u32,
) {
    let book = portfolio(config, owner);
    let history = &mut tables.commercial_mut().portfolios;
    history[book + comptime!(FAILED_GOOD)] = good;
    history[book + comptime!(FAILED_PEER)] = peer;
    history[book + comptime!(FAILED_DAY)] = day + 1;
    if peer >= config.first_firm && peer < config.actors {
        history[portfolio(config, peer) + comptime!(SUPPLY_SHORTFALLS) + good as usize - 1] =
            day + 1;
    }
}

#[cube]
pub(super) fn count_customers(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    broker: u32,
    customers: u32,
) {
    if customers > 0 {
        let at = portfolio(config, broker) + comptime!(SETTLED_ORDERS);
        tables.commercial_mut().portfolios[at] = tables.commercial().portfolios[at] + customers;
    }
}

#[derive(Clone, Copy)]
pub enum Connection {
    Supplier,
    Broker,
}

#[cube]
pub(super) fn code(good: u32, #[comptime] kind: Connection) -> u32 {
    good + comptime!(match kind {
        Connection::Supplier => 0,
        Connection::Broker => Good::COUNT as u32,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PortfolioUse {
    Search,
    Eviction,
}

#[derive(CubeType)]
pub struct Trade {
    pub buyer: u32,
    pub day: u32,
    pub quantity: Ticks,
    pub value: Ticks,
}

#[derive(CubeType)]
pub(crate) struct SupplierTrade {
    pub buyer: u32,
    pub seller: u32,
    pub quantity: Ticks,
    pub value: Ticks,
}

#[cube]
pub(super) fn knows_supplier(
    config: &EconomyConfig,
    tables: &MarketTables,
    buyer: u32,
    seller: u32,
    parameters: &EconomyParameters,
) -> bool {
    let good = parameters.traded_good();
    let mut known = false;
    for slot in 0..comptime!(PORTFOLIO_SLOTS as u32) {
        let relationship = Relationship::load(
            config,
            tables,
            buyer,
            parameters.day,
            slot,
            good,
            comptime!(PortfolioUse::Search),
        );
        known = known || (relationship.peer == seller && relationship.code == good);
    }
    known
}

#[cube]
pub(crate) fn remember_supplier(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    trade: &SupplierTrade,
    parameters: &EconomyParameters,
) {
    if trade.buyer >= config.first_firm && trade.buyer != trade.seller {
        Relationship::record(
            config,
            tables,
            &Trade {
                buyer: trade.buyer,
                day: parameters.day,
                quantity: trade.quantity,
                value: trade.value,
            },
            trade.seller,
            code(parameters.traded_good(), comptime!(Connection::Supplier)),
            comptime!(SearchLanes::Single),
        );
    }
}

#[derive(CubeType)]
pub struct Relationship {
    pub(super) peer: u32,
    pub(super) code: u32,
    pub(super) volume: Ticks,
    last_trade: u32,
    importance: Ticks,
}

#[cube]
impl Relationship {
    fn load(
        config: &EconomyConfig,
        tables: &MarketTables,
        buyer: u32,
        day: u32,
        slot: u32,
        good: u32,
        #[comptime] purpose: PortfolioUse,
    ) -> Self {
        let at = portfolio(config, buyer)
            + comptime!(PORTFOLIO_HEADER)
            + slot as usize * comptime!(RELATIONSHIP_WORDS);
        let key = tables.commercial().portfolios[at];
        let mut relationship = Relationship {
            peer: NO_ACTOR,
            code: 0,
            volume: zero(),
            last_trade: 0,
            importance: zero(),
        };
        let relevant = match comptime!(purpose) {
            PortfolioUse::Search => key == good || key == code(good, comptime!(Connection::Broker)),
            PortfolioUse::Eviction => key > 0,
        };
        if relevant {
            let peer = tables.commercial().portfolios[at + 1];
            let last_trade = tables.commercial().portfolios[at + 2];
            let days = comptime!(CommercialNetworks::RELATIONSHIP_DAYS);
            let age = day - min(day, last_trade);
            if peer < config.actors && peer != buyer && last_trade <= day && age < days {
                let volume = ticks(
                    tables.commercial().portfolios[at + 3],
                    tables.commercial().portfolios[at + 4],
                );
                let decayed = ratio_fixed(
                    volume,
                    days - age,
                    comptime!(CommercialNetworks::RELATIONSHIP_DAYS),
                )
                .value;
                if !equal(volume, zero()) {
                    relationship.peer = peer;
                    relationship.code = key;
                    relationship.volume = decayed;
                    relationship.last_trade = last_trade;
                    if comptime!(purpose == PortfolioUse::Eviction) {
                        let weight = ticks(
                            tables.commercial().portfolios[at + 5],
                            tables.commercial().portfolios[at + 6],
                        );
                        let importance = if equal(weight, zero()) {
                            let good = (key - 1) % comptime!(Good::COUNT as u32);
                            times(volume, tables.opening_price(good)).value
                        } else {
                            weight
                        };
                        relationship.importance = ratio_fixed(
                            importance,
                            days - age,
                            comptime!(CommercialNetworks::RELATIONSHIP_DAYS),
                        )
                        .value;
                    }
                }
            }
        }
        relationship
    }

    pub(super) fn at(
        config: &EconomyConfig,
        tables: &MarketTables,
        buyer: u32,
        day: u32,
        slot: u32,
        good: u32,
    ) -> Self {
        Self::load(
            config,
            tables,
            buyer,
            day,
            slot,
            good,
            comptime!(PortfolioUse::Search),
        )
    }

    pub fn record(
        config: &EconomyConfig,
        tables: &mut MarketTables,
        trade: &Trade,
        peer: u32,
        key: u32,
        #[comptime] lanes: SearchLanes,
    ) -> bool {
        let mut existing = max_word();
        let mut weakest = 0u32;
        let mut weakest_importance = ticks(u32::MAX, u32::MAX);
        let mut same = 0u32;
        let mut weakest_same = 0u32;
        let mut same_importance = ticks(u32::MAX, u32::MAX);
        let mut current = zero();
        let mut previous_value = zero();
        let mut returning = false;
        let mut members = record_slots(config, tables, trade.buyer, key);
        let row = portfolio(config, trade.buyer) + comptime!(PORTFOLIO_HEADER);
        while members != 0 {
            let slot = members.trailing_zeros();
            members &= members - 1;
            let tag =
                tables.commercial().portfolios[row + slot as usize * comptime!(RELATIONSHIP_WORDS)];
            if tag == key {
                let relation = Self::load(
                    config,
                    tables,
                    trade.buyer,
                    trade.day,
                    slot,
                    0,
                    comptime!(PortfolioUse::Eviction),
                );
                if relation.code == key {
                    same += 1;
                    if relation.peer == peer {
                        existing = slot;
                        current = relation.volume;
                        previous_value = relation.importance;
                        returning = relation.last_trade < trade.day;
                    }
                    if lt(relation.importance, same_importance) {
                        weakest_same = slot;
                        same_importance = relation.importance;
                    }
                }
            }
        }
        if existing == u32::MAX && same < comptime!(RELATIONSHIPS_PER_GOOD) {
            match comptime!(lanes) {
                SearchLanes::Single => {
                    let mut slot = 0u32;
                    while slot < comptime!(PORTFOLIO_SLOTS as u32)
                        && !equal(weakest_importance, zero())
                    {
                        let relation = Self::load(
                            config,
                            tables,
                            trade.buyer,
                            trade.day,
                            slot,
                            0,
                            comptime!(PortfolioUse::Eviction),
                        );
                        if lt(relation.importance, weakest_importance) {
                            weakest = slot;
                            weakest_importance = relation.importance;
                        }
                        slot += 1;
                    }
                }
                SearchLanes::Plane => {
                    let relation = Self::load(
                        config,
                        tables,
                        trade.buyer,
                        trade.day,
                        UNIT_POS_PLANE,
                        0,
                        comptime!(PortfolioUse::Eviction),
                    );
                    let high = relation.importance.extract(HIGH_WORD);
                    let low = relation.importance.extract(LOW_WORD);
                    let best_high = plane_min(high);
                    let best_low = plane_min(select(high == best_high, low, u32::MAX));
                    weakest = plane_min(select(
                        high == best_high && low == best_low,
                        UNIT_POS_PLANE,
                        u32::MAX,
                    ));
                    weakest_importance = ticks(best_low, best_high);
                }
            }
        }
        let full_good = same >= comptime!(RELATIONSHIPS_PER_GOOD);
        let full = existing != u32::MAX;
        let replace = select(full_good, weakest_same, weakest);
        let threshold = select(full_good, same_importance, weakest_importance);
        let mut writer = true;
        if comptime!(lanes == SearchLanes::Plane) {
            writer = UNIT_POS_PLANE == 0;
        }
        if (full || !lt(trade.value, threshold)) && writer {
            let at = portfolio(config, trade.buyer)
                + comptime!(PORTFOLIO_HEADER)
                + select(full, existing, replace) as usize * comptime!(RELATIONSHIP_WORDS);
            let added = plus(current, trade.quantity);
            let volume = select(
                added.faults.is_empty(),
                added.value,
                ticks(u32::MAX, u32::MAX),
            );
            let accumulated = plus(previous_value, trade.value);
            let importance = select(
                accumulated.faults.is_empty(),
                accumulated.value,
                ticks(u32::MAX, u32::MAX),
            );
            if !full {
                invalidate_topology(config, tables, trade.buyer);
            }
            tables.commercial_mut().portfolios[at + 5] = importance.extract(LOW_WORD);
            tables.commercial_mut().portfolios[at + 6] = importance.extract(HIGH_WORD);
            tables.commercial_mut().portfolios[at] = key;
            tables.commercial_mut().portfolios[at + 1] = peer;
            tables.commercial_mut().portfolios[at + 2] = trade.day;
            tables.commercial_mut().portfolios[at + 3] = volume.extract(LOW_WORD);
            tables.commercial_mut().portfolios[at + 4] = volume.extract(HIGH_WORD);
        }
        returning
    }
}
