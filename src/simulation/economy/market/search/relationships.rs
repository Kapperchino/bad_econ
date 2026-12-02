use super::*;
use crate::domain::{
    CommercialAccount, RetailAccount, commerce::*, enterprise::CommercialNetworks,
};

pub(super) const DESK_MINUTES: u64 = 15;

#[cube]
pub(in crate::simulation::economy) fn field(
    config: &EconomyConfig,
    #[comptime] account: CommercialAccount,
) -> u32 {
    config.fields - comptime!((RetailAccount::FIELDS + CommercialAccount::FIELDS) as u32)
        + comptime!(account as u32)
}

#[cube]
pub(super) fn portfolio(config: &EconomyConfig, buyer: u32) -> usize {
    (buyer - config.first_firm) as usize * comptime!(PORTFOLIO_WORDS)
}

#[cube]
pub(super) fn commission_rate(config: &EconomyConfig, broker: u32) -> u32 {
    let rate = config.commercial().portfolios[portfolio(config, broker)].load();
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
fn take_daily(config: &EconomyConfig, at: usize) -> Ticks {
    ticks(
        config.commercial().portfolios[at].exchange(0),
        config.commercial().portfolios[at + 1].exchange(0),
    )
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
pub(super) fn adjust_rate(ledger: &Ledger<'_>, broker: u32, pressure: u32, units: Ticks) {
    let config = ledger.config;
    let row = portfolio(config, broker);
    let previous = config.commercial().portfolios[row + 1].load();
    let orders = config.commercial().portfolios[row + 2].exchange(0);
    let returning = config.commercial().portfolios[row + 3].exchange(0);
    let turnover = take_daily(config, row + comptime!(TURNOVER));
    let referrals = take_daily(config, row + comptime!(REFERRAL_EXPENSE));
    let rate = commission_rate(config, broker);
    let mut next = rate;
    let quiet = config.commercial().portfolios[row + comptime!(QUIET_DAYS)].load();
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
        || config.commercial().portfolios[row + comptime!(FORECAST_ORDERS)].load() > 0;
    let days = select(stalled && experienced, min(quiet, 65534) + 1, 0);
    if equal(turnover, zero()) && days > 0 && days % 7 == 0 {
        next = max(rate - max(rate / 10, 1), 5);
    }
    config.commercial().portfolios[row + comptime!(QUIET_DAYS)].store(days);
    config.commercial().portfolios[row].store(next);
    config.commercial().portfolios[row + 1].store(orders);
}

#[cube]
pub(super) fn open_desk(config: &EconomyConfig, broker: u32, day: u32) -> bool {
    let quiet =
        config.commercial().portfolios[portfolio(config, broker) + comptime!(QUIET_DAYS)].load();
    quiet < 14 || day % 7 == broker % 7
}

#[cube]
pub(in crate::simulation::economy) fn staffing(
    ledger: &Ledger<'_>,
    control: &[Atomic<u32>],
    broker: u32,
    day: u32,
) -> Ticks {
    let config = ledger.config;
    let row = portfolio(config, broker);
    let requests = take_daily(config, row + comptime!(REQUESTED_ORDERS));
    let units = take_daily(config, row + comptime!(REQUESTED_UNITS));
    let fees = take_daily(config, row + comptime!(EXPECTED_FEES));
    let history = &config.commercial().portfolios;
    let sold = ledger.value_at(
        field(config, comptime!(CommercialAccount::BrokerageUnits)),
        broker,
    );
    let orders = history[row + 2].load();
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
        field(config, comptime!(CommercialAccount::Commission)),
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
        let old = history[row + comptime!(FORECAST_UNITS) + i].load();
        let recent = min(native(observed), u64::cast_from(u32::MAX)) as u32;
        let forecast = max(
            recent,
            ((3 * u64::cast_from(old) + u64::cast_from(recent)) / 4) as u32,
        );
        history[row + comptime!(FORECAST_UNITS) + i].store(forecast);
        forecasts[i] = forecast;
    }
    let quiet = history[row + comptime!(QUIET_DAYS)].load();
    if quiet >= 14 {
        forecasts[0usize] = max(forecasts[0usize], 1);
        forecasts[1usize] = max(forecasts[1usize], 1);
    }
    let mut service = zero();
    if open_desk(config, broker, day) && forecasts[1usize] > 0 {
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
    owner: u32,
    peer: u32,
    good: u32,
    day: u32,
) -> u32 {
    let book = portfolio(config, owner);
    let history = &config.commercial().portfolios;
    let mut last = 0u32;
    if history[book + comptime!(FAILED_GOOD)].load() == good
        && history[book + comptime!(FAILED_PEER)].load() == peer
    {
        last = history[book + comptime!(FAILED_DAY)].load();
    }
    if peer >= config.first_firm {
        last = max(
            last,
            history[portfolio(config, peer) + comptime!(SUPPLY_SHORTFALLS) + good as usize - 1]
                .load(),
        );
    }
    select(
        last > 0 && last - 1 <= day,
        min(day - (last - 1), comptime!(RECOVERY_DAYS)),
        comptime!(RECOVERY_DAYS),
    )
}

#[cube]
pub(super) fn missed(config: &EconomyConfig, owner: u32, peer: u32, good: u32, day: u32) {
    let book = portfolio(config, owner);
    let history = &config.commercial().portfolios;
    history[book + comptime!(FAILED_GOOD)].store(good);
    history[book + comptime!(FAILED_PEER)].store(peer);
    history[book + comptime!(FAILED_DAY)].store(day + 1);
    if peer >= config.first_firm {
        history[portfolio(config, peer) + comptime!(SUPPLY_SHORTFALLS) + good as usize - 1]
            .fetch_max(day + 1);
    }
}

#[cube]
pub(super) fn count_customers(config: &EconomyConfig, broker: u32, customers: u32) {
    if customers > 0 {
        config.commercial().portfolios[portfolio(config, broker) + 2].fetch_add(customers);
    }
}

#[derive(Clone, Copy)]
pub(super) enum Connection {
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
pub(super) struct Relationship {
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
        buyer: u32,
        day: u32,
        slot: u32,
        good: u32,
        #[comptime] purpose: PortfolioUse,
    ) -> Self {
        let at = portfolio(config, buyer)
            + comptime!(PORTFOLIO_HEADER)
            + slot as usize * comptime!(RELATIONSHIP_WORDS);
        let key = config.commercial().portfolios[at].load();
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
            let peer = config.commercial().portfolios[at + 1].load();
            let last_trade = config.commercial().portfolios[at + 2].load();
            let days = comptime!(CommercialNetworks::RELATIONSHIP_DAYS);
            let age = day - min(day, last_trade);
            if peer < config.actors && peer != buyer && last_trade <= day && age < days {
                let volume = ticks(
                    config.commercial().portfolios[at + 3].load(),
                    config.commercial().portfolios[at + 4].load(),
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
                            config.commercial().portfolios[at + 5].load(),
                            config.commercial().portfolios[at + 6].load(),
                        );
                        let importance = if equal(weight, zero()) {
                            let good = (key - 1) % comptime!(Good::COUNT as u32);
                            times(volume, config.opening_price(good)).value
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

    pub(super) fn at(config: &EconomyConfig, buyer: u32, day: u32, slot: u32, good: u32) -> Self {
        Self::load(
            config,
            buyer,
            day,
            slot,
            good,
            comptime!(PortfolioUse::Search),
        )
    }

    pub(super) fn record(
        config: &EconomyConfig,
        buyer: u32,
        peer: u32,
        key: u32,
        day: u32,
        quantity: Ticks,
        value: Ticks,
        #[comptime] lanes: pricing::SearchLanes,
    ) -> bool {
        let mut existing = u32::new(u32::MAX as i64);
        let mut weakest = u32::new(0);
        let mut weakest_importance = ticks(u32::MAX, u32::MAX);
        let mut same = u32::new(0);
        let mut weakest_same = u32::new(0);
        let mut same_importance = ticks(u32::MAX, u32::MAX);
        let mut current = zero();
        let mut previous_value = zero();
        let mut returning = false;
        let mut members = exchange::record_slots(config, buyer, key);
        let row = portfolio(config, buyer) + comptime!(PORTFOLIO_HEADER);
        while members != 0 {
            let slot = members.trailing_zeros();
            members &= members - 1;
            let tag = config.commercial().portfolios
                [row + slot as usize * comptime!(RELATIONSHIP_WORDS)]
            .load();
            if tag == key {
                let relation = Self::load(
                    config,
                    buyer,
                    day,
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
                        returning = relation.last_trade < day;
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
                pricing::SearchLanes::Single => {
                    let mut slot = 0u32;
                    while slot < comptime!(PORTFOLIO_SLOTS as u32)
                        && !equal(weakest_importance, zero())
                    {
                        let relation = Self::load(
                            config,
                            buyer,
                            day,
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
                pricing::SearchLanes::Plane => {
                    let relation = Self::load(
                        config,
                        buyer,
                        day,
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
        if comptime!(lanes == pricing::SearchLanes::Plane) {
            writer = UNIT_POS_PLANE == 0;
        }
        if (full || !lt(value, threshold)) && writer {
            let at = portfolio(config, buyer)
                + comptime!(PORTFOLIO_HEADER)
                + select(full, existing, replace) as usize * comptime!(RELATIONSHIP_WORDS);
            let added = plus(current, quantity);
            let volume = select(
                added.faults.is_empty(),
                added.value,
                ticks(u32::MAX, u32::MAX),
            );
            let accumulated = plus(previous_value, value);
            let importance = select(
                accumulated.faults.is_empty(),
                accumulated.value,
                ticks(u32::MAX, u32::MAX),
            );
            if !full {
                exchange::invalidate_topology(config, buyer);
            }
            config.commercial().portfolios[at + 5].store(importance.extract(LOW_WORD));
            config.commercial().portfolios[at + 6].store(importance.extract(HIGH_WORD));
            config.commercial().portfolios[at].store(key);
            config.commercial().portfolios[at + 1].store(peer);
            config.commercial().portfolios[at + 2].store(day);
            config.commercial().portfolios[at + 3].store(volume.extract(LOW_WORD));
            config.commercial().portfolios[at + 4].store(volume.extract(HIGH_WORD));
        }
        returning
    }
}

#[cube]
pub(super) fn record_broker(
    config: &EconomyConfig,
    buyer: u32,
    broker: u32,
    good: u32,
    day: u32,
    quantity: Ticks,
    value: Ticks,
    #[comptime] lanes: pricing::SearchLanes,
) {
    let mut writer = true;
    if comptime!(lanes == pricing::SearchLanes::Plane) {
        writer = UNIT_POS_PLANE == 0;
    }
    if Relationship::record(
        config,
        buyer,
        broker,
        code(good, comptime!(Connection::Broker)),
        day,
        quantity,
        value,
        comptime!(lanes),
    ) && comptime!(config.commercial_networks == CommercialNetworks::Enabled)
        && writer
    {
        config.commercial().portfolios[portfolio(config, broker) + 3].fetch_add(1);
    }
}
