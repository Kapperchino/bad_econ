use super::*;
use crate::domain::{
    CommercialAccount, RetailAccount, commerce::*, enterprise::CommercialNetworks,
};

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
    exchange::portfolio_base(config)
        + (buyer - config.first_firm) as usize * comptime!(PORTFOLIO_WORDS)
}

#[cube]
pub(super) fn commission_rate(config: &EconomyConfig, broker: u32) -> u32 {
    let rate = config.price_table[portfolio(config, broker)].load();
    select(
        rate > 0,
        rate,
        comptime!(CommercialNetworks::COMMISSION_PER_MILLE),
    )
}

#[cube]
pub(super) fn adjust_rate(config: &EconomyConfig, broker: u32, pressure: u32, revenue: Ticks) {
    let row = portfolio(config, broker);
    let previous = config.price_table[row + 1].load();
    let customers = config.price_table[row + 2].exchange(0);
    let returning = config.price_table[row + 3].exchange(0);
    let rate = commission_rate(config, broker);
    let mut next = rate;
    let retained = returning >= ceildiv(previous, 2);
    if pressure >= 850 && customers >= previous && retained && !equal(revenue, zero()) {
        next = min(rate + 1, 150);
    } else if previous > 0 && (pressure <= 250 || customers < previous || !retained) {
        next = max(rate - 1, 5);
    }
    config.price_table[row].store(next);
    config.price_table[row + 1].store(customers);
}

#[cube]
pub(super) fn count_customers(config: &EconomyConfig, broker: u32, customers: u32) {
    if customers > 0 {
        config.price_table[portfolio(config, broker) + 2].fetch_add(customers);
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
        let key = config.price_table[at].load();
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
            let peer = config.price_table[at + 1].load();
            let last_trade = config.price_table[at + 2].load();
            let days = comptime!(CommercialNetworks::RELATIONSHIP_DAYS);
            let age = day - min(day, last_trade);
            if peer < config.actors && peer != buyer && last_trade <= day && age < days {
                let volume = ticks(
                    config.price_table[at + 3].load(),
                    config.price_table[at + 4].load(),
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
                            config.price_table[at + 5].load(),
                            config.price_table[at + 6].load(),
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
        for slot in 0..comptime!(PORTFOLIO_SLOTS as u32) {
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
            if lt(relation.importance, weakest_importance) {
                weakest = slot;
                weakest_importance = relation.importance;
            }
        }
        let full_good = same >= comptime!(RELATIONSHIPS_PER_GOOD);
        let full = existing != u32::MAX;
        let replace = select(full_good, weakest_same, weakest);
        let threshold = select(full_good, same_importance, weakest_importance);
        if full || !lt(value, threshold) {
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
            config.price_table[at + 5].store(importance.extract(LOW_WORD));
            config.price_table[at + 6].store(importance.extract(HIGH_WORD));
            config.price_table[at].store(key);
            config.price_table[at + 1].store(peer);
            config.price_table[at + 2].store(day);
            config.price_table[at + 3].store(volume.extract(LOW_WORD));
            config.price_table[at + 4].store(volume.extract(HIGH_WORD));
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
) {
    if Relationship::record(
        config,
        buyer,
        broker,
        code(good, comptime!(Connection::Broker)),
        day,
        quantity,
        value,
    ) {
        config.price_table[portfolio(config, broker) + 3].fetch_add(1);
    }
}
