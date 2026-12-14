use super::*;
use bad_econ_domain::commerce::*;

#[cube]
pub(super) fn portfolio(config: &EconomyConfig, buyer: u32) -> usize {
    (buyer - config.first_firm) as usize * comptime!(PORTFOLIO_WORDS)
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

#[derive(Clone, Copy)]
pub(super) enum Connection {
    Supplier,
    Broker,
}

#[derive(CubeType)]
pub struct Trade {
    pub buyer: u32,
    pub peer: u32,
    pub quantity: Ticks,
    pub value: Ticks,
}

#[cube]
impl Trade {
    pub(super) fn remember(
        &self,
        config: &EconomyConfig,
        tables: &mut MarketTables,
        parameters: &EconomyParameters,
        #[comptime] connection: Connection,
    ) -> bool {
        let key = parameters.traded_good()
            + comptime!(match connection {
                Connection::Supplier => 0,
                Connection::Broker => Good::COUNT as u32,
            });
        let day = parameters.day;
        let mut existing = no_actor();
        let mut current = zero();
        let mut previous_value = zero();
        let mut returning = false;
        let mut same = 0u32;
        let mut weakest = Weakest::none();
        let mut weakest_same = Weakest::none();
        for slot in 0..comptime!(PORTFOLIO_SLOTS as u32) {
            let relation = Relationship::load(config, tables, self.buyer, day, slot);
            weakest.consider(slot, relation.importance);
            if relation.code == key {
                same += 1;
                weakest_same.consider(slot, relation.importance);
                if relation.peer == self.peer {
                    existing = slot;
                    current = relation.volume;
                    previous_value = relation.importance;
                    returning = relation.last_trade < day;
                }
            }
        }
        let full = same >= comptime!(RELATIONSHIPS_PER_GOOD);
        let known = existing != NO_ACTOR;
        let threshold = select(full, weakest_same.importance, weakest.importance);
        if known || !lt(self.value, threshold) {
            let replaced = select(full, weakest_same.slot, weakest.slot);
            let at = portfolio(config, self.buyer)
                + comptime!(PORTFOLIO_HEADER)
                + select(known, existing, replaced) as usize * comptime!(RELATIONSHIP_WORDS);
            let history = &mut tables.commercial_mut().portfolios;
            history[at] = key;
            history[at + 1] = self.peer;
            history[at + 2] = day;
            store_tick_pair(history, at, 3usize, saturating_sum(current, self.quantity));
            store_tick_pair(
                history,
                at,
                5usize,
                saturating_sum(previous_value, self.value),
            );
        }
        returning
    }
}

#[derive(CubeType)]
struct Weakest {
    slot: u32,
    importance: Ticks,
}

#[cube]
impl Weakest {
    fn none() -> Self {
        Weakest {
            slot: 0u32,
            importance: ticks(u32::MAX, u32::MAX),
        }
    }

    fn consider(&mut self, slot: u32, importance: Ticks) {
        if lt(importance, self.importance) {
            self.slot = slot;
            self.importance = importance;
        }
    }
}

#[cube]
fn saturating_sum(left: Ticks, right: Ticks) -> Ticks {
    let sum = plus(left, right);
    select(sum.faults.is_empty(), sum.value, ticks(u32::MAX, u32::MAX))
}

#[derive(CubeType)]
struct Relationship {
    peer: u32,
    code: u32,
    volume: Ticks,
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
    ) -> Self {
        let at = portfolio(config, buyer)
            + comptime!(PORTFOLIO_HEADER)
            + slot as usize * comptime!(RELATIONSHIP_WORDS);
        let history = &tables.commercial().portfolios;
        let key = history[at];
        let mut relationship = Relationship {
            peer: NO_ACTOR,
            code: 0,
            volume: zero(),
            last_trade: 0,
            importance: zero(),
        };
        if key > 0 {
            let peer = history[at + 1];
            let last_trade = history[at + 2];
            let days = comptime!(CommercialNetworks::RELATIONSHIP_DAYS);
            let age = day - min(day, last_trade);
            let volume = load_tick_pair(history, at, 3usize);
            if peer < config.actors
                && peer != buyer
                && last_trade <= day
                && age < days
                && !equal(volume, zero())
            {
                let weight = load_tick_pair(history, at, 5usize);
                let importance = if equal(weight, zero()) {
                    let good = (key - 1) % comptime!(Good::COUNT as u32);
                    times(volume, tables.opening_price(good)).value
                } else {
                    weight
                };
                relationship.peer = peer;
                relationship.code = key;
                relationship.volume = decayed(volume, age);
                relationship.last_trade = last_trade;
                relationship.importance = decayed(importance, age);
            }
        }
        relationship
    }
}

#[cube]
fn decayed(amount: Ticks, age: u32) -> Ticks {
    let days = comptime!(CommercialNetworks::RELATIONSHIP_DAYS);
    ratio_fixed(
        amount,
        days - age,
        comptime!(CommercialNetworks::RELATIONSHIP_DAYS),
    )
    .value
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
        let relationship = Relationship::load(config, tables, buyer, parameters.day, slot);
        known = known || (relationship.peer == seller && relationship.code == good);
    }
    known
}

#[cube]
pub fn remember_supplier(
    config: &EconomyConfig,
    tables: &mut MarketTables,
    trade: &Trade,
    parameters: &EconomyParameters,
) {
    if trade.buyer >= config.first_firm && trade.buyer != trade.peer {
        trade.remember(config, tables, parameters, comptime!(Connection::Supplier));
    }
}
