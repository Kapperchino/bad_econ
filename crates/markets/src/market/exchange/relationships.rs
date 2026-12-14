use super::*;
use crate::market::search::quotes::SearchLanes;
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
pub enum Connection {
    Supplier,
    Broker,
}

#[cube]
impl Connection {
    pub fn code(good: u32, #[comptime] connection: Connection) -> u32 {
        good + comptime!(match connection {
            Connection::Supplier => 0,
            Connection::Broker => Good::COUNT as u32,
        })
    }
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
    pub fn remember(
        &self,
        config: &EconomyConfig,
        tables: &mut MarketTables,
        parameters: &EconomyParameters,
        #[comptime] connection: Connection,
        #[comptime] lanes: SearchLanes,
    ) -> bool {
        let key = Connection::code(parameters.traded_good(), connection);
        let mut contacts = AddressBook::open(config, tables, self.buyer, parameters.day, lanes);
        contacts.record(config, tables, self, key)
    }
}

#[derive(CubeType)]
struct Relationship {
    peer: u32,
    code: u32,
    volume: Ticks,
    last_trade: u32,
    importance: Ticks,
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
struct Contact {
    key: u32,
    peer: u32,
    last_trade: u32,
    volume: Ticks,
    weight: Ticks,
}

#[cube]
impl Contact {
    fn at(config: &EconomyConfig, buyer: u32, slot: u32) -> usize {
        portfolio(config, buyer)
            + comptime!(PORTFOLIO_HEADER)
            + slot as usize * comptime!(RELATIONSHIP_WORDS)
    }

    fn hold(&mut self, next: &Contact) {
        self.key = next.key;
        self.peer = next.peer;
        self.last_trade = next.last_trade;
        self.volume = next.volume;
        self.weight = next.weight;
    }

    fn load(tables: &MarketTables, at: usize) -> Contact {
        let book = &tables.commercial().portfolios;
        Contact {
            key: book[at],
            peer: book[at + 1],
            last_trade: book[at + 2],
            volume: ticks(book[at + 3], book[at + 4]),
            weight: ticks(book[at + 5], book[at + 6]),
        }
    }

    fn store(&self, tables: &mut MarketTables, at: usize) {
        let book = &mut tables.commercial_mut().portfolios;
        book[at] = self.key;
        book[at + 1] = self.peer;
        book[at + 2] = self.last_trade;
        book[at + 3] = self.volume.extract(LOW_WORD);
        book[at + 4] = self.volume.extract(HIGH_WORD);
        book[at + 5] = self.weight.extract(LOW_WORD);
        book[at + 6] = self.weight.extract(HIGH_WORD);
    }

    fn current(&self, config: &EconomyConfig, buyer: u32, day: u32) -> bool {
        self.peer < config.actors
            && self.peer != buyer
            && self.last_trade <= day
            && day - min(day, self.last_trade) < comptime!(CommercialNetworks::RELATIONSHIP_DAYS)
            && !equal(self.volume, zero())
    }

    fn standing(
        &self,
        config: &EconomyConfig,
        tables: &MarketTables,
        buyer: u32,
        day: u32,
    ) -> Relationship {
        let mut relationship = Relationship {
            peer: NO_ACTOR,
            code: 0,
            volume: zero(),
            last_trade: 0,
            importance: zero(),
        };
        if self.current(config, buyer, day) {
            let age = day - self.last_trade;
            let importance = if equal(self.weight, zero()) {
                let good = (self.key - 1) % comptime!(Good::COUNT as u32);
                times(self.volume, tables.opening_price(good)).value
            } else {
                self.weight
            };
            relationship.peer = self.peer;
            relationship.code = self.key;
            relationship.volume = decayed(self.volume, age);
            relationship.last_trade = self.last_trade;
            relationship.importance = decayed(importance, age);
        }
        relationship
    }
}

#[cube]
fn saturating_sum(left: Ticks, right: Ticks) -> Ticks {
    let sum = plus(left, right);
    select(sum.faults.is_empty(), sum.value, ticks(u32::MAX, u32::MAX))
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
        let at = Contact::at(config, buyer, slot);
        if tables.commercial().portfolios[at] == good {
            let contact = Contact::load(tables, at);
            known =
                known || (contact.peer == seller && contact.current(config, buyer, parameters.day));
        }
    }
    known
}

#[derive(CubeType)]
struct Weakest {
    slot: u32,
    importance: Ticks,
}

#[cube]
impl Weakest {
    fn none() -> Weakest {
        Weakest {
            slot: 0,
            importance: ticks(u32::MAX, u32::MAX),
        }
    }

    fn forget(&mut self) {
        self.slot = 0;
        self.importance = ticks(u32::MAX, u32::MAX);
    }

    fn consider(&mut self, slot: u32, importance: Ticks) {
        if lt(importance, self.importance) {
            self.slot = slot;
            self.importance = importance;
        }
    }

    fn agree(&mut self, #[comptime] lanes: SearchLanes) {
        if comptime!(lanes == SearchLanes::Plane) {
            let high = self.importance.extract(HIGH_WORD);
            let low = self.importance.extract(LOW_WORD);
            let least_high = plane_min(high);
            let least_low = plane_min(select(high == least_high, low, u32::MAX));
            self.slot = plane_min(select(
                high == least_high && low == least_low,
                self.slot,
                u32::MAX,
            ));
            self.importance = ticks(least_low, least_high);
        }
    }
}

#[derive(CubeType)]
pub(crate) struct AddressBook {
    buyer: u32,
    day: u32,
    mine: Contact,
    #[cube(comptime)]
    lanes: SearchLanes,
}

#[cube]
impl AddressBook {
    pub fn open(
        config: &EconomyConfig,
        tables: &MarketTables,
        buyer: u32,
        day: u32,
        #[comptime] lanes: SearchLanes,
    ) -> AddressBook {
        let mut slot = 0u32;
        if comptime!(lanes == SearchLanes::Plane) {
            slot = UNIT_POS_PLANE;
        }
        AddressBook {
            buyer,
            day,
            mine: Contact::load(tables, Contact::at(config, buyer, slot)),
            lanes,
        }
    }

    fn slot(&self, held: u32) -> u32 {
        match comptime!(self.lanes) {
            SearchLanes::Single => held,
            SearchLanes::Plane => UNIT_POS_PLANE,
        }
    }

    fn contact(&self, config: &EconomyConfig, tables: &MarketTables, held: u32) -> Contact {
        match comptime!(self.lanes) {
            SearchLanes::Single => Contact::load(tables, Contact::at(config, self.buyer, held)),
            SearchLanes::Plane => self.mine.clone(),
        }
    }

    fn standing(
        &self,
        config: &EconomyConfig,
        tables: &MarketTables,
        contact: &Contact,
    ) -> Relationship {
        contact.standing(config, tables, self.buyer, self.day)
    }

    pub fn record(
        &mut self,
        config: &EconomyConfig,
        tables: &mut MarketTables,
        trade: &Trade,
        key: u32,
    ) -> bool {
        let lanes = comptime!(self.lanes);
        let held = comptime!(match lanes {
            SearchLanes::Single => PORTFOLIO_SLOTS as u32,
            SearchLanes::Plane => 1,
        });
        let mut known = 0u32;
        let mut same = 0u32;
        let mut returning = 0u32;
        let mut weakest = Weakest::none();
        for at in 0..held {
            let contact = self.contact(config, tables, at);
            if contact.key == key {
                let relation = self.standing(config, tables, &contact);
                if relation.code == key {
                    same += 1;
                    if relation.peer == trade.peer {
                        known = self.slot(at) + 1;
                        returning = u32::cast_from(relation.last_trade < self.day);
                    }
                    weakest.consider(self.slot(at), relation.importance);
                }
            }
        }
        if comptime!(lanes == SearchLanes::Plane) {
            known = plane_max(known);
            same = plane_sum(same);
            returning = plane_max(returning);
        }
        if known == 0 && same < comptime!(RELATIONSHIPS_PER_GOOD) {
            weakest.forget();
            for at in 0..held {
                let contact = self.contact(config, tables, at);
                let mut importance = zero();
                if contact.key > 0 {
                    importance = self.standing(config, tables, &contact).importance;
                }
                weakest.consider(self.slot(at), importance);
            }
        }
        weakest.agree(lanes);
        let target = select(known > 0, known - 1, weakest.slot);
        let mut writes = known > 0 || !lt(trade.value, weakest.importance);
        if comptime!(lanes == SearchLanes::Plane) {
            writes = writes && target == UNIT_POS_PLANE;
        }
        if writes {
            let mut volume = zero();
            let mut importance = zero();
            if known > 0 {
                let contact = self.contact(config, tables, target);
                let relation = self.standing(config, tables, &contact);
                volume = relation.volume;
                importance = relation.importance;
            }
            let contact = Contact {
                key,
                peer: trade.peer,
                last_trade: self.day,
                volume: saturating_sum(volume, trade.quantity),
                weight: saturating_sum(importance, trade.value),
            };
            contact.store(tables, Contact::at(config, self.buyer, target));
            self.mine.hold(&contact);
        }
        returning == 1
    }
}
