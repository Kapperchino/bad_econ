use super::*;
use bad_econ_core::{model::query::Choice, table::Ref};
use bad_econ_domain::commerce::{PORTFOLIO_SLOTS, RELATIONSHIPS_PER_GOOD};
use bad_econ_world::{
    commerce::portfolios::contact_of,
    tables::{Contact, ContactView, Contacts},
};

#[derive(Clone, Copy)]
pub enum Connection {
    Supplier,
    Broker,
}

#[calculation]
impl Connection {
    pub fn code(good: u32, #[fixed] connection: Connection) -> u32 {
        good + const {
            match connection {
                Connection::Supplier => 0,
                Connection::Broker => Good::COUNT as u32,
            }
        }
    }
}

#[value]
pub struct Trade {
    pub buyer: u32,
    pub peer: u32,
    pub quantity: Ticks,
    pub value: Ticks,
}

#[value]
struct Relationship {
    peer: u32,
    code: u32,
    volume: Ticks,
    last_trade: u32,
    importance: Ticks,
}

#[value]
#[derive(Clone)]
struct Entry {
    key: u32,
    peer: u32,
    last_trade: u32,
    volume: Ticks,
    weight: Ticks,
}

#[calculation]
impl Entry {
    fn of(contact: &ContactView) -> Entry {
        Entry {
            key: contact.key,
            peer: contact.peer,
            last_trade: contact.last_trade,
            volume: contact.volume,
            weight: contact.weight,
        }
    }

    fn live(contacts: &Contacts, at: Ref<Contact>) -> Entry {
        Entry::of(&contacts.live(at))
    }

    fn store(&self, contacts: &Contacts, at: Ref<Contact>) {
        let mut contact = contacts.claim_at(at);
        contact.set_key(self.key);
        contact.set_peer(self.peer);
        contact.set_last_trade(self.last_trade);
        contact.set_volume(self.volume);
        contact.set_weight(self.weight);
    }

    fn current(&self, config: &EconomyConfig, buyer: u32, day: u32) -> bool {
        self.peer < config.actors
            && self.peer != buyer
            && self.last_trade <= day
            && day - min(day, self.last_trade) < (const { CommercialNetworks::RELATIONSHIP_DAYS })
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
                let good = (self.key - 1) % const { Good::COUNT as u32 };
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

#[calculation]
fn saturating_sum(left: Ticks, right: Ticks) -> Ticks {
    let sum = plus(left, right);
    select(sum.faults.is_empty(), sum.value, ticks(u32::MAX, u32::MAX))
}

#[calculation]
fn decayed(amount: Ticks, age: u32) -> Ticks {
    let days = const { CommercialNetworks::RELATIONSHIP_DAYS };
    ratio_fixed(amount, days - age, days).value
}

#[calculation]
pub(super) fn knows_supplier(
    config: &EconomyConfig,
    contacts: &Contacts,
    buyer: u32,
    seller: u32,
    parameters: &EconomyParameters,
) -> bool {
    let good = parameters.traded_good();
    (0u32..const { PORTFOLIO_SLOTS as u32 })
        .filter(|slot| contacts.at(contact_of(config, buyer, slot)).key() == good)
        .fold(false, |known, slot| {
            let contact = Entry::of(&contacts.at(contact_of(config, buyer, slot)));
            known || (contact.peer == seller && contact.current(config, buyer, parameters.day))
        })
}

#[value]
#[aggregate]
struct Connections {
    #[maximum]
    known: u32,
    same: u32,
    #[maximum]
    returning: u32,
}

#[value]
pub struct AddressBook {
    buyer: u32,
    day: u32,
}

#[calculation]
impl AddressBook {
    pub fn open(buyer: u32, day: u32) -> AddressBook {
        AddressBook { buyer, day }
    }

    fn contact(&self, config: &EconomyConfig, contacts: &Contacts, at: u32) -> Entry {
        Entry::live(contacts, contact_of(config, self.buyer, at))
    }

    fn standing(
        &self,
        config: &EconomyConfig,
        tables: &MarketTables,
        contact: &Entry,
    ) -> Relationship {
        contact.standing(config, tables, self.buyer, self.day)
    }

    pub fn record(
        &self,
        config: &EconomyConfig,
        tables: &MarketTables,
        contacts: &Contacts,
        trade: &Trade,
        key: u32,
    ) -> bool {
        let slots = const { PORTFOLIO_SLOTS as u32 };
        let mut weakest = Choice::empty();
        let links = (0u32..slots).reduce(
            Connections {
                known: 0,
                same: 0,
                returning: 0,
            },
            |links, at| {
                let contact = self.contact(config, contacts, at);
                if contact.key == key {
                    let relation = self.standing(config, tables, &contact);
                    if relation.code == key {
                        links.same += 1;
                        if relation.peer == trade.peer {
                            links.known = at + 1;
                            links.returning = (relation.last_trade < self.day) as u32;
                        }
                        weakest.consider(relation.importance, at, at);
                    }
                }
            },
        );
        let known = links.known;
        if known == 0 && links.same < const { RELATIONSHIPS_PER_GOOD } {
            weakest = Choice::empty();
            (0u32..slots).for_each(|at| {
                let contact = self.contact(config, contacts, at);
                let mut importance = zero();
                if contact.key > 0 {
                    importance = self.standing(config, tables, &contact).importance;
                }
                weakest.consider(importance, at, at);
            });
        }
        let replace = query(weakest.minimum());
        let target = select(known > 0, known - 1, replace.index);
        let writes = known > 0 || !lt(trade.value, replace.key);
        (0u32..slots)
            .filter(|at| writes && at == target)
            .for_each(|at| {
                let mut volume = zero();
                let mut importance = zero();
                if known > 0 {
                    let contact = self.contact(config, contacts, at);
                    let relation = self.standing(config, tables, &contact);
                    volume = relation.volume;
                    importance = relation.importance;
                }
                let contact = Entry {
                    key,
                    peer: trade.peer,
                    last_trade: self.day,
                    volume: saturating_sum(volume, trade.quantity),
                    weight: saturating_sum(importance, trade.value),
                };
                contact.store(contacts, contact_of(config, self.buyer, at));
            });
        links.returning == 1
    }
}
