use super::*;
use bad_econ_core::{system::Group, table::Ref};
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
    fn hold(&mut self, next: &Entry) {
        self.key = next.key;
        self.peer = next.peer;
        self.last_trade = next.last_trade;
        self.volume = next.volume;
        self.weight = next.weight;
    }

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
    let mut known = false;
    for slot in 0..const { PORTFOLIO_SLOTS as u32 } {
        let at = contact_of(config, buyer, slot);
        if contacts.at(at).key() == good {
            let contact = Entry::of(&contacts.at(at));
            known =
                known || (contact.peer == seller && contact.current(config, buyer, parameters.day));
        }
    }
    known
}

#[value]
struct Weakest {
    slot: u32,
    importance: Ticks,
}

#[calculation]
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

    fn agree(&mut self, group: &Group) {
        let least = group.least(self.importance);
        self.slot = group.minimum(select(equal(self.importance, least), self.slot, u32::MAX));
        self.importance = least;
    }
}

#[value]
pub struct AddressBook {
    buyer: u32,
    day: u32,
    first: Entry,
    group: Group,
}

#[calculation]
impl AddressBook {
    pub fn open(
        config: &EconomyConfig,
        contacts: &Contacts,
        buyer: u32,
        day: u32,
        group: &Group,
    ) -> AddressBook {
        AddressBook {
            buyer,
            day,
            first: Entry::live(contacts, contact_of(config, buyer, group.global_index(0))),
            group: group.clone(),
        }
    }

    fn contact(&self, config: &EconomyConfig, contacts: &Contacts, at: u32) -> Entry {
        let mut contact = self.first.clone();
        if at > 0 {
            contact.hold(&Entry::live(
                contacts,
                contact_of(config, self.buyer, self.group.global_index(at)),
            ));
        }
        contact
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
        &mut self,
        config: &EconomyConfig,
        tables: &MarketTables,
        contacts: &Contacts,
        trade: &Trade,
        key: u32,
    ) -> bool {
        let held = self.group.local_index(const { PORTFOLIO_SLOTS as u32 });
        let mut known = 0u32;
        let mut same = 0u32;
        let mut returning = 0u32;
        let mut weakest = Weakest::none();
        for at in 0..held {
            let contact = self.contact(config, contacts, at);
            if contact.key == key {
                let relation = self.standing(config, tables, &contact);
                if relation.code == key {
                    same += 1;
                    if relation.peer == trade.peer {
                        known = self.group.global_index(at) + 1;
                        returning = (relation.last_trade < self.day) as u32;
                    }
                    weakest.consider(self.group.global_index(at), relation.importance);
                }
            }
        }
        known = self.group.maximum(known);
        same = self.group.sum(same);
        returning = self.group.maximum(returning);
        if known == 0 && same < const { RELATIONSHIPS_PER_GOOD } {
            weakest.forget();
            for at in 0..held {
                let contact = self.contact(config, contacts, at);
                let mut importance = zero();
                if contact.key > 0 {
                    importance = self.standing(config, tables, &contact).importance;
                }
                weakest.consider(self.group.global_index(at), importance);
            }
        }
        weakest.agree(&self.group);
        let target = select(known > 0, known - 1, weakest.slot);
        let writes = known > 0 || !lt(trade.value, weakest.importance);
        if writes && self.group.owns(target) {
            let mut volume = zero();
            let mut importance = zero();
            if known > 0 {
                let contact = self.contact(config, contacts, self.group.local_index(target));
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
            contact.store(contacts, contact_of(config, self.buyer, target));
            if self.group.local_index(target) == 0 {
                self.first.hold(&contact);
            }
        }
        returning == 1
    }
}
