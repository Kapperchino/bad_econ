use super::*;
use bad_econ_core::{
    system::Group,
    table::{Reads, Ref, Unique},
};
use bad_econ_domain::commerce::{PORTFOLIO_SLOTS, RELATIONSHIPS_PER_GOOD};
use bad_econ_world::{
    commerce::portfolios::contact_of,
    tables::{Contact, ContactView, Contacts, contact},
};

pub trait ReadsContacts:
    Reads<contact::key>
    + Reads<contact::last_trade>
    + Reads<contact::peer>
    + Reads<contact::volume>
    + Reads<contact::weight>
    + 'static
{
}

impl<A> ReadsContacts for A where
    A: Reads<contact::key>
        + Reads<contact::last_trade>
        + Reads<contact::peer>
        + Reads<contact::volume>
        + Reads<contact::weight>
        + 'static
{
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
        tables: &MarketTables,
        contacts: &Contacts,
        parameters: &EconomyParameters,
        #[comptime] connection: Connection,
        group: &Group,
    ) -> bool {
        let key = Connection::code(parameters.traded_good(), connection);
        let mut book = AddressBook::open(config, contacts, self.buyer, parameters.day, group);
        book.record(config, tables, contacts, self, key)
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
struct Entry {
    key: u32,
    peer: u32,
    last_trade: u32,
    volume: Ticks,
    weight: Ticks,
}

#[cube]
impl Entry {
    fn hold(&mut self, next: &Entry) {
        self.key = next.key;
        self.peer = next.peer;
        self.last_trade = next.last_trade;
        self.volume = next.volume;
        self.weight = next.weight;
    }

    fn of<A: ReadsContacts>(contact: &ContactView<A>) -> Entry {
        Entry {
            key: contact.key(),
            peer: contact.peer(),
            last_trade: contact.last_trade(),
            volume: contact.volume(),
            weight: contact.weight(),
        }
    }

    fn live(contacts: &Contacts, at: Ref<Contact>) -> Entry {
        Entry::of(&contacts.live(at))
    }

    fn store(&self, contacts: &Contacts, at: Ref<Contact>) {
        let mut contact = contacts.claim(Unique::<Contact>::assume(at));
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
pub(super) fn knows_supplier<A: ReadsContacts>(
    config: &EconomyConfig,
    contacts: &Contacts<A>,
    buyer: u32,
    seller: u32,
    parameters: &EconomyParameters,
) -> bool {
    let good = parameters.traded_good();
    let mut known = false;
    for slot in 0..comptime!(PORTFOLIO_SLOTS as u32) {
        let at = contact_of(config, buyer, slot);
        if contacts.at(at).key() == good {
            let contact = Entry::of::<A>(&contacts.at(at));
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

    fn agree(&mut self, group: &Group) {
        let least = group.least(self.importance);
        self.slot = group.minimum(select(equal(self.importance, least), self.slot, u32::MAX));
        self.importance = least;
    }
}

#[derive(CubeType)]
pub(crate) struct AddressBook {
    buyer: u32,
    day: u32,
    first: Entry,
    group: Group,
}

#[cube]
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
            first: Entry::live(contacts, contact_of(config, buyer, group.lane())),
            group: group.clone(),
        }
    }

    fn slot(&self, at: u32) -> u32 {
        self.group.lane() + at * self.group.width()
    }

    fn contact(&self, config: &EconomyConfig, contacts: &Contacts, at: u32) -> Entry {
        let mut contact = self.first.clone();
        if at > 0 {
            contact.hold(&Entry::live(
                contacts,
                contact_of(config, self.buyer, self.slot(at)),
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
        let held = comptime!(PORTFOLIO_SLOTS as u32) / self.group.width();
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
                        known = self.slot(at) + 1;
                        returning = u32::cast_from(relation.last_trade < self.day);
                    }
                    weakest.consider(self.slot(at), relation.importance);
                }
            }
        }
        known = self.group.maximum(known);
        same = self.group.sum(same);
        returning = self.group.maximum(returning);
        if known == 0 && same < comptime!(RELATIONSHIPS_PER_GOOD) {
            weakest.forget();
            for at in 0..held {
                let contact = self.contact(config, contacts, at);
                let mut importance = zero();
                if contact.key > 0 {
                    importance = self.standing(config, tables, &contact).importance;
                }
                weakest.consider(self.slot(at), importance);
            }
        }
        weakest.agree(&self.group);
        let target = select(known > 0, known - 1, weakest.slot);
        let writes = known > 0 || !lt(trade.value, weakest.importance);
        if writes && target % self.group.width() == self.group.lane() {
            let mut volume = zero();
            let mut importance = zero();
            if known > 0 {
                let contact = self.contact(config, contacts, target / self.group.width());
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
            if target < self.group.width() {
                self.first.hold(&contact);
            }
        }
        returning == 1
    }
}
