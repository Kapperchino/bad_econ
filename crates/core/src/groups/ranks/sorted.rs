use super::{Exchangeable, RankedItem, RankedRecord};
use crate::{model::prelude::*, system::Group};

const SLOT_BITS: u32 = 4;
const SLOTS: u32 = u32::BITS / SLOT_BITS;
const SLOT_MASK: u32 = (1 << SLOT_BITS) - 1;

#[value]
struct Order {
    low: u32,
    high: u32,
}

#[calculation]
impl Order {
    fn of(group: &Group, rank: u32, #[fixed] capacity: u32) -> Order {
        let shift = (rank % const { SLOTS }) * const { SLOT_BITS };
        let slot = group.lane() << shift;
        let low = group.sum(select(rank < const { capacity.min(SLOTS) }, slot, 0u32));
        let mut high = 0u32;
        if const { capacity > SLOTS } {
            high = group.sum(select(
                rank >= const { SLOTS } && rank < capacity,
                slot,
                0u32,
            ));
        }
        Order { low, high }
    }

    fn slot(&self, rank: u32) -> u32 {
        let word = select(rank < const { SLOTS }, self.low, self.high);
        let shift = (rank % const { SLOTS }) * const { SLOT_BITS };
        (word >> shift) & const { SLOT_MASK }
    }
}

#[value]
pub(super) struct Sorted<T: RankedItem> {
    entry: T,
    unranked: T,
    rank: u32,
    count: u32,
    vacancy: u32,
    #[fixed]
    capacity: u32,
}

#[calculation]
impl<T: RankedItem> Sorted<T> {
    pub(super) fn empty(#[fixed] capacity: u32) -> Sorted<T> {
        Sorted::<T> {
            entry: T::empty(),
            unranked: T::empty(),
            rank: capacity,
            count: 0u32,
            vacancy: 0u32,
            capacity,
        }
    }

    fn merge(&mut self, group: &Group) {
        let order = Order::of(group, self.rank, const { self.capacity });
        let last = const { self.capacity - 1 };
        let neighbor = order.slot(min(self.rank + 1, last));
        let value = T::measure(&self.entry);
        let other = T::Measure::exchange(&value, group, neighbor);
        let cost = select(
            self.rank < last,
            T::loss(&value, &other),
            const { f32::MAX },
        );
        let winner = group.min_loss(cost, self.rank);
        let next = T::exchange(&self.entry, group, neighbor);
        if self.rank == winner {
            self.entry = T::combine(&self.entry, &next);
        }
        let removed = winner + 1;
        self.vacancy = order.slot(removed);
        let shift = self.rank > removed && self.rank < const { self.capacity };
        self.rank = select(
            self.rank == removed,
            const { self.capacity },
            self.rank - shift as u32,
        );
        self.count = last;
    }

    fn insert(&mut self, group: &Group, incoming: T) {
        let occupied = self.rank < const { self.capacity };
        let at = group.count(occupied && self.entry.order() <= incoming.order());
        if group.lane() == self.vacancy {
            self.rank = at;
            self.entry = incoming;
        } else if occupied && self.rank >= at {
            self.rank += 1;
        }
        self.count += 1;
        self.vacancy = self.count;
        if self.count == const { self.capacity } {
            self.merge(group);
        }
    }

    pub(super) fn admit(&mut self, group: &Group, incoming: T) {
        if incoming.unranked() {
            self.unranked = T::combine(&self.unranked, &incoming);
        } else {
            self.insert(group, incoming);
        }
    }

    pub(super) fn record(&self, group: &Group) -> RankedRecord<T> {
        let position = group.lane();
        let order = Order::of(group, self.rank, const { self.capacity });
        let entry = T::exchange(&self.entry, group, order.slot(max(position, 1) - 1));
        let mut value = T::empty();
        if position == 0 {
            value = self.unranked;
        } else if position <= self.count {
            value = entry;
        }
        RankedRecord::<T> {
            value,
            count: self.count,
            position,
        }
    }
}
