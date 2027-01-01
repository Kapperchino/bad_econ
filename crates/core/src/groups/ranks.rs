use crate::{
    model::{prelude::*, query::Allocation},
    system::{Group, StandIns, SystemParam, Tile, Unit},
    table::{Key, KeyCount},
};
use std::marker::PhantomData;

#[value]
pub struct Ranks<K: Key> {
    group: Group,
    #[fixed]
    key: PhantomData<K>,
}

impl<K: Key> Ranks<K> {
    const COUNT: u32 = match K::COUNT {
        KeyCount::Fixed(count) => count,
        KeyCount::Named(_) => panic!("ranked keys require a fixed number of entries"),
    };

    pub const TILE: Tile =
        Tile::covering(Self::COUNT as usize).expect("ranked keys require 2 to 16 entries");
}

impl<K: Key> SystemParam for Ranks<K> {
    fn stand_ins() -> StandIns {
        Group::stand_ins()
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        RanksExpand {
            group: Group::fetch(unit),
            key: PhantomData,
        }
    }
}

#[calculation]
pub trait Exchangeable: CubeType + Sized {
    fn exchange(value: &Self, group: &Group, lane: u32) -> Self;
}

#[calculation]
pub trait RankedItem: Exchangeable + Copy + CubeType<ExpandType: Assign + Copy> {
    fn empty() -> Self;
    fn present(&self) -> bool;
    fn unranked(&self) -> bool;
    fn order(&self) -> u32;
    fn loss(value: &Self, other: &Self) -> f32;
    fn combine(value: &Self, other: &Self) -> Self;
}

#[calculation]
pub trait Portions: CubeType {
    type Item: RankedItem;
    fn count() -> u32;
    fn part(&self, index: u32) -> Self::Item;
}

#[value]
pub struct RankedRecord<T: RankedItem> {
    pub value: T,
    pub count: u32,
    pub position: u32,
}

#[value]
struct Sorted<T: RankedItem> {
    entry: T,
    unranked: T,
    count: u32,
}

#[calculation]
impl<T: RankedItem> Sorted<T> {
    fn empty() -> Sorted<T> {
        Sorted::<T> {
            entry: T::empty(),
            unranked: T::empty(),
            count: 0u32,
        }
    }

    fn merge(&mut self, group: &Group) {
        let rank = group.lane();
        let next = T::exchange(&self.entry, group, min(rank + 1, self.count - 1));
        let cost = select(
            rank + 1 < self.count,
            T::loss(&self.entry, &next),
            const { f32::MAX },
        );
        let winner = group.min_loss(cost, rank);
        if rank == winner {
            self.entry = T::combine(&self.entry, &next);
        } else if rank > winner {
            self.entry = next;
        }
        self.count -= 1;
    }

    fn admit(&mut self, group: &Group, incoming: T, capacity: u32) {
        if incoming.unranked() {
            self.unranked = T::combine(&self.unranked, &incoming);
        } else {
            let rank = group.lane();
            let at = group.count(rank < self.count && self.entry.order() <= incoming.order());
            let previous = T::exchange(&self.entry, group, max(rank, 1) - 1);
            if rank == at {
                self.entry = incoming;
            } else if rank > at {
                self.entry = previous;
            }
            self.count += 1;
            if self.count == capacity {
                self.merge(group);
            }
        }
    }

    fn record(&self, group: &Group) -> RankedRecord<T> {
        let position = group.lane();
        let entry = T::exchange(&self.entry, group, max(position, 1) - 1);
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

#[calculation]
impl<K: Key> Ranks<K> {
    pub fn position(&self) -> u32 {
        min(self.group.lane(), const { Ranks::<K>::COUNT - 1 })
    }

    fn included(&self) -> bool {
        self.group.lane() < const { Ranks::<K>::COUNT }
    }

    pub fn sum(&self, value: u32) -> u32 {
        self.group.sum(select(self.included(), value, 0u32))
    }

    pub fn total(&self, value: u64) -> u64 {
        self.group.sum64(select(self.included(), value, 0u64))
    }

    pub fn allocate(&self, amount: u32, weight: u32, total: u32) -> u32 {
        let mut allocation = Allocation::new(amount as u64, total);
        allocation.next(&self.group, select(self.included(), weight, 0u32) as u64) as u32
    }

    fn piece<P: Portions>(&self, parts: &P, index: u32) -> P::Item {
        let value = parts.part(index % P::count());
        P::Item::exchange(&value, &self.group, index / P::count())
    }

    pub fn compact<P: Portions>(&self, parts: &P) -> RankedRecord<P::Item> {
        let mut sorted = Sorted::<P::Item>::empty();
        let entries = (0u32..const { Ranks::<K>::COUNT } * P::count())
            .map(|index| self.piece::<P>(parts, index))
            .filter(|entry| entry.present());
        for entry in entries {
            sorted.admit(&self.group, entry, const { Ranks::<K>::COUNT });
        }
        sorted.record(&self.group)
    }
}
