mod sorted;
#[cfg(test)]
mod tests;
use crate::{
    model::prelude::*,
    storage::words::portion32,
    system::{Group, StandIns, SystemParam, Tile, Unit},
    table::{Key, KeyCount},
};
use sorted::Sorted;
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
    type Measure: Exchangeable;

    fn empty() -> Self;
    fn present(&self) -> bool;
    fn unranked(&self) -> bool;
    fn order(&self) -> u32;
    fn measure(value: &Self) -> Self::Measure;
    fn loss(value: &Self::Measure, other: &Self::Measure) -> f32;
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
        let whole = max(total, 1u32);
        let weight = select(self.included(), weight, 0u32);
        let before = min(self.group.capped_before(weight), whole);
        let through = before + min(weight, whole - before);
        portion32(amount, through, whole) - portion32(amount, before, whole)
    }

    fn flags<P: Portions>(&self, parts: &P) -> u32 {
        let mut flags = 0u32;
        for index in const { 0u32..const { P::count() } } {
            let entry = parts.part(index);
            flags |= (entry.present() as u32) << index;
        }
        flags
    }

    fn piece<P: Portions>(&self, parts: &P, index: u32) -> P::Item {
        let width = const { P::count() };
        let value = parts.part(index % width);
        P::Item::exchange(&value, &self.group, index / width)
    }

    pub fn compact<P: Portions>(&self, parts: &P) -> RankedRecord<P::Item> {
        let mut sorted = Sorted::<P::Item>::empty(const { Ranks::<K>::COUNT });
        let width = const { P::count() };
        if const { width <= u32::BITS } {
            let span = const { u32::BITS / width.max(1) };
            let offset = (self.position() % span) * width;
            let flags = self.flags::<P>(parts) << offset;
            for window in 0u32..const { Ranks::<K>::COUNT.div_ceil(span) } {
                let local = self.position() / span == window;
                let mut pending = self.sum(select(local, flags, 0u32));
                while pending != 0u32 {
                    let next = window * span * width + pending.trailing_zeros();
                    sorted.admit(&self.group, self.piece::<P>(parts, next));
                    pending &= pending - 1u32;
                }
            }
        } else {
            let pieces = const { Ranks::<K>::COUNT * width };
            let entries = (0u32..pieces)
                .map(|index| self.piece::<P>(parts, index))
                .filter(|entry| entry.present());
            for entry in entries {
                sorted.admit(&self.group, entry);
            }
        }
        sorted.record(&self.group)
    }
}
