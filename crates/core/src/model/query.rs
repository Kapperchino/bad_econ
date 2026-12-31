use crate::{
    fault::{ArithmeticOverflow, DanglingReference, FaultId, Faults},
    system::Group,
};
use cubecl::prelude::*;

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Match {
    pub index: u32,
    pub key: u32,
}

#[cube]
impl Match {
    pub fn found(&self) -> bool {
        self.index != u32::MAX
    }

    pub fn index_or(&self, fallback: u32) -> u32 {
        select(self.found(), self.index, fallback)
    }

    pub fn key_or(&self, fallback: u32) -> u32 {
        select(self.found(), self.key, fallback)
    }
}

#[cube]
pub fn best(group: &Group, key: u32, index: u32, #[comptime] order: Order) -> Match {
    let key_best = match comptime!(order) {
        Order::Ascending => group.minimum(key),
        Order::Descending => group.maximum(key),
    };
    let first = group.minimum(select(key == key_best, index, u32::MAX));
    Match {
        index: first,
        key: key_best,
    }
}

#[derive(Clone, Copy)]
pub enum Order {
    Ascending,
    Descending,
}

#[cube]
pub fn add(total: u64, amount: u64, faults: &mut Faults) -> u64 {
    let sum = total + amount;
    faults.raise(comptime!(FaultId::of::<ArithmeticOverflow>()), sum < total);
    sum
}

#[cube]
pub fn total(group: &Group, value: u64, faults: &mut Faults) -> u64 {
    let low = group.sum64(value & 0xffff_ffffu64);
    let high = group.sum64(value >> 32u64) + (low >> 32u64);
    faults.raise(
        comptime!(FaultId::of::<ArithmeticOverflow>()),
        high > 0xffff_ffffu64,
    );
    (high << 32u64) | (low & 0xffff_ffffu64)
}

#[cube]
pub fn total32(group: &Group, value: u64, faults: &mut Faults) -> u32 {
    let sum = group.sum64(value);
    faults.raise(
        comptime!(FaultId::of::<ArithmeticOverflow>()),
        sum > 0xffff_ffffu64,
    );
    u32::cast_from(sum)
}

#[cube]
pub fn bucket(key: u32, #[comptime] count: usize, faults: &mut Faults) -> u32 {
    let width = comptime!(capacity(count) as u32);
    faults.raise(comptime!(FaultId::of::<DanglingReference>()), key >= width);
    min(key, width - 1)
}

#[derive(CubeType)]
pub struct Matches {
    keys: Array<u32>,
    indices: Array<u32>,
    #[cube(comptime)]
    count: usize,
    #[cube(comptime)]
    order: Order,
}

#[cube]
impl Matches {
    pub fn new(#[comptime] count: usize, #[comptime] order: Order) -> Matches {
        let empty = match comptime!(order) {
            Order::Ascending => u32::MAX.runtime(),
            Order::Descending => 0u32.runtime(),
        };
        Matches {
            keys: super::filled::<u32>(empty, comptime!(count)),
            indices: super::filled::<u32>(u32::MAX, comptime!(count)),
            count: comptime!(count),
            order: comptime!(order),
        }
    }

    pub fn consider(&mut self, slot: u32, index: u32, key: u32) {
        let at = slot as usize;
        let previous = self.keys[at];
        let better = match comptime!(self.order) {
            Order::Ascending => key < previous,
            Order::Descending => key > previous,
        };
        if better || self.indices[at] == u32::MAX {
            self.keys[at] = key;
            self.indices[at] = index;
        }
    }

    pub fn finish(&mut self, group: &Group) {
        for slot in 0..comptime!(self.count) {
            let chosen = best(
                group,
                self.keys[slot],
                self.indices[slot],
                comptime!(self.order),
            );
            self.keys[slot] = chosen.key;
            self.indices[slot] = chosen.index;
        }
    }

    pub fn at(&self, key: u32) -> Match {
        let count = comptime!(self.count as u32);
        let slot = min(key, count - 1) as usize;
        Match {
            index: select(key < count, self.indices[slot], u32::MAX),
            key: self.keys[slot],
        }
    }
}

#[derive(CubeType)]
pub struct Totals {
    amounts: Array<u64>,
    #[cube(comptime)]
    count: usize,
}

#[cube]
impl Totals {
    pub fn new(#[comptime] count: usize) -> Totals {
        Totals {
            amounts: super::filled::<u64>(0, comptime!(count)),
            count: comptime!(count),
        }
    }

    pub fn include(&mut self, key: u32, value: u64, faults: &mut Faults) {
        self.amounts[key as usize] = add(self.amounts[key as usize], value, faults);
    }

    pub fn finish(&mut self, group: &Group, faults: &mut Faults) {
        for slot in 0..comptime!(self.count) {
            self.amounts[slot] = total(group, self.amounts[slot], faults);
        }
    }

    pub fn at(&self, key: u32) -> u64 {
        let count = comptime!(self.count as u32);
        select(
            key < count,
            self.amounts[min(key, count - 1) as usize],
            0u64,
        )
    }
}

#[cube]
pub fn first(group: &Group, index: u32) -> Match {
    let index = group.minimum(index);
    Match { index, key: index }
}

pub const fn capacity(count: usize) -> usize {
    assert!(count > 0 && count <= u32::MAX as usize);
    count
}
