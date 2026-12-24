use crate::{Ticks, record};
use bad_econ_compute::storage::layout::LOW_WORD;
use cubecl::prelude::*;

#[record]
pub struct Trade {
    pub claim: u32,
    pub offer: u32,
    pub amount: Ticks,
}

#[cube]
impl Trade {
    pub fn units_between(&self, buyer: u32, seller: u32) -> u32 {
        select(buyer == seller, 0u32, self.amount.extract(LOW_WORD))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sharing {
    InTurn,
    ProRata,
    CheapestFirst,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PriceOrder {
    CheapestFirst,
    DearestFirst,
}

const EXEMPT_SHIFT: u32 = 16;

#[derive(CubeType)]
pub struct Welcome {
    pub access: u32,
    pub limit: u32,
}

impl Welcome {
    pub const fn exempt(kinds: u32) -> u32 {
        kinds << EXEMPT_SHIFT
    }
}

#[cube]
impl Welcome {
    pub(super) fn tolerates(&self, kind: u32, cost: u32) -> bool {
        (self.access >> (kind + comptime!(EXEMPT_SHIFT))) & 1 == 1 || cost <= self.limit
    }

    pub(super) fn dearest(&self) -> u32 {
        select(
            self.access >> comptime!(EXEMPT_SHIFT) == 0,
            self.limit,
            u32::MAX,
        )
    }

    pub(super) fn accepts(&self, kind: u32, cost: u32) -> bool {
        (self.access >> kind) & 1 == 1 && self.tolerates(kind, cost)
    }
}

#[derive(CubeType, CubeLaunch, Clone, Copy, Debug, PartialEq, Eq)]
#[expand(derive(Clone, Copy))]
pub struct Fare {
    pub speed: u32,
    pub reach: u32,
    pace: u32,
}

impl Fare {
    pub const FREE: Self = Self::new(1, u32::MAX);

    pub const fn new(speed: u32, reach: u32) -> Self {
        Self {
            speed,
            reach,
            pace: u32::MAX / speed,
        }
    }

    pub(super) fn launch(self) -> FareLaunch {
        FareLaunch {
            speed: self.speed,
            reach: self.reach,
            pace: self.pace,
        }
    }
}

#[cube]
impl Fare {
    pub(super) fn trips(&self, distance: u32) -> u32 {
        let least = u32::mul_hi(distance, self.pace);
        let left = distance - least * self.speed;
        least + u32::cast_from(left > 0) + u32::cast_from(left > self.speed)
    }
}

#[cube]
pub(super) fn gap(here: u32, there: u32) -> u32 {
    max(here, there) - min(here, there)
}
