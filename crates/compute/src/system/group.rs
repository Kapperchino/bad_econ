use super::{Members, SystemParam, Unit};
use crate::parallel::{Reduction, prefix_sum, reduce};
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LaneMode {
    Plane,
    Shared,
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Winner {
    pub key: u32,
    pub id: u32,
    pub own: bool,
}

#[derive(CubeType)]
pub struct Group {
    members: Members,
    #[cube(comptime)]
    mode: LaneMode,
}

#[cube]
impl Group {
    pub fn over(members: Members, #[comptime] mode: LaneMode) -> Group {
        Group { members, mode }
    }

    pub fn lane(&self) -> u32 {
        self.members.unit
    }

    pub fn width(&self) -> u32 {
        self.members.width
    }

    pub fn leader(&self) -> bool {
        self.members.unit == 0
    }

    pub fn sum(&self, value: u32) -> u32 {
        match comptime!(self.mode) {
            LaneMode::Plane => plane_sum(value),
            LaneMode::Shared => reduce::<u32>(value, comptime!(Reduction::Sum), &self.members),
        }
    }

    pub fn minimum(&self, value: u32) -> u32 {
        match comptime!(self.mode) {
            LaneMode::Plane => plane_min(value),
            LaneMode::Shared => reduce::<u32>(value, comptime!(Reduction::Minimum), &self.members),
        }
    }

    pub fn maximum(&self, value: u32) -> u32 {
        match comptime!(self.mode) {
            LaneMode::Plane => plane_max(value),
            LaneMode::Shared => reduce::<u32>(value, comptime!(Reduction::Maximum), &self.members),
        }
    }

    pub fn count(&self, present: bool) -> u32 {
        self.sum(u32::cast_from(present))
    }

    pub fn prefix(&self, value: u32) -> u32 {
        match comptime!(self.mode) {
            LaneMode::Plane => plane_inclusive_sum(value),
            LaneMode::Shared => prefix_sum::<u32>(value, &self.members).inclusive,
        }
    }

    pub fn min_by(&self, key: u32, id: u32) -> Winner {
        self.winner(self.minimum(key), key, id)
    }

    pub fn max_by(&self, key: u32, id: u32) -> Winner {
        self.winner(self.maximum(key), key, id)
    }

    fn winner(&self, best: u32, key: u32, id: u32) -> Winner {
        let winner = self.minimum(select(key == best, id, u32::MAX));
        Winner {
            key: best,
            id: winner,
            own: key == best && id == winner,
        }
    }
}

impl SystemParam for Group {
    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        Group::__expand_over(unit.scope, Members::fetch(unit), unit.lane_mode)
    }
}
