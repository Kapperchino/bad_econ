use super::{Members, SystemParam, Unit};
use crate::{
    Device,
    capabilities::{PlaneOps, PlaneWidth, SIMDGROUP_WIDTH},
    parallel::{Reduction, prefix_sum, reduce},
    storage::{
        layout::{HIGH_WORD, LOW_WORD},
        words::{Ticks, ticks},
    },
};
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LaneMode {
    Plane,
    Shared,
    Single,
}

impl LaneMode {
    pub fn of(device: &Device) -> Self {
        let capabilities = device.capabilities;
        match (capabilities.plane_ops, capabilities.plane_width()) {
            (PlaneOps::Supported, PlaneWidth::Fixed(SIMDGROUP_WIDTH)) => Self::Plane,
            _ => Self::Shared,
        }
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Winner {
    pub key: u32,
    pub id: u32,
    pub own: bool,
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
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

    pub fn alone() -> Group {
        Group {
            members: Members {
                unit: 0u32,
                width: 1u32,
                item: 0u32,
                group: 0u32,
                part: 0u32,
            },
            mode: LaneMode::Single,
        }
    }

    pub fn lane(&self) -> u32 {
        match comptime!(self.mode) {
            LaneMode::Single => 0u32,
            LaneMode::Plane | LaneMode::Shared => self.members.unit,
        }
    }

    pub fn width(&self) -> u32 {
        match comptime!(self.mode) {
            LaneMode::Single => 1u32,
            LaneMode::Plane | LaneMode::Shared => self.members.width,
        }
    }

    pub fn leader(&self) -> bool {
        self.lane() == 0
    }

    pub fn sum(&self, value: u32) -> u32 {
        match comptime!(self.mode) {
            LaneMode::Single => value,
            LaneMode::Plane => plane_sum(value),
            LaneMode::Shared => reduce::<u32>(value, comptime!(Reduction::Sum), &self.members),
        }
    }

    pub fn minimum(&self, value: u32) -> u32 {
        match comptime!(self.mode) {
            LaneMode::Single => value,
            LaneMode::Plane => plane_min(value),
            LaneMode::Shared => reduce::<u32>(value, comptime!(Reduction::Minimum), &self.members),
        }
    }

    pub fn maximum(&self, value: u32) -> u32 {
        match comptime!(self.mode) {
            LaneMode::Single => value,
            LaneMode::Plane => plane_max(value),
            LaneMode::Shared => reduce::<u32>(value, comptime!(Reduction::Maximum), &self.members),
        }
    }

    pub fn count(&self, present: bool) -> u32 {
        self.sum(u32::cast_from(present))
    }

    pub fn prefix(&self, value: u32) -> u32 {
        match comptime!(self.mode) {
            LaneMode::Single => value,
            LaneMode::Plane => plane_inclusive_sum(value),
            LaneMode::Shared => prefix_sum::<u32>(value, &self.members).inclusive,
        }
    }

    pub fn least(&self, amount: Ticks) -> Ticks {
        let high = amount.extract(HIGH_WORD);
        let least_high = self.minimum(high);
        let low = select(high == least_high, amount.extract(LOW_WORD), u32::MAX);
        ticks(self.minimum(low), least_high)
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
