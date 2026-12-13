use super::{SystemParam, Unit};
use bad_econ_compute::{
    parallel::{Reduction, prefix_sum, reduce},
    system::Members,
};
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
    pub fn over(unit: u32, width: u32, item: u32, group: u32, #[comptime] mode: LaneMode) -> Group {
        Group {
            members: Members {
                unit,
                width,
                item,
                group,
            },
            mode,
        }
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

    pub fn broadcast(&self, value: u32) -> u32 {
        self.sum(select(self.leader(), value, 0u32))
    }

    pub fn min_by(&self, key: u32, id: u32) -> Winner {
        let best = self.minimum(key);
        let winner = self.minimum(select(key == best, id, u32::MAX));
        Winner {
            key: best,
            id: winner,
            own: key == best && id == winner,
        }
    }

    pub fn max_by(&self, key: u32, id: u32) -> Winner {
        let best = self.maximum(key);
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
        let place = unit.place();
        Group::__expand_over(
            unit.scope(),
            place.lane,
            place.width,
            place.thread,
            place.item,
            unit.lane_mode(),
        )
    }
}
