use super::{Members, StandIns, SystemParam, Unit};
use crate::{
    Device,
    capabilities::{PlaneOps, PlaneWidth, SIMDGROUP_WIDTH},
    parallel::{
        Reduction, prefix_sum, reduce,
        reduction::Folded,
        workgroup::{TickTree, WorkgroupTree},
    },
    storage::{
        flags::{FaultFlags, KernelFaults},
        layout::{HIGH_WORD, LOW_WORD},
        words::{CheckedTicks, Ticks, narrowed, native, ticks},
    },
};
use cubecl::{prelude::*, unexpanded};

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

const PIECE_BITS: u32 = u32::BITS - SIMDGROUP_WIDTH.ilog2();
const PIECES: u32 = u64::BITS.div_ceil(PIECE_BITS);
const _: () = assert!(PIECES == 3);

#[cube]
fn piece_of(amount: u64, #[comptime] piece: u32) -> u32 {
    let mask = comptime!((1u64 << PIECE_BITS) - 1);
    u32::cast_from((amount >> comptime!((piece * PIECE_BITS) as u64)) & mask)
}

#[cube]
fn restored(sum: u32, #[comptime] piece: u32) -> u64 {
    u64::cast_from(sum) << comptime!((piece * PIECE_BITS) as u64)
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
            LaneMode::Plane => {
                let lane = self.lane();
                let mut through = value;
                #[unroll]
                for step in 0..comptime!(SIMDGROUP_WIDTH.ilog2()) {
                    let apart = comptime!(1u32 << step).runtime();
                    let before = plane_shuffle(through, lane - min(apart, lane));
                    through += select(lane >= apart, before, 0u32);
                }
                through
            }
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

    pub fn total(&self, amount: Ticks) -> CheckedTicks {
        match comptime!(self.mode) {
            LaneMode::Single => CheckedTicks {
                value: amount,
                faults: KernelFaults::none(),
            },
            LaneMode::Plane | LaneMode::Shared => {
                let mut tree = TickTree::new(amount, &self.members);
                WorkgroupTree::reduce::<TickTree>(&mut tree, &self.members);
                CheckedTicks {
                    value: tree.values[0],
                    faults: tree.faults,
                }
            }
        }
    }

    pub fn folded(&self, lane: &Folded) -> CheckedTicks {
        match comptime!(self.mode) {
            LaneMode::Single => lane.checked(),
            LaneMode::Plane | LaneMode::Shared => lane.across(&self.members),
        }
    }

    pub fn checked_sum64(&self, amount: u64, control: &mut [u32]) -> u64 {
        match comptime!(self.mode) {
            LaneMode::Single => amount,
            LaneMode::Shared => native(self.total(narrowed(amount)).record(control)),
            LaneMode::Plane => {
                let low = plane_sum(piece_of(amount, comptime!(0u32)));
                let middle = plane_sum(piece_of(amount, comptime!(1u32)));
                let high = plane_sum(piece_of(amount, comptime!(2u32)));
                let lower = restored(low, comptime!(0u32)) + restored(middle, comptime!(1u32));
                let room =
                    (comptime!(u64::MAX).runtime() - lower) >> comptime!((2 * PIECE_BITS) as u64);
                if u64::cast_from(high) > room {
                    KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)).record(control);
                }
                lower + restored(high, comptime!(2u32))
            }
        }
    }

    pub fn sum64(&self, amount: u64) -> u64 {
        match comptime!(self.mode) {
            LaneMode::Single => amount,
            LaneMode::Plane => {
                let mut total = 0u64;
                #[unroll]
                for piece in 0..comptime!(PIECES) {
                    total += restored(plane_sum(piece_of(amount, piece)), piece);
                }
                total
            }
            LaneMode::Shared => reduce::<u64>(amount, comptime!(Reduction::Sum), &self.members),
        }
    }

    pub fn before64(&self, amount: u64) -> u64 {
        match comptime!(self.mode) {
            LaneMode::Single => u64::new(0),
            LaneMode::Plane => {
                let lane = self.lane();
                let mut through = amount;
                #[unroll]
                for step in 0..comptime!(SIMDGROUP_WIDTH.ilog2()) {
                    let apart = comptime!(1u32 << step).runtime();
                    let from = lane - min(apart, lane);
                    let low = plane_shuffle(u32::cast_from(through), from);
                    let high = plane_shuffle(u32::cast_from(through >> 32u64), from);
                    let before = u64::cast_from(low) | (u64::cast_from(high) << 32u64);
                    through += select(lane >= apart, before, 0u64);
                }
                through - amount
            }
            LaneMode::Shared => prefix_sum::<u64>(amount, &self.members).inclusive - amount,
        }
    }

    pub fn settle(&self) {
        sync_storage();
    }

    pub fn split(&self, start: u32, end: u32) -> Split {
        Split {
            first: start + self.lane(),
            end,
            stride: self.width(),
        }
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

#[derive(CubeType)]
#[allow(dead_code)]
pub struct Split {
    first: u32,
    end: u32,
    stride: u32,
}

impl IntoIterator for Split {
    type Item = u32;
    type IntoIter = std::vec::IntoIter<u32>;

    fn into_iter(self) -> Self::IntoIter {
        unexpanded!()
    }
}

impl Iterable for SplitExpand {
    type Item = NativeExpand<u32>;

    fn expand(self, scope: &Scope, body: &mut dyn FnMut(&Scope, Self::Item)) {
        range_stepped::expand(scope, self.first, self.end, self.stride).expand(scope, body);
    }

    fn expand_unroll(self, scope: &Scope, body: &mut dyn FnMut(&Scope, Self::Item)) {
        self.expand(scope, body);
    }
}

impl SystemParam for Group {
    fn stand_ins() -> StandIns {
        StandIns::Known(Vec::new())
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        Group::__expand_over(unit.scope, Members::fetch(unit), unit.lane_mode)
    }
}
