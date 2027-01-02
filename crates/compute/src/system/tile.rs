use crate::parallel::{Reduction, workgroup::combine};
use bad_econ_compute::kernel::prelude::*;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq, PartialOrd, Ord)]
pub enum Tile {
    Pair,
    Quad,
    Eight,
    Sixteen,
}

impl Tile {
    pub const fn covering(items: usize) -> Option<Self> {
        match items {
            2 => Some(Self::Pair),
            3..=4 => Some(Self::Quad),
            5..=8 => Some(Self::Eight),
            9..=16 => Some(Self::Sixteen),
            _ => None,
        }
    }

    pub const fn width(self) -> u32 {
        2 << self as u32
    }
}

#[device_fn]
pub(super) fn reduce_tile(value: u32, #[comptime] tile: Tile, #[comptime] op: Reduction) -> u32 {
    let mut result = value;
    #[unroll]
    for level in 0..comptime!(tile.width().ilog2()) {
        let other = plane_shuffle_xor(result, comptime!(1u32 << level));
        result = combine::<u32>(result, other, op);
    }
    result
}

#[device_fn]
pub(super) fn prefix_tile(value: u32, lane: u32, #[comptime] tile: Tile) -> u32 {
    let mut result = value;
    #[unroll]
    for level in 0..comptime!(tile.width().ilog2()) {
        let distance = comptime!(1u32 << level).runtime();
        let other = plane_shuffle(result, UNIT_POS_PLANE - min(lane, distance));
        result += select(lane >= distance, other, 0u32);
    }
    result
}

#[device_fn]
pub(super) fn before_tile(value: u32, lane: u32, #[comptime] tile: Tile) -> u32 {
    let previous = plane_shuffle(value, UNIT_POS_PLANE - min(lane, 1u32));
    let mut result = select(lane > 0, previous, 0u32);
    #[unroll]
    for level in 0..comptime!(tile.width().ilog2()) {
        let distance = comptime!(1u32 << level).runtime();
        let other = plane_shuffle(result, UNIT_POS_PLANE - min(lane, distance));
        result += select(lane >= distance, min(other, u32::MAX - result), 0u32);
    }
    result
}
