use crate::parallel::{Reduction, workgroup::combine};
use cubecl::prelude::*;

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

#[cube]
pub(super) fn reduce_tile(value: u32, #[comptime] tile: Tile, #[comptime] op: Reduction) -> u32 {
    let mut result = value;
    #[unroll]
    for level in 0..comptime!(tile.width().ilog2()) {
        let other = plane_shuffle_xor(result, comptime!(1u32 << level));
        result = combine::<u32>(result, other, op);
    }
    result
}

#[cube]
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
