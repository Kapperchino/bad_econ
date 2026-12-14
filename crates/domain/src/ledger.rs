use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use std::mem::offset_of;

pub const MAX_LEGS: usize = 16;
pub const LEG_WORDS: usize = words(size_of::<LegLayout>());
pub const EMPTY: u32 = u32::MAX;

pub(crate) const fn words(bytes: usize) -> usize {
    bytes / size_of::<u32>()
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct TickLayout {
    low: u32,
    high: u32,
}
impl TickLayout {
    pub const LOW: usize = words(offset_of!(Self, low));
    pub const HIGH: usize = words(offset_of!(Self, high));
}
impl From<u64> for TickLayout {
    fn from(value: u64) -> Self {
        Self {
            low: value as u32,
            high: (value >> u32::BITS) as u32,
        }
    }
}
impl From<TickLayout> for u64 {
    fn from(value: TickLayout) -> Self {
        Self::from(value.low) | (Self::from(value.high) << u32::BITS)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct LegLayout {
    coordinate: u32,
    debit: TickLayout,
    credit: TickLayout,
    authorization: u32,
    guard: TickLayout,
}
impl LegLayout {
    pub const COORDINATE: usize = words(offset_of!(Self, coordinate));
    pub const DEBIT_LOW: usize = words(offset_of!(Self, debit.low));
    pub const DEBIT_HIGH: usize = words(offset_of!(Self, debit.high));
    pub const CREDIT_LOW: usize = words(offset_of!(Self, credit.low));
    pub const CREDIT_HIGH: usize = words(offset_of!(Self, credit.high));
    pub const AUTHORIZATION: usize = words(offset_of!(Self, authorization));
    pub const GUARD_LOW: usize = words(offset_of!(Self, guard.low));
    pub const GUARD_HIGH: usize = words(offset_of!(Self, guard.high));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Coordinate(pub u32);

bitflags::bitflags! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct AuthorizationFlags: u32 {
        const EQUAL = 1 << 0;
        const AT_LEAST = 1 << 1;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Decision {
    Accepted,
    Rejected,
}
