use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use std::mem::offset_of;

pub const MAX_LEGS: usize = 16;
pub const LEG_WORDS: usize = size_of::<LegLayout>() / size_of::<u32>();
pub const EMPTY: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct TickLayout {
    low: u32,
    high: u32,
}
impl TickLayout {
    pub const LOW: usize = offset_of!(Self, low) / size_of::<u32>();
    pub const HIGH: usize = offset_of!(Self, high) / size_of::<u32>();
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
    pub const COORDINATE: usize = offset_of!(Self, coordinate) / size_of::<u32>();
    pub const DEBIT_LOW: usize = offset_of!(Self, debit.low) / size_of::<u32>();
    pub const DEBIT_HIGH: usize = offset_of!(Self, debit.high) / size_of::<u32>();
    pub const CREDIT_LOW: usize = offset_of!(Self, credit.low) / size_of::<u32>();
    pub const CREDIT_HIGH: usize = offset_of!(Self, credit.high) / size_of::<u32>();
    pub const AUTHORIZATION: usize = offset_of!(Self, authorization) / size_of::<u32>();
    pub const GUARD_LOW: usize = offset_of!(Self, guard.low) / size_of::<u32>();
    pub const GUARD_HIGH: usize = offset_of!(Self, guard.high) / size_of::<u32>();
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Coordinate(pub u32);

bitflags::bitflags! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct AuthorizationFlags: u32 {
        const EQUAL = 1 << 0;
        const AT_LEAST = 1 << 1;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Decision {
    Accepted,
    Rejected,
}
