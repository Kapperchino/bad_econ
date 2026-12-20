use bytemuck::{Pod, Zeroable};
use std::mem::offset_of;

const fn words(bytes: usize) -> usize {
    bytes / size_of::<u32>()
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct TickLayout {
    pub low: u32,
    pub high: u32,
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
