use crate::ledger::TickLayout;

pub const WORD_BYTES: usize = size_of::<u32>();
pub const TICK_BYTES: usize = size_of::<u64>();
pub const TICK_WORDS: usize = TICK_BYTES / WORD_BYTES;
pub const WORD_BITS: u32 = u32::BITS;
pub const TICK_BITS: u32 = u64::BITS;
pub const WORD_TOP_BIT: u32 = WORD_BITS - 1;
pub const LOW_WORD: usize = TickLayout::LOW;
pub const HIGH_WORD: usize = TickLayout::HIGH;
pub const MIN_BUFFER_WORDS: usize = 4;
pub const NO_ACTOR: u32 = u32::MAX;

pub(in crate::simulation) fn encode(values: &[u64]) -> Vec<TickLayout> {
    values.iter().copied().map(TickLayout::from).collect()
}
pub(in crate::simulation) fn decode(words: &[u32]) -> Vec<u64> {
    bytemuck::cast_slice::<u32, TickLayout>(words)
        .iter()
        .copied()
        .map(u64::from)
        .collect()
}
