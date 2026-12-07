use crate::simulation::storage::tiles::Words;
use cubecl::{intrinsic, prelude::*};

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum LaneMode {
    Single,
    Batched,
}

enumerated! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(u32)]
    pub(crate) enum LaneSlot {
        Control,
        Proposals,
        Scratch,
        Requests,
        Successes,
        Dispatches,
        Spatial,
        Prices,
        Markets,
        Brokers,
        ProducerFirms,
        ProducerBids,
        ProducerSellers,
    }
}

impl LaneSlot {
    pub(crate) const COUNT: usize = Self::ALL.len();
}

#[cube]
fn lane_start(lanes: &Words, lane: u32, #[comptime] slot: LaneSlot) -> u32 {
    let lane = lanes.get(comptime!(2 * LaneSlot::COUNT as u32) + lane);
    lane * lanes.get(comptime!(2 * slot as u32))
}

#[cube]
pub(crate) fn rebase_lane_buffer<E: CubePrimitive>(
    buffer: &mut Box<[E]>,
    lanes: &Words,
    lane: u32,
    #[comptime] slot: LaneSlot,
) {
    let start = lane_start(lanes, lane, slot) as usize;
    let words = lanes.get(comptime!(2 * slot as u32 + 1)) as usize;
    let window = unsafe { buffer.slice(start, start + words).as_boxed_unchecked() };
    intrinsic!(|_| { *buffer = window });
}

#[cube]
pub(crate) fn rebase_lane_words(
    words: &mut Words,
    lanes: &Words,
    lane: u32,
    #[comptime] slot: LaneSlot,
) {
    words.rebase(
        lane_start(lanes, lane, slot),
        lanes.get(comptime!(2 * slot as u32 + 1)),
    );
}
