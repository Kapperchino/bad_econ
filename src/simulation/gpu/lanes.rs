use cubecl::{intrinsic, prelude::*};

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum LaneMode {
    Single,
    Batched,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(in crate::simulation) enum LaneSlot {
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
    CommercialScratch,
    CommercialPrefixes,
    CommercialControl,
    CommercialDispatches,
    CommercialAmounts,
    ProducerFirms,
    ProducerBids,
    ProducerSellers,
}

impl LaneSlot {
    pub(in crate::simulation) const COUNT: usize = Self::ProducerSellers as usize + 1;
}

#[cube]
pub fn grid_cube() -> usize {
    CUBE_POS_X as usize + CUBE_POS_Y as usize * CUBE_COUNT_X as usize
}

#[cube]
pub fn grid_cubes() -> usize {
    CUBE_COUNT_X as usize * CUBE_COUNT_Y as usize
}

#[cube]
pub fn grid_position() -> usize {
    grid_cube() * CUBE_DIM as usize + UNIT_POS as usize
}

#[cube]
pub(in crate::simulation) fn rebase_lane_buffer<E: CubePrimitive>(
    buffer: &mut Box<[E]>,
    lanes: &[u32],
    #[comptime] slot: LaneSlot,
) {
    let lane = lanes[comptime!(2 * LaneSlot::COUNT) + CUBE_POS_Z as usize] as usize;
    let start = lane * lanes[comptime!(2 * slot as usize)] as usize;
    let words = lanes[comptime!(2 * slot as usize + 1)] as usize;
    let window = unsafe { buffer.slice(start, start + words).as_boxed_unchecked() };
    intrinsic!(|_| { *buffer = window });
}
