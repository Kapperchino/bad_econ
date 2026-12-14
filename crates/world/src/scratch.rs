use crate::parameters::EconomyParameters;
use bad_econ_compute::storage::rows::ColumnIndex;
use bad_econ_compute::storage::words::ceildiv;
use cubecl::prelude::*;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScratchRegion {
    Peers = 0,
    Buyers = 1,
    AlternatePeers = 2,
    AlternateBuyers = 3,
    Statuses = 4,
    RangeStarts = 5,
    RangeLengths = 6,
    Totals = 7,
    BoundsTree = 8,
    Evidence = 9,
    StagingA = 10,
    StagingB = 11,
    Blocks = 12,
}

impl ScratchRegion {
    const REGIONS: usize = Self::Blocks as usize + 1;
    const TAIL_WORDS: usize = 512;

    pub const fn start(self, count: usize) -> usize {
        self as usize * count
    }
}

impl ColumnIndex for ScratchRegion {
    fn column(self) -> u32 {
        self as u32
    }
}

pub fn scratch_words(actors: usize) -> usize {
    actors * ScratchRegion::REGIONS + ScratchRegion::TAIL_WORDS
}

#[cube]
pub fn scratch_slot(#[comptime] region: ScratchRegion, count: u32, row: u32) -> u32 {
    comptime!(region as u32) * count + row
}

#[cube]
pub fn block_slot(#[comptime] list: u32, count: u32, block: u32) -> u32 {
    scratch_slot(
        ScratchRegion::Blocks,
        count,
        list * ceildiv(count, 2) + block,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TailSlot {
    InitialQueue,
    RetryQueue,
    Claims,
    Ranges,
}

impl TailSlot {
    const fn word(self) -> u32 {
        match self {
            Self::InitialQueue => 0,
            Self::RetryQueue => 1,
            Self::Claims => 2,
            Self::Ranges => 8,
        }
    }
}

#[cube]
pub fn tail_slot(actors: u32, #[comptime] slot: TailSlot) -> u32 {
    comptime!(ScratchRegion::REGIONS as u32) * actors + comptime!(slot.word())
}

#[cube]
pub fn alternate_source(source: u32, count: u32) -> u32 {
    2 * count - source
}

#[derive(CubeType, Clone, Copy)]
pub struct SortedOrders {
    source: u32,
    count: u32,
}

#[cube]
impl SortedOrders {
    pub fn new(source: u32, count: u32) -> SortedOrders {
        SortedOrders { source, count }
    }

    pub fn of(parameters: &EconomyParameters) -> SortedOrders {
        SortedOrders::new(parameters.sort_source, parameters.count)
    }

    pub fn peer(&self, position: u32) -> u32 {
        self.source + position
    }

    pub fn buyer(&self, position: u32) -> u32 {
        self.source + self.count + position
    }
}
