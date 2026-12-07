use crate::simulation::economy::parameters::EconomyParameters;
use crate::simulation::storage::rows::ColumnIndex;
use crate::simulation::storage::words::ceildiv;
use cubecl::prelude::*;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::simulation) enum ScratchRegion {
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
    pub(in crate::simulation) const FILL_CURSORS: Self = Self::Totals;
    pub(in crate::simulation) const SORTED_MEMBERS: Self = Self::Totals;
    pub(in crate::simulation) const EMPTY_KEYS: Self = Self::RangeStarts;
    pub(in crate::simulation) const BLOCK_STATS: Self = Self::RangeLengths;
    pub(in crate::simulation) const INDEX_RANKS: Self = Self::Peers;
    pub(in crate::simulation) const INDEX_BLOCKS: Self = Self::Buyers;
    const REGIONS: usize = Self::Blocks as usize + 1;
    const TAIL_WORDS: usize = 512;

    pub(in crate::simulation) const fn start(self, count: usize) -> usize {
        self as usize * count
    }
}

impl ColumnIndex for ScratchRegion {
    fn column(self) -> u32 {
        self as u32
    }
}

pub(in crate::simulation) fn scratch_words(actors: usize) -> usize {
    actors * ScratchRegion::REGIONS + ScratchRegion::TAIL_WORDS
}

#[cube]
pub(in crate::simulation) fn scratch_slot(
    #[comptime] region: ScratchRegion,
    count: u32,
    row: u32,
) -> u32 {
    comptime!(region as u32) * count + row
}

#[cube]
pub(in crate::simulation) fn block_slot(#[comptime] list: u32, count: u32, block: u32) -> u32 {
    scratch_slot(
        ScratchRegion::Blocks,
        count,
        list * ceildiv(count, 2) + block,
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::simulation) enum TailSlot {
    AppendOrigin(u32),
    AppendWidth(u32),
    InitialQueue,
    RetryQueue,
    Claims,
    Ranges,
}

impl TailSlot {
    pub(in crate::simulation) const APPEND_LISTS: u32 = 16;

    const fn word(self) -> u32 {
        match self {
            Self::AppendOrigin(list) => 2 * list,
            Self::AppendWidth(list) => 2 * list + 1,
            Self::InitialQueue => 2 * Self::APPEND_LISTS,
            Self::RetryQueue => 2 * Self::APPEND_LISTS + 1,
            Self::Claims => 2 * Self::APPEND_LISTS + 2,
            Self::Ranges => 2 * Self::APPEND_LISTS + 8,
        }
    }
}

#[cube]
pub(in crate::simulation) fn tail_slot(actors: u32, #[comptime] slot: TailSlot) -> u32 {
    comptime!(ScratchRegion::REGIONS as u32) * actors + comptime!(slot.word())
}

#[cube]
pub(in crate::simulation) fn alternate_source(source: u32, count: u32) -> u32 {
    2 * count - source
}

#[derive(CubeType, Clone, Copy)]
pub(in crate::simulation) struct SortedOrders {
    source: u32,
    count: u32,
}

#[cube]
impl SortedOrders {
    pub(in crate::simulation) fn new(source: u32, count: u32) -> SortedOrders {
        SortedOrders { source, count }
    }

    pub(in crate::simulation) fn of(parameters: &EconomyParameters) -> SortedOrders {
        SortedOrders::new(parameters.sort_source, parameters.count)
    }

    pub(in crate::simulation) fn peer(&self, position: u32) -> u32 {
        self.source + position
    }

    pub(in crate::simulation) fn buyer(&self, position: u32) -> u32 {
        self.source + self.count + position
    }
}
