use super::*;
use crate::simulation::storage::rows::ColumnIndex;

macro_rules! column_index {
    ($($column:ty),+ $(,)?) => {
        $(impl ColumnIndex for $column {
            fn column(self) -> u32 {
                self as u32
            }
        })+
    };
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::simulation) enum SearchColumn {
    Jobs = 0,
    WantedLow = 1,
    WantedHigh = 2,
    PowerLow = 3,
    PowerHigh = 4,
    Prepared = 5,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum ShopColumn {
    Stride = 6,
    Masks = 7,
    X = 8,
    Y = 9,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum BreadColumn {
    Priority = BREAD_PRIORITY_FIELD,
    PriceOrder = 11,
    Stocked = 12,
    Empty = 13,
    Counts = 14,
    Placed = 15,
    ByPriority = 16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum BreadList {
    Stocked,
    Empty,
}

impl BreadList {
    pub(super) const fn column(self) -> BreadColumn {
        match self {
            Self::Stocked => BreadColumn::Stocked,
            Self::Empty => BreadColumn::Empty,
        }
    }

    pub(super) const fn count(self) -> BreadCount {
        match self {
            Self::Stocked => BreadCount::Stocked,
            Self::Empty => BreadCount::Empty,
        }
    }
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum BreadCount {
    Stocked = 0,
    Empty = 1,
    Unindexed = 2,
}

impl BreadCount {
    pub(super) const fn row(self) -> u32 {
        self as u32
    }
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum InputColumn {
    GrainFirms = 6,
    InputBuyers = INPUT_BUYERS_FIELD,
    Unmatched = UNMATCHED_FIELD,
    LocalShops = orders::SEARCH_REQUEST_FIELDS as u32 - 4,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum ConsumerColumn {
    Cache = 6,
    CacheSummary = 14,
    CashLow = 15,
    CashHigh = 16,
    StockedMembers = 17,
    CacheOverflow = orders::SEARCH_REQUEST_FIELDS as u32,
}

impl ConsumerColumn {
    pub(super) const SAVED_DIRECTORY: Self = Self::CashHigh;
    pub(super) const ROAD_TILES: Self = Self::StockedMembers;
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::simulation) enum SupplyRegion {
    EmptyKeys = 5,
    BlockStats = 6,
    SortedMembers = 7,
    BoundsTree = 8,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum OrderRegion {
    Peers = 0,
    Buyers = 1,
    SortedSellers = 2,
    SortedBuyers = 3,
    EventStatus = 4,
    GroupStarts = 5,
    GroupLengths = 6,
    FillCursors = 7,
}

column_index!(
    SearchColumn,
    ShopColumn,
    BreadColumn,
    InputColumn,
    ConsumerColumn,
    SupplyRegion,
    OrderRegion,
);

#[cube]
pub(super) fn column_word<C: ColumnIndex>(#[comptime] column: C, stride: u32, row: u32) -> u32 {
    comptime!(column.column()) * stride + row
}

#[cube]
pub(super) fn queued_buyer(
    searches: &[u32],
    actors: u32,
    job: u32,
    #[comptime] queue: JobQueue,
) -> u32 {
    match comptime!(queue) {
        JobQueue::Searches => {
            Columns::<SearchColumn>::new(searches, actors).get(SearchColumn::Jobs, job)
        }
        JobQueue::Unmatched => {
            Columns::<InputColumn>::new(searches, actors).get(InputColumn::Unmatched, job)
        }
    }
}
