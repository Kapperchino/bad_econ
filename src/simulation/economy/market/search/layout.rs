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
pub(in crate::simulation) enum BreadColumn {
    Priority = 10,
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

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::simulation) enum InputColumn {
    GrainFirms = 6,
    InputBuyers = 12,
    Unmatched = 13,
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

column_index!(
    SearchColumn,
    ShopColumn,
    BreadColumn,
    InputColumn,
    ConsumerColumn,
);

#[cube]
pub(super) fn column_word<C: ColumnIndex>(#[comptime] column: C, stride: u32, row: u32) -> u32 {
    comptime!(column.column()) * stride + row
}

#[cube]
pub(super) fn queued_buyer(
    searches: &Words,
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

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub(super) struct BuyerDemand {
    pub wanted: Ticks,
    pub purchasing_power: Ticks,
}

#[cube]
impl BuyerDemand {
    pub fn new(wanted: Ticks, purchasing_power: Ticks) -> Self {
        BuyerDemand {
            wanted,
            purchasing_power,
        }
    }

    pub fn load(requests: &Words, count: u32, buyer: u32) -> Self {
        let columns = Columns::<SearchColumn>::new(requests, count);
        BuyerDemand {
            wanted: ticks(
                columns.get(SearchColumn::WantedLow, buyer),
                columns.get(SearchColumn::WantedHigh, buyer),
            ),
            purchasing_power: ticks(
                columns.get(SearchColumn::PowerLow, buyer),
                columns.get(SearchColumn::PowerHigh, buyer),
            ),
        }
    }

    pub fn store(&self, requests: &mut Words, count: u32, buyer: u32) {
        let mut columns = ColumnsMut::<SearchColumn>::new(requests, count);
        columns.set(
            SearchColumn::WantedLow,
            buyer,
            self.wanted.extract(LOW_WORD),
        );
        columns.set(
            SearchColumn::WantedHigh,
            buyer,
            self.wanted.extract(HIGH_WORD),
        );
        columns.set(
            SearchColumn::PowerLow,
            buyer,
            self.purchasing_power.extract(LOW_WORD),
        );
        columns.set(
            SearchColumn::PowerHigh,
            buyer,
            self.purchasing_power.extract(HIGH_WORD),
        );
    }
}
