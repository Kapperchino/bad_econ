use super::*;
use bad_econ_compute::storage::rows::ColumnIndex;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SearchColumn {
    Jobs,
    WantedLow,
    WantedHigh,
    PowerLow,
    PowerHigh,
    Prepared,
    Priority,
}

impl SearchColumn {
    pub const COUNT: usize = Self::Priority as usize + 1;
}

impl ColumnIndex for SearchColumn {
    fn column(self) -> u32 {
        self as u32
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct BuyerDemand {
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
