use super::*;
use crate::simulation::storage::rows::{Columns, ColumnsMut};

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
