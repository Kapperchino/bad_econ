use super::*;
use crate::simulation::storage::rows::{ColumnIndex, Columns, ColumnsMut};

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum DemandColumn {
    WantedLow = 1,
    WantedHigh = 2,
    PowerLow = 3,
    PowerHigh = 4,
}

impl ColumnIndex for DemandColumn {
    fn column(self) -> u32 {
        self as u32
    }
}

#[derive(CubeType)]
pub(super) struct BuyerDemand {
    pub wanted: Ticks,
    pub purchasing_power: Ticks,
}

#[cube]
impl BuyerDemand {
    pub fn load(requests: &[u32], count: u32, buyer: u32) -> Self {
        let columns = Columns::<DemandColumn>::new(requests, count);
        BuyerDemand {
            wanted: ticks(
                columns.get(DemandColumn::WantedLow, buyer),
                columns.get(DemandColumn::WantedHigh, buyer),
            ),
            purchasing_power: ticks(
                columns.get(DemandColumn::PowerLow, buyer),
                columns.get(DemandColumn::PowerHigh, buyer),
            ),
        }
    }

    pub fn store(&self, requests: &mut [u32], count: u32, buyer: u32) {
        let mut columns = ColumnsMut::<DemandColumn>::new(requests, count);
        columns.set(
            DemandColumn::WantedLow,
            buyer,
            self.wanted.extract(LOW_WORD),
        );
        columns.set(
            DemandColumn::WantedHigh,
            buyer,
            self.wanted.extract(HIGH_WORD),
        );
        columns.set(
            DemandColumn::PowerLow,
            buyer,
            self.purchasing_power.extract(LOW_WORD),
        );
        columns.set(
            DemandColumn::PowerHigh,
            buyer,
            self.purchasing_power.extract(HIGH_WORD),
        );
    }
}
