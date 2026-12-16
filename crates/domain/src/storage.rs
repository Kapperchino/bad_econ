use crate::{Good, State, StateColumn};

pub const SPARE_PER_MILLE: u64 = 250;
pub const UPKEEP_CYCLE_DAYS: u32 = 365;
pub const REPAIRS_PER_MILLE: u32 = 15;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Warehouse {
    decilitres: u64,
}

impl Warehouse {
    pub fn holding(state: &State, firm: usize) -> Self {
        Self {
            decilitres: Good::ALL
                .into_iter()
                .map(|good| {
                    (state.get(StateColumn::Inventory(good), firm)
                        + state.get(StateColumn::Transit(good), firm))
                        * u64::from(good.storage_decilitres())
                })
                .sum(),
        }
    }

    pub fn stocking(good: Good, units: u64) -> Self {
        Self {
            decilitres: units * u64::from(good.storage_decilitres()),
        }
    }

    pub fn space_per_unit(self, units: BuildingUnits) -> u64 {
        (self.decilitres * (1000 + SPARE_PER_MILLE))
            .div_ceil(1000 * units.0)
            .max(1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuildingUnits(u64);

impl BuildingUnits {
    pub fn of(capacity: u32, crew: u64) -> Self {
        Self(u64::from(capacity).div_ceil(crew.max(1)).max(1))
    }

    pub fn rent(self, daily: u32) -> u64 {
        self.0 * u64::from(daily)
    }
}
