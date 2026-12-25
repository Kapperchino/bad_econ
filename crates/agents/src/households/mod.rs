pub mod food;
pub mod heating;
pub mod home_production;

pub use bad_econ_world::fatigue::*;
pub use heating::{HeatingDemand, freezing_need};

use crate::*;
use bad_econ_compute::storage::words::*;
use bad_econ_domain::MOVING_FARE;
use bad_econ_world::tables::ActorView;
use cubecl::prelude::*;

#[cube]
pub fn blend(previous: Ticks, observed: Ticks, weight: u32, control: &mut [u32]) -> Ticks {
    let baseline = minimum(previous, observed);
    let difference = minus(maximum(previous, observed), baseline);
    let selected_weight = select(lt(observed, previous), POLICY_SCALE - weight, weight);
    let delta = ratio(difference, selected_weight, POLICY_SCALE);
    let increased = plus(baseline, delta.value);
    delta.faults.union(increased.faults).record(control);
    increased.value
}

#[cube]
pub fn consumers(config: &EconomyConfig, household: &ActorView) -> u32 {
    match comptime!(config.household_members) {
        HouseholdMembers::Multiple => household.living_members().extract(LOW_WORD),
        HouseholdMembers::Single => u32::new(1),
    }
}

#[cube]
pub fn moving_fare(config: &EconomyConfig, household: &ActorView) -> Ticks {
    times32(consumers(config, household), MOVING_FARE)
}

#[cube]
pub fn daily_capacity(config: &EconomyConfig, fatigue: u32) -> u32 {
    min(
        config.work_cap * (POLICY_SCALE - fatigue) / POLICY_SCALE,
        DAY_MINUTES - config.reserved_minutes,
    )
}

#[cube]
pub fn working_capacity(capacity: u32) -> u32 {
    min(capacity, MAXIMUM_WORKDAY)
}

#[derive(CubeType)]
pub struct WorkerDay {
    pub capacity: u32,
    pub shift: u32,
    pub commute: u32,
}

#[cube]
impl WorkerDay {
    pub fn duration(&self) -> u32 {
        self.shift + self.commute
    }

    fn spare(&self) -> u32 {
        min(
            self.capacity - min(self.capacity, self.duration()),
            MAXIMUM_WORKDAY - min(MAXIMUM_WORKDAY, self.shift),
        )
    }

    pub fn left_for(&self, hired: u32, idle: u32) -> u32 {
        hired * self.spare() + idle * working_capacity(self.capacity)
    }
}

#[cube]
pub fn team(config: &EconomyConfig, household: &ActorView) -> u32 {
    match comptime!(config.household_members) {
        HouseholdMembers::Multiple => max(household.eligible_workers().extract(LOW_WORD), 1),
        HouseholdMembers::Single => u32::new(1),
    }
}
