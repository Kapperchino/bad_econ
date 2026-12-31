pub mod food;
pub mod heating;
pub mod home_production;

pub use bad_econ_world::fatigue::*;
pub use heating::{HeatingDemand, freezing_need};

use crate::*;
use bad_econ_core::model::prelude::*;
use bad_econ_core::storage::words::*;
use bad_econ_domain::MOVING_FARE;
use bad_econ_world::tables::ActorView;

#[calculation]
pub fn blend(previous: Ticks, observed: Ticks, weight: u32, control: &mut [u32]) -> Ticks {
    let baseline = minimum(previous, observed);
    let difference = minus(maximum(previous, observed), baseline);
    let selected_weight = select(lt(observed, previous), POLICY_SCALE - weight, weight);
    let delta = ratio(difference, selected_weight, POLICY_SCALE);
    let increased = plus(baseline, delta.value);
    delta.faults.union(increased.faults).record(control);
    increased.value
}

#[calculation]
pub fn consumers(config: &EconomyConfig, household: &ActorView) -> u32 {
    match const { config.household_members } {
        HouseholdMembers::Multiple => household.living_members.extract(LOW_WORD),
        HouseholdMembers::Single => 1u32,
    }
}

#[calculation]
pub fn moving_fare(config: &EconomyConfig, household: &ActorView) -> Ticks {
    times32(consumers(config, household), MOVING_FARE)
}

#[calculation]
pub fn daily_capacity(config: &EconomyConfig, fatigue: u32) -> u32 {
    min(
        config.work_cap * (POLICY_SCALE - fatigue) / POLICY_SCALE,
        DAY_MINUTES - config.reserved_minutes,
    )
}

#[calculation]
pub fn working_capacity(capacity: u32) -> u32 {
    min(capacity, MAXIMUM_WORKDAY)
}

#[value]
pub struct WorkerDay {
    capacity: u32,
    pub shift: u32,
    commute: u32,
    in_range: bool,
}

#[calculation]
impl WorkerDay {
    pub fn commute_minutes(config: &EconomyConfig, trip: u32) -> u32 {
        ceildiv(trip, config.commute_speed) * COMMUTE_LEGS
    }

    pub fn at(config: &EconomyConfig, capacity: u32, shift: u32, trip: u32) -> Self {
        WorkerDay {
            capacity,
            shift,
            commute: Self::commute_minutes(config, trip),
            in_range: trip <= config.search_radius,
        }
    }

    pub fn feasible(&self) -> bool {
        self.in_range && self.duration() <= self.capacity
    }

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

#[calculation]
pub fn team(config: &EconomyConfig, household: &ActorView) -> u32 {
    match const { config.household_members } {
        HouseholdMembers::Multiple => max(household.eligible_workers.extract(LOW_WORD), 1),
        HouseholdMembers::Single => 1u32,
    }
}
