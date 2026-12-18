pub mod food;
pub mod heating;
pub mod home_production;
pub mod relief;

pub use bad_econ_world::fatigue::*;
pub use heating::{HeatingDemand, freezing_need};

use crate::*;
use bad_econ_compute::storage::words::*;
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
pub fn consumers(ledger: &Ledger<'_>, actor: u32) -> u32 {
    let config = ledger.config;
    match comptime!(config.household_members) {
        HouseholdMembers::Multiple => ledger.number(Field::LivingMembers, actor),
        HouseholdMembers::Single => u32::new(1),
    }
}

#[cube]
pub fn team(ledger: &Ledger<'_>, actor: u32) -> u32 {
    let config = ledger.config;
    match comptime!(config.household_members) {
        HouseholdMembers::Multiple => max(ledger.number(Field::EligibleWorkers, actor), 1),
        HouseholdMembers::Single => u32::new(1),
    }
}
