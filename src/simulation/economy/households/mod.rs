pub(in crate::simulation::economy) mod consumption;
pub(in crate::simulation::economy) mod employment;
pub(in crate::simulation) mod food;
pub(in crate::simulation::economy) mod home_production;
pub(in crate::simulation) mod mobility;

use crate::simulation::storage::words::*;
use cubecl::prelude::*;

pub(in crate::simulation) const HOUSEHOLD_SCALE: u32 = 1000;
pub(in crate::simulation) const DAY_MINUTES: u32 = 1440;
pub(in crate::simulation) const NORMAL_WORK_MINUTES: u32 = 480;

#[derive(CubeType, Clone, Copy)]
pub(in crate::simulation) struct KernelFatigue {
    pub fatigue: u32,
    pub response: u32,
    pub exertion_minutes: u32,
    pub rest_minutes: u32,
}

#[cube]
impl KernelFatigue {
    pub fn next_fatigue(&self) -> u32 {
        let tired = self.fatigue * NORMAL_WORK_MINUTES + self.response * self.exertion_minutes;
        let rested = self.response * self.rest_minutes;
        min(
            (max(tired, rested) - rested) / NORMAL_WORK_MINUTES,
            HOUSEHOLD_SCALE,
        )
    }
}

#[cube]
pub(in crate::simulation) fn blend(
    previous: Ticks,
    observed: Ticks,
    weight: u32,
    control: &mut [u32],
) -> Ticks {
    let baseline = minimum(previous, observed);
    let difference = minus(maximum(previous, observed), baseline);
    let selected_weight = select(lt(observed, previous), HOUSEHOLD_SCALE - weight, weight);
    let delta = ratio(difference, selected_weight, HOUSEHOLD_SCALE);
    let increased = plus(baseline, delta.value);
    delta.faults.union(increased.faults).record(control);
    increased.value
}
