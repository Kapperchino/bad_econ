pub(in crate::simulation::economy) mod consumption;
pub(in crate::simulation::economy) mod employment;
pub(in crate::simulation) mod food;
pub(in crate::simulation::economy) mod home_production;
pub(in crate::simulation) mod mobility;

use crate::domain::ScenarioConfig;
use crate::simulation::economy::configuration::scalar_launch;
use crate::simulation::storage::words::*;
use cubecl::prelude::*;

pub(in crate::simulation) const HOUSEHOLD_SCALE: u32 = 1000;
pub(in crate::simulation) const DAY_MINUTES: u32 = 1440;
pub(in crate::simulation) const NORMAL_WORK_MINUTES: u32 = 480;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum FatigueRule {
    Daily,
    Exertion,
    Policy,
}

scalar_launch! {
    #[derive(CubeType, CubeLaunch, Clone, Copy)]
    pub struct FatigueConfig => FatigueConfigLaunch {
        #[cube(comptime)]
        pub rule: FatigueRule,
        pub work: u32,
        pub recovery: u32,
        pub response: u32,
        pub rest_minutes: u32,
    }
}

impl FatigueConfig {
    pub(in crate::simulation) fn new(config: &ScenarioConfig) -> Self {
        let daily = Self {
            rule: FatigueRule::Daily,
            work: config.behavior.work_fatigue.get(),
            recovery: config.behavior.rest_recovery.get(),
            response: 0,
            rest_minutes: 0,
        };
        match (&config.household_policy, &config.people) {
            (Some(policy), _) => Self {
                rule: FatigueRule::Policy,
                response: policy.fatigue_response.get(),
                rest_minutes: policy.rest_minutes,
                ..daily
            },
            (None, Some(_)) => Self {
                rule: FatigueRule::Exertion,
                ..daily
            },
            (None, None) => daily,
        }
    }
}

#[cube]
impl FatigueConfig {
    pub fn next(&self, previous: u32, work: u32, exertion: u32) -> u32 {
        match comptime!(self.rule) {
            FatigueRule::Daily => select(
                work == 0,
                max(previous, self.recovery) - self.recovery,
                min(previous + self.work, HOUSEHOLD_SCALE),
            ),
            FatigueRule::Exertion => self.exerted(previous, exertion),
            FatigueRule::Policy => {
                let tired = previous * NORMAL_WORK_MINUTES + self.response * exertion;
                let rested = self.response * self.rest_minutes;
                min(
                    (max(tired, rested) - rested) / NORMAL_WORK_MINUTES,
                    HOUSEHOLD_SCALE,
                )
            }
        }
    }

    pub fn exerted(&self, previous: u32, minutes: u32) -> u32 {
        let tired = previous + minutes * self.work / NORMAL_WORK_MINUTES;
        min(max(tired, self.recovery) - self.recovery, HOUSEHOLD_SCALE)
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
