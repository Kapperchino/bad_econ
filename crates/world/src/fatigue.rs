use crate::configuration::scalar_launch;
use crate::policy::POLICY_SCALE;
use bad_econ_domain::ScenarioConfig;
use cubecl::prelude::*;

pub use bad_econ_domain::shifts::{DAY_MINUTES, MAXIMUM_WORKDAY};

pub const NORMAL_WORK_MINUTES: u32 = 480;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum FatigueRule {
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
    pub(crate) fn new(config: &ScenarioConfig) -> Self {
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
                min(previous + self.work, POLICY_SCALE),
            ),
            FatigueRule::Exertion => self.exerted(previous, exertion),
            FatigueRule::Policy => {
                let tired = previous * NORMAL_WORK_MINUTES + self.response * exertion;
                let rested = self.response * self.rest_minutes;
                min(
                    (max(tired, rested) - rested) / NORMAL_WORK_MINUTES,
                    POLICY_SCALE,
                )
            }
        }
    }

    pub fn exerted(&self, previous: u32, minutes: u32) -> u32 {
        let tired = previous + minutes * self.work / NORMAL_WORK_MINUTES;
        min(max(tired, self.recovery) - self.recovery, POLICY_SCALE)
    }
}
