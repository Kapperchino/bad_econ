use crate::configuration::EconomyConfig;
use crate::policy::MINIMUM_WAGE;
use bad_econ_domain::{Legislation, Statute};
use cubecl::prelude::*;

#[derive(CubeType, CubeLaunch, Clone)]
pub struct Statutes {
    settings: Sequence<u32>,
}

impl Statutes {
    pub fn launch(legislation: &Legislation) -> StatutesLaunch {
        StatutesLaunch {
            settings: legislation.settings().into_iter().collect(),
        }
    }
}

#[cube]
impl Statutes {
    pub fn setting(&self, #[comptime] statute: Statute) -> u32 {
        *self.settings.index(comptime!(statute.index()))
    }
}

#[cube]
pub fn wage_floor(config: &EconomyConfig) -> u32 {
    max(MINIMUM_WAGE, config.statutes.setting(Statute::MinimumWage))
}

#[cube]
pub fn workday_limit(config: &EconomyConfig) -> u32 {
    config.statutes.setting(Statute::WorkdayLimit)
}
