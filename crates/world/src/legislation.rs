use crate::configuration::EconomyConfig;
use crate::policy::MINIMUM_WAGE;
use bad_econ_core::model::prelude::*;
use bad_econ_domain::{Legislation, Statute};

#[value(settings)]
#[derive(Clone)]
pub struct Statutes {
    settings: FixedSequence<u32>,
}

impl Statutes {
    pub fn launch(legislation: &Legislation) -> StatutesLaunch {
        StatutesLaunch {
            settings: legislation.settings().into_iter().collect(),
        }
    }
}

#[calculation]
impl Statutes {
    pub fn setting(&self, #[fixed] statute: Statute) -> u32 {
        *self.settings.index(const { statute.index() })
    }
}

#[calculation]
pub fn wage_floor(config: &EconomyConfig) -> u32 {
    max(MINIMUM_WAGE, config.statutes.setting(Statute::MinimumWage))
}

#[calculation]
pub fn workday_limit(config: &EconomyConfig) -> u32 {
    config.statutes.setting(Statute::WorkdayLimit)
}
