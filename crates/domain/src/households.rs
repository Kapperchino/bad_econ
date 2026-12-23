use super::{Identity, PerMille};
use crate::arithmetic::{DrawKey, DrawPurpose};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

pub const MOVING_FARE: u32 = 100;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum HouseholdLiquidity {
    #[default]
    Uniform,
    PaycheckToPaycheck,
}

impl HouseholdLiquidity {
    pub(super) fn is_uniform(&self) -> bool {
        *self == Self::Uniform
    }

    pub(super) fn cash(self, reference: u64, seed: u64, household: Identity) -> Result<u64> {
        let weight = match self {
            Self::Uniform => 1000,
            Self::PaycheckToPaycheck => {
                let draw =
                    DrawKey::opening(seed, household, DrawPurpose::HouseholdLiquidity).draw();
                let variation = draw >> 32;
                match draw % 100 {
                    0..=59 => 250 + variation % 751,
                    60..=89 => 1001 + variation % 3000,
                    _ => 4001 + variation % 12_000,
                }
            }
        };
        u64::try_from(u128::from(reference) * u128::from(weight) / 1000).context("ratio overflow")
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct HouseholdPolicy {
    pub fatigue_response: PerMille,
    pub rest_minutes: u32,
}

impl HouseholdPolicy {
    pub fn new(policy: Self, reserved_minutes: u32) -> Result<Self> {
        (policy.rest_minutes <= reserved_minutes)
            .then_some(policy)
            .context("household coefficients must lie in 0..=1000 and rest must fit reserved time")
    }
}
