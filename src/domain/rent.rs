use super::Field;
use super::codes::{StateCode, word_codes};
use super::policy::policy_document;
use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};

pub const FIRM_RENT_GRACE_DAYS: u32 = 30;

word_codes! {
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum HousingState {
    #[default]
    Housed = 0,
    Homeless = 1,
}
}

impl StateCode for HousingState {
    const FIELD: Field = Field::HousingStatus;
}

policy_document! {
    #[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
    #[serde(try_from = "RentDocument")]
    pub struct RentPolicy from #[serde(deny_unknown_fields)] RentDocument {
        pub household_daily: u32,
        pub firm_daily: u32,
    }
}

impl Default for RentPolicy {
    fn default() -> Self {
        Self {
            household_daily: 1,
            firm_daily: 10,
        }
    }
}

impl TryFrom<RentDocument> for RentPolicy {
    type Error = anyhow::Error;

    fn try_from(document: RentDocument) -> Result<Self> {
        let policy = document.policy();
        match [policy.household_daily, policy.firm_daily]
            .into_iter()
            .all(|amount| amount <= 1_000_000)
        {
            true => Ok(policy),
            false => Err(anyhow!("daily rent exceeds one million cash ticks")),
        }
    }
}
