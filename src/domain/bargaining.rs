use super::PerMille;
use super::policy::policy_document;
use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};

policy_document! {
    #[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
    #[serde(try_from = "BargainingDocument")]
    pub struct BargainingPolicy from #[serde(deny_unknown_fields)] BargainingDocument {
        pub legal_minimum: u32,
        pub quantum: u32,
        pub daily_cash_cost: u32,
        pub funded_other: u32,
        pub participating_adults: u32,
        pub normal_day_minutes: u32,
        pub work_cost_per_minute: u32,
        pub desired_wage: u32,
        pub mandate: PerMille,
        pub withdrawal: PerMille,
        pub alternatives: PerMille,
        pub concentration: PerMille,
        pub replacements: PerMille,
    }
}

impl TryFrom<BargainingDocument> for BargainingPolicy {
    type Error = anyhow::Error;

    fn try_from(document: BargainingDocument) -> Result<Self> {
        let policy = document.policy();
        let denominator = policy
            .participating_adults
            .checked_mul(policy.normal_day_minutes)
            .and_then(|minutes| minutes.checked_mul(35_000));
        let admitted = (1..=10_000).contains(&policy.legal_minimum)
            && (1..=10_000).contains(&policy.quantum)
            && (1..=1440).contains(&policy.normal_day_minutes)
            && policy.participating_adults > 0
            && denominator.is_some()
            && policy.work_cost_per_minute <= 10_000
            && policy.desired_wage <= 10_000;
        match admitted {
            true => Ok(policy),
            false => Err(anyhow!(
                "bargaining policy exceeds wage, fraction or household denominator bounds"
            )),
        }
    }
}
