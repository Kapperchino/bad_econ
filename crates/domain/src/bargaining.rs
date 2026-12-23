use super::PerMille;
use super::policy::policy_document;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

pub const REFUSAL_SCALE: u32 = 35_000;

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

impl BargainingPolicy {
    fn checked(self) -> Result<Self> {
        let denominator = self
            .participating_adults
            .checked_mul(self.normal_day_minutes)
            .and_then(|minutes| minutes.checked_mul(REFUSAL_SCALE));
        let admitted = (1..=10_000).contains(&self.legal_minimum)
            && (1..=10_000).contains(&self.quantum)
            && (1..=1440).contains(&self.normal_day_minutes)
            && self.participating_adults > 0
            && denominator.is_some()
            && self.work_cost_per_minute <= 10_000
            && self.desired_wage <= 10_000;
        admitted
            .then_some(self)
            .context("bargaining policy exceeds wage, fraction or household denominator bounds")
    }
}
