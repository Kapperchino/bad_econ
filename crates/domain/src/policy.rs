use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(try_from = "u32", into = "u32")]
pub struct PerMille(u32);

impl PerMille {
    pub const SCALE: u32 = 1000;
    pub const ZERO: Self = Self(0);
    pub const WHOLE: Self = Self(Self::SCALE);

    pub const fn literal(value: u32) -> Self {
        assert!(value <= Self::SCALE, "per-mille literal exceeds 1000");
        Self(value)
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

impl TryFrom<u32> for PerMille {
    type Error = anyhow::Error;

    fn try_from(value: u32) -> Result<Self> {
        (value <= Self::SCALE)
            .then_some(Self(value))
            .with_context(|| format!("per-mille value {value} exceeds {}", Self::SCALE))
    }
}

impl From<PerMille> for u32 {
    fn from(value: PerMille) -> Self {
        value.0
    }
}

impl From<PerMille> for u64 {
    fn from(value: PerMille) -> Self {
        u64::from(value.0)
    }
}

macro_rules! policy_document {
    (
        $(#[$meta:meta])*
        pub struct $policy:ident from $(#[$document_meta:meta])* $document:ident {
            $($(#[$field_meta:meta])* pub $field:ident: $ty:ty),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        pub struct $policy {
            $($(#[$field_meta])* pub $field: $ty),+
        }

        #[derive(serde::Deserialize)]
        $(#[$document_meta])*
        struct $document {
            $($(#[$field_meta])* $field: $ty),+
        }

        impl TryFrom<$document> for $policy {
            type Error = anyhow::Error;

            fn try_from(document: $document) -> anyhow::Result<Self> {
                Self {
                    $($field: document.$field),+
                }
                .checked()
            }
        }
    };
}
pub(crate) use policy_document;

#[cfg(test)]
mod tests {
    use crate::{Experiment, SCENARIO_VERSION, Scenario, ScenarioConfig};
    use serde_json::json;

    #[test]
    fn scenario_documents_validate_policies_while_deserializing() {
        let config = Scenario::baseline(3, 42, Experiment::Baseline)
            .unwrap()
            .config()
            .clone();
        let document = serde_json::to_value(&config).unwrap();
        assert_eq!(
            serde_json::from_value::<ScenarioConfig>(document.clone()).unwrap(),
            config
        );
        for (field, value) in [
            (
                "expansion",
                json!({"small_business_per_mille": 900, "industrial_per_mille": 800}),
            ),
            ("entrepreneurship", json!({"interested_per_mille": 1001})),
            (
                "behavior",
                json!({"work_fatigue": 10, "rest_recovery": 20, "wage_increment": 10_001, "price_response": 1000}),
            ),
            (
                "rent",
                json!({"household_daily": 1_000_001, "firm_daily": 1}),
            ),
            ("version", json!(SCENARIO_VERSION + 1)),
            ("distribution_rate", json!(1001)),
            ("forecast_weight", json!(1001)),
            ("minimum_price", json!(0)),
        ] {
            let mut invalid = document.clone();
            invalid[field] = value;
            assert!(serde_json::from_value::<ScenarioConfig>(invalid).is_err());
        }
    }

    #[test]
    fn scenarios_keep_the_configured_minimum_price() {
        let config = Scenario::baseline(3, 42, Experiment::Baseline)
            .unwrap()
            .config()
            .clone();
        let mut document = serde_json::to_value(&config).unwrap();
        document["minimum_price"] = json!(100);
        let scenario = Scenario::new(serde_json::from_value(document).unwrap()).unwrap();
        assert_eq!(
            serde_json::to_value(scenario.config()).unwrap()["minimum_price"],
            json!(100)
        );
    }
}
