use super::policy::policy_document;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

policy_document! {
    #[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
    #[serde(try_from = "PoorLawDocument")]
    pub struct PoorLaw from #[serde(deny_unknown_fields)] PoorLawDocument {
        pub relief_days: u32,
    }
}

impl Default for PoorLaw {
    fn default() -> Self {
        Self { relief_days: 7 }
    }
}

impl TryFrom<PoorLawDocument> for PoorLaw {
    type Error = anyhow::Error;

    fn try_from(document: PoorLawDocument) -> Result<Self> {
        let policy = document.policy();
        (1..=28)
            .contains(&policy.relief_days)
            .then_some(policy)
            .context("poor relief must cover between one and twenty-eight days")
    }
}

#[cfg(test)]
mod tests {
    use super::PoorLaw;
    use serde_json::json;

    #[test]
    fn poor_relief_covers_between_one_and_twenty_eight_days() {
        let law = |days: u32| serde_json::from_value::<PoorLaw>(json!({ "relief_days": days }));
        assert_eq!(law(7).unwrap(), PoorLaw::default());
        assert!(law(0).is_err());
        assert!(law(29).is_err());
    }
}
