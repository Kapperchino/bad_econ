use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

pub const SCENARIO_VERSION: u32 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScenarioFeature {
    HouseholdMilling,
    GrainDealers,
    ConstructionSupply,
    DistributorDemand,
    SeparateStores,
    Legislation,
    AttributeGroups,
    FirmAttributes,
    LightTrack,
    FirmsByDistance,
    FirmsByInfluence,
    FirmsByAmbition,
    OwnersByTrade,
    SeasonalProducers,
}

impl ScenarioFeature {
    pub(super) const fn introduced(self) -> u32 {
        match self {
            Self::HouseholdMilling => 3,
            Self::GrainDealers => 5,
            Self::ConstructionSupply => 6,
            Self::DistributorDemand => 7,
            Self::SeparateStores => 8,
            Self::Legislation => 9,
            Self::AttributeGroups => 10,
            Self::FirmAttributes | Self::LightTrack => 11,
            Self::FirmsByDistance => 12,
            Self::FirmsByInfluence => 13,
            Self::FirmsByAmbition => 14,
            Self::OwnersByTrade => 15,
            Self::SeasonalProducers => 16,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "u32", into = "u32")]
pub struct ScenarioVersion(u32);

impl ScenarioVersion {
    pub const OLDEST: u32 = 2;
    pub const CURRENT: Self = Self(SCENARIO_VERSION);

    pub const fn supports(self, feature: ScenarioFeature) -> bool {
        self.0 >= feature.introduced()
    }
}

impl TryFrom<u32> for ScenarioVersion {
    type Error = anyhow::Error;

    fn try_from(version: u32) -> Result<Self> {
        (Self::OLDEST..=SCENARIO_VERSION)
            .contains(&version)
            .then_some(Self(version))
            .with_context(|| {
                format!(
                    "scenario version {version} outside {}..={SCENARIO_VERSION}",
                    Self::OLDEST
                )
            })
    }
}

impl From<ScenarioVersion> for u32 {
    fn from(version: ScenarioVersion) -> Self {
        version.0
    }
}
