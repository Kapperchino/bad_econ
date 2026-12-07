use super::{ObservationSnapshot, Scenario, ScenarioConfig, State, commerce};
use crate::arithmetic::{PROFILE, hex, table_hash};
use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const CHECKPOINT_VERSION: u32 = 41;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "u32", into = "u32")]
struct CheckpointVersion;

impl TryFrom<u32> for CheckpointVersion {
    type Error = anyhow::Error;
    fn try_from(version: u32) -> Result<Self> {
        (version == CHECKPOINT_VERSION)
            .then_some(Self)
            .ok_or_else(|| {
                anyhow!("unsupported checkpoint format {version}: expected {CHECKPOINT_VERSION}")
            })
    }
}

impl From<CheckpointVersion> for u32 {
    fn from(_: CheckpointVersion) -> Self {
        CHECKPOINT_VERSION
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Checkpoint {
    version: CheckpointVersion,
    profile: String,
    table_hash: String,
    scenario: ScenarioConfig,
    state: State,
    checksum: String,
}

enumerated! {
    #[derive(Clone, Copy, Debug)]
    enum RestoreInvariant {
        Profile,
        TableHash,
        StateLength,
        ActorCount,
        CommercialHistory,
        Checksum,
    }
}

impl Checkpoint {
    pub fn new(scenario: &Scenario, state: &State) -> Result<Self> {
        ObservationSnapshot::from_state(scenario, state)?;
        let checksum = Self::checksum(scenario.config(), state)?;
        Ok(Self {
            version: CheckpointVersion,
            profile: PROFILE.into(),
            table_hash: table_hash(),
            scenario: scenario.config().clone(),
            state: state.clone(),
            checksum,
        })
    }
    fn checksum(config: &ScenarioConfig, state: &State) -> Result<String> {
        Ok(hex(&Sha256::digest(serde_json::to_vec(&(config, state))?)))
    }
    pub fn restore(&self) -> Result<Restored> {
        let scenario = Scenario::new(self.scenario.clone())?;
        let checksum = Self::checksum(&self.scenario, &self.state)?;
        match RestoreInvariant::ALL
            .into_iter()
            .find(|invariant| !self.holds(*invariant, &scenario, &checksum))
        {
            None => {
                ObservationSnapshot::from_state(&scenario, &self.state)?;
                Ok(Restored {
                    scenario,
                    state: self.state.clone(),
                })
            }
            Some(invariant) => Err(anyhow!("checkpoint fails its {invariant:?} check")),
        }
    }
    fn holds(&self, invariant: RestoreInvariant, scenario: &Scenario, checksum: &str) -> bool {
        let firms = self
            .state
            .actors
            .len()
            .saturating_sub(scenario.population_rows());
        let portfolios = firms * commerce::PORTFOLIO_WORDS;
        let with_households =
            portfolios + scenario.population_rows() * commerce::HOUSEHOLD_FLOW_WORDS;
        match invariant {
            RestoreInvariant::Profile => self.profile == PROFILE,
            RestoreInvariant::TableHash => self.table_hash == table_hash(),
            RestoreInvariant::StateLength => {
                self.state.values.len() == scenario.state_len_for(self.state.actors.len())
            }
            RestoreInvariant::ActorCount => self.state.actors.len() >= scenario.actors(),
            RestoreInvariant::CommercialHistory => {
                self.state.commercial_history.is_empty()
                    || (!self.scenario.commercial_networks.is_disabled()
                        && [portfolios, with_households]
                            .contains(&self.state.commercial_history.len()))
            }
            RestoreInvariant::Checksum => self.checksum == checksum,
        }
    }
}
pub struct Restored {
    pub scenario: Scenario,
    pub state: State,
}
