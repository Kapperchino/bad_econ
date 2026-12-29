use super::{
    CREW_WORDS, ObservationSnapshot, PURSE_WORDS, Scenario, ScenarioConfig, State, commerce, labor,
};
use crate::arithmetic::{PROFILE, hex, table_hash};
use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{self, BufWriter, Write};

const CHECKPOINT_VERSION: u32 = 66;

const _: () = {
    use super::{BASE_FIELDS, Field, Good};

    assert!(
        CHECKPOINT_VERSION == 66,
        "review the checkpoint layout for the new version"
    );
    assert!(Good::COUNT == 23);
    assert!(Field::ALL.len() == 229);
    assert!(BASE_FIELDS == 321);
    assert!(commerce::PORTFOLIO_WORDS == 241);
    assert!(labor::CHAPTER_WORDS == 6);
    assert!(PURSE_WORDS == 221);
    assert!(CREW_WORDS == 226);
    let mut slot = 0;
    while slot < Good::COUNT {
        let good = Good::ALL[slot];
        assert!(good.index() == slot);
        assert!(Field::inventory(good) as usize == Field::Grain as usize + slot);
        slot += 1;
    }
};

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

#[derive(Debug)]
struct HashedText(Sha256);

impl Write for HashedText {
    fn write(&mut self, text: &[u8]) -> io::Result<usize> {
        self.0.update(text);
        Ok(text.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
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
        Chapters,
        Purses,
        Crews,
        Checksum,
    }
}

impl Checkpoint {
    pub fn new(scenario: &Scenario, state: &State) -> Result<Self> {
        Self::of(scenario, state.clone())
    }

    pub fn of(scenario: &Scenario, state: State) -> Result<Self> {
        ObservationSnapshot::from_state(scenario, &state)?;
        let checksum = Self::checksum(scenario.config(), &state)?;
        Ok(Self {
            version: CheckpointVersion,
            profile: PROFILE.into(),
            table_hash: table_hash(),
            scenario: scenario.config().clone(),
            state,
            checksum,
        })
    }
    fn checksum(config: &ScenarioConfig, state: &State) -> Result<String> {
        let mut text = BufWriter::new(HashedText(Sha256::new()));
        serde_json::to_writer(&mut text, &(config, state))?;
        let HashedText(hash) = text.into_inner()?;
        Ok(hex(&hash.finalize()))
    }
    pub fn restore(self) -> Result<Restored> {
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
                    state: self.state,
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
                        && self.state.commercial_history.len() == portfolios)
            }
            RestoreInvariant::Chapters => {
                let words = firms * self.scenario.chapters() as usize * labor::CHAPTER_WORDS;
                self.state.chapters.is_empty()
                    || (self.scenario.labor.is_some() && self.state.chapters.len() == words)
            }
            RestoreInvariant::Purses => {
                self.state.purses.is_empty()
                    || self.state.purses.len()
                        == scenario.purses(self.state.actors.len()) * PURSE_WORDS
            }
            RestoreInvariant::Crews => {
                self.state.crews.is_empty()
                    || self.state.crews.len()
                        == scenario.crews(self.state.actors.len()) * CREW_WORDS
            }
            RestoreInvariant::Checksum => self.checksum == checksum,
        }
    }
}
pub struct Restored {
    pub scenario: Scenario,
    pub state: State,
}
