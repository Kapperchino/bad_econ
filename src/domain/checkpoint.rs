use super::codes::WordCode;
use super::{
    ActorKind, BASE_FIELDS, Field, Good, ObservationSnapshot, Scenario, ScenarioConfig, State,
    Technique, USED_FIELDS, commerce, demography,
    property::{ProjectStatus, PropertyUse},
    railway,
};
use crate::arithmetic::{PROFILE, hex, table_hash};
use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const CHECKPOINT_VERSION: u32 = 41;
const LEGACY_USED_FIELDS: usize = Field::MaintenanceWork as usize;
const LEGACY_FIELD_GAP: usize = USED_FIELDS - LEGACY_USED_FIELDS;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(try_from = "CheckpointDocument", deny_unknown_fields)]
pub struct Checkpoint {
    version: u32,
    profile: String,
    table_hash: String,
    scenario: ScenarioConfig,
    state: State,
    checksum: String,
}

#[derive(Clone, Copy, Debug)]
enum RestoreInvariant {
    Version,
    Profile,
    TableHash,
    StateLength,
    ActorCount,
    CommercialHistory,
    Checksum,
}

impl RestoreInvariant {
    const ALL: [Self; 7] = [
        Self::Version,
        Self::Profile,
        Self::TableHash,
        Self::StateLength,
        Self::ActorCount,
        Self::CommercialHistory,
        Self::Checksum,
    ];
}

impl Checkpoint {
    pub fn new(scenario: &Scenario, state: &State) -> Result<Self> {
        ObservationSnapshot::from_state(scenario, state)?;
        let checksum = Self::checksum(scenario.config(), state)?;
        Ok(Self {
            version: CHECKPOINT_VERSION,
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
            RestoreInvariant::Version => self.version == CHECKPOINT_VERSION,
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

#[derive(Deserialize)]
#[serde(transparent)]
struct CheckpointDocument(serde_json::Value);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckpointFields {
    version: u32,
    profile: String,
    table_hash: String,
    scenario: ScenarioConfig,
    state: State,
    checksum: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LegacyVersion {
    MissingRetail,
    MissingUsedFields,
    MissingBreadShops,
    CommercialColumns,
    NarrowPortfolios { stride: usize },
    Current,
}

impl LegacyVersion {
    fn of(version: u32) -> Self {
        match version {
            23..=28 => Self::MissingRetail,
            29..=34 => Self::MissingUsedFields,
            35..=40 => Self::MissingBreadShops,
            _ => Self::Current,
        }
    }

    fn commercial(version: u32) -> Self {
        match version {
            35 => Self::CommercialColumns,
            36 => Self::NarrowPortfolios {
                stride: commerce::LEGACY_PORTFOLIO_WORDS,
            },
            37 => Self::NarrowPortfolios {
                stride: commerce::V37_PORTFOLIO_WORDS,
            },
            38 => Self::NarrowPortfolios {
                stride: commerce::V38_PORTFOLIO_WORDS,
            },
            39 => Self::NarrowPortfolios {
                stride: commerce::V39_PORTFOLIO_WORDS,
            },
            _ => Self::Current,
        }
    }

    fn next(self, version: u32) -> Self {
        match self {
            Self::MissingRetail => Self::MissingUsedFields,
            Self::MissingBreadShops => Self::commercial(version),
            Self::MissingUsedFields
            | Self::CommercialColumns
            | Self::NarrowPortfolios { .. }
            | Self::Current => Self::Current,
        }
    }

    fn migrate(self, fields: CheckpointFields) -> Result<CheckpointFields> {
        match self {
            Self::Current => Ok(fields),
            Self::MissingBreadShops => fields
                .restore_bread_shops()
                .and_then(|fields| self.next(fields.version).migrate(fields)),
            legacy => Scenario::new(fields.scenario.clone())
                .and_then(|scenario| legacy.migrate_with(fields, &scenario)),
        }
    }

    fn migrate_with(
        self,
        fields: CheckpointFields,
        scenario: &Scenario,
    ) -> Result<CheckpointFields> {
        match self {
            Self::Current => Ok(fields),
            legacy => {
                let fields = legacy.step(fields, scenario)?;
                legacy.next(fields.version).migrate_with(fields, scenario)
            }
        }
    }

    fn step(self, fields: CheckpointFields, scenario: &Scenario) -> Result<CheckpointFields> {
        match self {
            Self::MissingRetail => fields.restore_retail(scenario),
            Self::MissingUsedFields => fields.restore_used_fields(scenario),
            Self::MissingBreadShops => fields.restore_bread_shops(),
            Self::CommercialColumns => fields.move_commercial_columns(scenario),
            Self::NarrowPortfolios { stride } => fields.widen_portfolios(scenario, stride),
            Self::Current => Ok(fields),
        }
    }
}

impl CheckpointFields {
    fn restore_retail(mut self, scenario: &Scenario) -> Result<Self> {
        let count = self.state.actors.len();
        let retail = super::RetailAccount::FIELDS * count;
        let expected = scenario.state_len_for(count) - retail - LEGACY_FIELD_GAP * count;
        let grain = Field::GrainReserve as usize;
        let freight = Field::RoadFreight as usize;
        let missing = match self.version {
            23 => Field::JobDaysRemaining as usize..LEGACY_USED_FIELDS,
            24 => Field::EligibleWorkers as usize..LEGACY_USED_FIELDS,
            25 => Field::Infants as usize..LEGACY_USED_FIELDS,
            26 => grain..LEGACY_USED_FIELDS,
            27 if self.state.values.len() == expected - (freight - grain) * count => grain..freight,
            27 => freight..LEGACY_USED_FIELDS,
            28 => 0..0,
            _ => unreachable!(),
        };
        let add_freight = missing.end == LEGACY_USED_FIELDS;
        let shipping = Good::COUNT * scenario.ring() * count;
        let added = missing.len() * count + usize::from(add_freight) * shipping;
        match (self.version >= 25 || self.scenario.people.is_none())
            && count >= scenario.actors()
            && self.state.values.len() == expected - added
            && self.checksum == Checkpoint::checksum(&self.scenario, &self.state)?
        {
            true => (),
            false => Err(anyhow!("invalid legacy checkpoint shape or checksum"))?,
        }
        let offset = missing.start * count;
        self.state.values.splice(
            offset..offset,
            std::iter::repeat_n(0, missing.len() * count),
        );
        if add_freight {
            let offset = (BASE_FIELDS - LEGACY_FIELD_GAP) * count + shipping;
            self.state
                .values
                .splice(offset..offset, std::iter::repeat_n(0, shipping));
            for row in 0..count {
                if self.state.actors.kind(row) == ActorKind::Firm(Good::Railway) {
                    let mut actor = self.state.actors.at(row);
                    actor.capacity = railway::DEFAULT_CREW_CAPACITY;
                    self.state.actors.set(row, actor);
                    let minutes = Technique::railway()
                        .labor_minutes
                        .min(self.scenario.work_cap);
                    self.state.set(Field::LaborMinutes, row, minutes.into());
                    self.state
                        .set(Field::BasicLaborMinutes, row, minutes.into());
                }
            }
        }
        let offset = (scenario.fields() - LEGACY_FIELD_GAP) * count - retail;
        self.state
            .values
            .splice(offset..offset, std::iter::repeat_n(0, retail));
        self.checksum = Checkpoint::checksum(&self.scenario, &self.state)?;
        Ok(self)
    }

    fn restore_used_fields(mut self, scenario: &Scenario) -> Result<Self> {
        let state = &mut self.state;
        let count = state.actors.len();
        let first_missing = match self.version {
            34 => Field::MillSteamAccess as usize,
            33 => Field::OutboundFreight as usize,
            32 => Field::DeliveryEscrow as usize,
            31 => Field::GrainReviewEarnings as usize,
            30 => Field::ConstructionDaysRemaining as usize,
            _ => LEGACY_USED_FIELDS,
        };
        let missing = (USED_FIELDS - first_missing) * count;
        match count >= scenario.actors()
            && state.values.len() == scenario.state_len_for(count) - missing
            && self.checksum == Checkpoint::checksum(&self.scenario, state)?
        {
            true => (),
            false => Err(anyhow!("invalid legacy checkpoint shape or checksum"))?,
        }
        let offset = first_missing * count;
        state
            .values
            .splice(offset..offset, std::iter::repeat_n(0, missing));
        if self.version == 25 && self.scenario.people.is_some() {
            demography::CohortPopulation::from_individuals(&self.scenario, state)?;
        }
        if self.version < 30 {
            state.retire_construction_stock(scenario.ring(), self.scenario.wage)?;
        }
        if self.version < 30 && self.scenario.property.is_none() {
            for row in 0..count {
                let work = state.get(Field::ConstructionRemaining, row);
                if work > 0 && state.get(Field::ProjectStatus, row) == 0 {
                    state.set(Field::ProjectStatus, row, ProjectStatus::Building as u64);
                    let minutes_per_unit =
                        720 / u64::from(super::property::CONSTRUCTION_WORK_PER_PLOT);
                    state.set(
                        Field::ConstructionRemaining,
                        row,
                        work.div_ceil(minutes_per_unit),
                    );
                }
            }
        }
        if self.version < 31 {
            for row in 0..count {
                if state.get(Field::ProjectStatus, row) == ProjectStatus::Requested as u64 {
                    let days = PropertyUse::for_site(state, row).construction_days();
                    state.set(Field::ConstructionDaysRemaining, row, days.into());
                }
            }
        }
        if self.scenario.historical_mills() {
            use super::{ProductionMethod, food::FlourMill};
            for row in 0..count {
                let actor = state.actors.at(row);
                if actor.kind == ActorKind::Firm(Good::Flour)
                    && state.get(Field::EnterpriseModel, row) == 0
                {
                    let method = ProductionMethod::optional(state.get(Field::ActiveMethod, row))?;
                    let mill = FlourMill::installed(actor.capacity, method);
                    let paid_minutes = state.get(Field::LaborMinutes, row);
                    state.set_recipe(row, FlourMill::TraditionalWindmill.recipe(&self.scenario));
                    state.retain_basic_recipe(row);
                    state.set(
                        Field::MillSteamAccess,
                        row,
                        u64::from(method == Some(ProductionMethod::SteamMilling)),
                    );
                    state.set(
                        Field::ActiveMethod,
                        row,
                        match mill {
                            FlourMill::SteamMill => ProductionMethod::SteamMilling as u64,
                            _ => 0,
                        },
                    );
                    state.set_recipe(row, mill.recipe(&self.scenario));
                    state.set(Field::LaborMinutes, row, paid_minutes);
                }
            }
        }
        self.version = CHECKPOINT_VERSION;
        self.checksum = Checkpoint::checksum(&self.scenario, state)?;
        Ok(self)
    }

    fn restore_bread_shops(mut self) -> Result<Self> {
        match self.checksum == Checkpoint::checksum(&self.scenario, &self.state)? {
            true => (),
            false => Err(anyhow!(
                "invalid checkpoint checksum before adding bread shops"
            ))?,
        }
        let count = self.state.actors.len();
        let offset = Field::BreadShop as usize * count;
        self.state
            .values
            .splice(offset..offset, std::iter::repeat_n(0, count));
        self.checksum = Checkpoint::checksum(&self.scenario, &self.state)?;
        self.version = match self.version {
            40 => CHECKPOINT_VERSION,
            version => version,
        };
        Ok(self)
    }

    fn move_commercial_columns(mut self, scenario: &Scenario) -> Result<Self> {
        let state = &mut self.state;
        let count = state.actors.len();
        let enabled =
            self.scenario.commercial_networks == super::enterprise::CommercialNetworks::Enabled;
        let extra = if enabled { 2 * Good::COUNT * count } else { 0 };
        match count >= scenario.actors()
            && state.values.len() == scenario.state_len_for(count) + extra
            && self.checksum == Checkpoint::checksum(&self.scenario, state)?
        {
            true => (),
            false => Err(anyhow!("invalid commercial checkpoint shape or checksum"))?,
        }
        if enabled {
            let base =
                scenario.fields() - super::RetailAccount::FIELDS - super::CommercialAccount::FIELDS;
            state.commercial_history =
                commerce::migrate(&state.values, count, scenario.population_rows(), base);
            state.values.drain(base * count..base * count + extra);
        }
        self.version = CHECKPOINT_VERSION;
        self.checksum = Checkpoint::checksum(&self.scenario, state)?;
        Ok(self)
    }

    fn widen_portfolios(mut self, scenario: &Scenario, stride: usize) -> Result<Self> {
        let state = &mut self.state;
        let actors = state.actors.len();
        let firms = actors.saturating_sub(scenario.population_rows());
        let shape = state.commercial_history.is_empty()
            || (!scenario.config().commercial_networks.is_disabled()
                && state.commercial_history.len() == firms * stride);
        match shape
            && actors >= scenario.actors()
            && state.values.len() == scenario.state_len_for(actors)
            && self.checksum == Checkpoint::checksum(&self.scenario, state)?
        {
            true => (),
            false => Err(anyhow!("invalid commercial portfolio shape or checksum"))?,
        }
        state.commercial_history = commerce::migrate_portfolio(&state.commercial_history, stride);
        self.version = CHECKPOINT_VERSION;
        self.checksum = Checkpoint::checksum(&self.scenario, state)?;
        Ok(self)
    }
}

impl TryFrom<CheckpointDocument> for Checkpoint {
    type Error = anyhow::Error;
    fn try_from(document: CheckpointDocument) -> Result<Self> {
        match document
            .0
            .get("version")
            .and_then(serde_json::Value::as_u64)
        {
            Some(23..=40) => (),
            Some(version) if version == u64::from(CHECKPOINT_VERSION) => (),
            _ => Err(anyhow!(
                "unsupported checkpoint format: expected 23 through {CHECKPOINT_VERSION}"
            ))?,
        }
        let fields: CheckpointFields = serde_json::from_value(document.0)?;
        let migrated = LegacyVersion::of(fields.version).migrate(fields)?;
        Ok(Self {
            version: migrated.version,
            profile: migrated.profile,
            table_hash: migrated.table_hash,
            scenario: migrated.scenario,
            state: migrated.state,
            checksum: migrated.checksum,
        })
    }
}
