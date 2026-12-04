use super::Good;
use super::codes::{OrderedCode, StateCode, word_codes};
use super::policy::policy_document;
use super::{Field, PerMille, State};
use crate::arithmetic::{DrawKey, DrawPurpose};
use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};

word_codes! {
#[derive(Clone, Copy)]
pub(crate) enum EstateStatus {
    Open = 0,
    Transferred = 1,
    Unclaimed = 2,
    AwaitingSettlement = 3,
}
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntrepreneurialInterest {
    Uninterested = 0,
    Interested = 1,
}
}

word_codes! {
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum ExpansionDisposition {
    Maintain = 0,
    Expand = 1,
}
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum BusinessScale {
    SmallBusiness,
    Industrial,
}

impl BusinessScale {
    pub(crate) const INDUSTRIAL_CAPACITY: u32 = 20;

    pub(crate) fn industrial_producer(good: Good) -> bool {
        !matches!(
            good,
            Good::Bread
                | Good::Clothes
                | Good::LuxuryClothes
                | Good::Furniture
                | Good::LuxuryFurniture
                | Good::Housing
        )
    }

    pub fn for_model(actor: &super::Actor, model: EnterpriseModel, homes: u64) -> Self {
        match actor.kind {
            super::ActorKind::Firm(Good::Housing) => Self::from_capacity(homes),
            super::ActorKind::Firm(good)
                if model == EnterpriseModel::Producer && Self::industrial_producer(good) =>
            {
                Self::Industrial
            }
            _ => Self::from_workers(actor.capacity),
        }
    }

    pub fn from_workers(workers: u32) -> Self {
        Self::from_capacity(u64::from(workers))
    }

    fn from_capacity(capacity: u64) -> Self {
        match capacity < u64::from(Self::INDUSTRIAL_CAPACITY) {
            true => Self::SmallBusiness,
            false => Self::Industrial,
        }
    }
}

policy_document! {
    #[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
    #[serde(try_from = "ExpansionDocument")]
    pub struct ExpansionPolicy from #[serde(deny_unknown_fields)] ExpansionDocument {
        pub small_business_per_mille: PerMille,
        pub industrial_per_mille: PerMille,
    }
}

impl Default for ExpansionPolicy {
    fn default() -> Self {
        Self {
            small_business_per_mille: PerMille::literal(400),
            industrial_per_mille: PerMille::literal(800),
        }
    }
}

impl TryFrom<ExpansionDocument> for ExpansionPolicy {
    type Error = anyhow::Error;

    fn try_from(document: ExpansionDocument) -> Result<Self> {
        let policy = document.policy();
        match policy.small_business_per_mille <= policy.industrial_per_mille {
            true => Ok(policy),
            false => Err(anyhow!(
                "expansion probabilities require 0 <= small business <= industrial <= 1000"
            )),
        }
    }
}

impl ExpansionPolicy {
    pub fn disposition(self, seed: u64, owner: u64, scale: BusinessScale) -> ExpansionDisposition {
        let threshold = match scale {
            BusinessScale::SmallBusiness => self.small_business_per_mille,
            BusinessScale::Industrial => self.industrial_per_mille,
        };
        match Self::draw(seed, owner) < threshold.get() {
            true => ExpansionDisposition::Expand,
            false => ExpansionDisposition::Maintain,
        }
    }

    pub fn draw(seed: u64, owner: u64) -> u32 {
        (DrawKey::opening(seed, owner, DrawPurpose::ExpansionDisposition).draw() % 1000) as u32
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EntrepreneurshipPolicy {
    pub interested_per_mille: PerMille,
}

impl Default for EntrepreneurshipPolicy {
    fn default() -> Self {
        Self {
            interested_per_mille: PerMille::literal(80),
        }
    }
}

impl EntrepreneurshipPolicy {
    pub(super) fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn interest(self, seed: u64, household: u64) -> EntrepreneurialInterest {
        let draw = DrawKey::opening(seed, household, DrawPurpose::EntrepreneurialInterest).draw();
        match draw % 1000 < u64::from(self.interested_per_mille) {
            true => EntrepreneurialInterest::Interested,
            false => EntrepreneurialInterest::Uninterested,
        }
    }
}

word_codes! {
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum EnterpriseState {
    Forming = 0,
    Operating = 1,
    Dormant = 2,
    Liquidating = 3,
    Closed = 4,
}
}

impl OrderedCode for EnterpriseState {}

impl StateCode for EnterpriseState {
    const FIELD: Field = Field::EnterpriseStatus;
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(try_from = "HouseholdProductionDocument")]
pub enum HouseholdProduction {
    #[default]
    Unavailable,
    Available {
        milling_minutes: u32,
        baking_minutes: u32,
        cultivation_minutes: u32,
        harvest_start: u32,
        harvest_days: u32,
        annual_yield_per_plot: u32,
    },
}
impl HouseholdProduction {
    pub const FIREWOOD_MINUTES: u32 = 30;

    pub fn industrial() -> Self {
        Self::Available {
            milling_minutes: 30,
            baking_minutes: 30,
            cultivation_minutes: 10,
            harvest_start: super::calendar::HARVEST_START,
            harvest_days: super::calendar::HARVEST_DAYS,
            annual_yield_per_plot: 730,
        }
    }
}

#[derive(Deserialize)]
enum HouseholdProductionDocument {
    Unavailable,
    Available {
        milling_minutes: u32,
        baking_minutes: u32,
        cultivation_minutes: u32,
        harvest_start: u32,
        harvest_days: u32,
        annual_yield_per_plot: u32,
    },
}

impl TryFrom<HouseholdProductionDocument> for HouseholdProduction {
    type Error = anyhow::Error;

    fn try_from(document: HouseholdProductionDocument) -> Result<Self> {
        match document {
            HouseholdProductionDocument::Unavailable => Ok(Self::Unavailable),
            HouseholdProductionDocument::Available {
                milling_minutes,
                baking_minutes,
                cultivation_minutes,
                harvest_start,
                harvest_days,
                annual_yield_per_plot,
            } if [milling_minutes, baking_minutes, cultivation_minutes]
                .into_iter()
                .all(|minutes| (1..=480).contains(&minutes))
                && (1..=365).contains(&harvest_days)
                && harvest_start < 365
                && (1..=10_000).contains(&annual_yield_per_plot) =>
            {
                Ok(Self::Available {
                    milling_minutes,
                    baking_minutes,
                    cultivation_minutes,
                    harvest_start,
                    harvest_days,
                    annual_yield_per_plot,
                })
            }
            HouseholdProductionDocument::Available { .. } => {
                Err(anyhow!("invalid household recipes or harvest season"))
            }
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct OwnershipShare {
    pub household: u64,
    pub units: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Ownership {
    pub firm: u64,
    pub shares: Vec<OwnershipShare>,
}
impl Ownership {
    pub fn new(ownership: Self) -> Result<Self> {
        let total = ownership
            .shares
            .iter()
            .map(|share| u64::from(share.units))
            .sum::<u64>();
        let unique = ownership
            .shares
            .iter()
            .map(|share| share.household)
            .collect::<std::collections::BTreeSet<_>>();
        match total == 1_000_000
            && unique.len() == ownership.shares.len()
            && ownership.shares.iter().all(|share| share.units > 0)
        {
            true => Ok(ownership),
            false => Err(anyhow!(
                "ownership requires unique households and one million share units"
            )),
        }
    }
}

policy_document! {
    #[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
    #[serde(try_from = "LandDocument")]
    pub struct LandAccess from LandDocument {
        pub total_plots: u32,
        pub allocations: Vec<LandGrant>,
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct LandGrant {
    pub household: u64,
    pub plots: u32,
}
impl TryFrom<LandDocument> for LandAccess {
    type Error = anyhow::Error;

    fn try_from(document: LandDocument) -> Result<Self> {
        let land = document.policy();
        let allocated = land
            .allocations
            .iter()
            .map(|grant| u64::from(grant.plots))
            .sum::<u64>();
        let unique = land
            .allocations
            .iter()
            .map(|grant| grant.household)
            .collect::<std::collections::BTreeSet<_>>();
        match allocated <= u64::from(land.total_plots)
            && unique.len() == land.allocations.len()
            && land
                .allocations
                .iter()
                .all(|grant| grant.household > 0 && grant.plots <= 1000)
        {
            true => Ok(land),
            false => Err(anyhow!(
                "land allocations exceed finite land or repeat a household"
            )),
        }
    }
}

policy_document! {
    #[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
    #[serde(try_from = "ConditionsDocument")]
    pub struct WorkingConditions from ConditionsDocument {
        pub equipment_condition: PerMille,
        pub safety_provision: u32,
    }
}

impl TryFrom<ConditionsDocument> for WorkingConditions {
    type Error = anyhow::Error;

    fn try_from(document: ConditionsDocument) -> Result<Self> {
        let conditions = document.policy();
        match conditions.safety_provision <= 900 {
            true => Ok(conditions),
            false => Err(anyhow!("working conditions exceed per-mille bounds")),
        }
    }
}

word_codes! {
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum EnterpriseModel {
    #[default]
    Producer = 0,
    Distributor = 1,
    Store = 2,
}
}

impl StateCode for EnterpriseModel {
    const FIELD: Field = Field::EnterpriseModel;
}

impl EnterpriseModel {
    pub const FACTORY_PURCHASE_CAPACITY: u32 = 50;

    pub fn at(state: &State, site: usize) -> Self {
        state.code(site).unwrap_or_default()
    }

    pub fn is_merchant(self) -> bool {
        matches!(self, Self::Distributor | Self::Store)
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum CommercialNetworks {
    #[default]
    Disabled,
    Relationships,
    Information,
    Enabled,
}

impl CommercialNetworks {
    pub const RELATIONSHIP_DAYS: u32 = 90;
    pub const COMMISSION_PER_MILLE: u32 = 25;

    pub fn is_disabled(&self) -> bool {
        matches!(self, Self::Disabled)
    }

    pub(crate) fn fields(self) -> usize {
        match self {
            Self::Disabled => 0,
            Self::Relationships | Self::Information | Self::Enabled => {
                super::CommercialAccount::FIELDS
            }
        }
    }
}

policy_document! {
    #[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
    #[serde(try_from = "MerchantDocument")]
    pub struct MerchantSite from #[serde(deny_unknown_fields)] MerchantDocument {
        pub firm: u64,
        pub good: Good,
        pub handling_minutes: u32,
        pub units_per_shift: u32,
        pub reserve_days: u32,
        pub margin_per_mille: PerMille,
    }
}
pub type Distributor = MerchantSite;

impl TryFrom<MerchantDocument> for MerchantSite {
    type Error = anyhow::Error;

    fn try_from(document: MerchantDocument) -> Result<Self> {
        let merchant = document.policy();
        match (1..=480).contains(&merchant.handling_minutes)
            && (1..=100).contains(&merchant.units_per_shift)
            && (1..=match merchant.good.is_crop() {
                false => 30,
                true => super::calendar::DAYS_PER_YEAR,
            })
                .contains(&merchant.reserve_days)
        {
            true => Ok(merchant),
            false => Err(anyhow!(
                "merchant staffing, stock coverage, or margin is invalid"
            )),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct FirmConditions {
    pub firm: u64,
    pub conditions: WorkingConditions,
}

word_codes! {
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum FoodAccess {
    Satisfied = 0,
    MissingSupply = 1,
    Unaffordable = 2,
    MatchingFailure = 3,
}
}

impl StateCode for FoodAccess {
    const FIELD: Field = Field::FoodAccess;
}

pub struct OwnershipRegistry<'a> {
    pub ownership: &'a [Ownership],
}
impl<'a> OwnershipRegistry<'a> {
    pub fn new(state: &'a super::State) -> Result<Self> {
        let actors = state
            .actors
            .iter()
            .map(|actor| (actor.identity, actor.kind))
            .collect::<std::collections::BTreeMap<_, _>>();
        let mut firms = std::collections::BTreeSet::new();
        for ownership in &state.ownership {
            Ownership::new(ownership.clone())?;
            let valid = firms.insert(ownership.firm)
                && actors
                    .get(&ownership.firm)
                    .is_some_and(|kind| kind.is_firm())
                && ownership.shares.iter().all(|share| {
                    actors
                        .get(&share.household)
                        .is_some_and(|kind| kind.is_household())
                });
            match valid {
                true => (),
                false => Err(anyhow!("invalid ownership registry membership"))?,
            }
        }
        match firms.len()
            == state
                .actors
                .iter()
                .filter(|actor| actor.kind.is_firm())
                .count()
        {
            true => Ok(Self {
                ownership: &state.ownership,
            }),
            false => Err(anyhow!("every firm requires one ownership record")),
        }
    }
}
