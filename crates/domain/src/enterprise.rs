use super::codes::{StateCode, word_codes};
use super::policy::policy_document;
use super::{Field, Good, Identity, PerMille, State};
use crate::arithmetic::{DrawKey, DrawPurpose};
use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

word_codes! {
#[derive(Clone, Copy)]
pub enum EstateStatus {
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

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub enum BusinessScale {
    SmallBusiness,
    Industrial,
}

impl BusinessScale {
    pub const INDUSTRIAL_CAPACITY: u32 = 20;

    pub fn industrial_producer(good: Good) -> bool {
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
            _ => Self::from_capacity(u64::from(actor.capacity)),
        }
    }

    fn from_capacity(capacity: u64) -> Self {
        if capacity < u64::from(Self::INDUSTRIAL_CAPACITY) {
            Self::SmallBusiness
        } else {
            Self::Industrial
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
            small_business_per_mille: PerMille::literal(298),
            industrial_per_mille: PerMille::literal(460),
        }
    }
}

impl ExpansionPolicy {
    fn checked(self) -> Result<Self> {
        (self.small_business_per_mille <= self.industrial_per_mille)
            .then_some(self)
            .context("expansion probabilities require 0 <= small business <= industrial <= 1000")
    }

    pub fn draw(seed: u64, owner: Identity) -> u32 {
        (DrawKey::opening(seed, owner, DrawPurpose::ExpansionDisposition).draw() % 1000) as u32
    }

    pub(crate) fn ambition(self, seed: u64, owner: Identity) -> Ambition {
        match Self::draw(seed, owner) {
            draw if draw < u32::from(self.small_business_per_mille) => Ambition::Expanding,
            draw if draw < u32::from(self.industrial_per_mille) => Ambition::ExpandingOnceBig,
            _ => Ambition::Settled,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Ambition {
    Expanding,
    ExpandingOnceBig,
    Settled,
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
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn interest(self, seed: u64, household: Identity) -> EntrepreneurialInterest {
        let draw = DrawKey::opening(seed, household, DrawPurpose::EntrepreneurialInterest).draw();
        if draw % 1000 < u64::from(self.interested_per_mille) {
            EntrepreneurialInterest::Interested
        } else {
            EntrepreneurialInterest::Uninterested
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
    pub household: Identity,
    pub units: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Ownership {
    pub firm: Identity,
    pub shares: Vec<OwnershipShare>,
}
impl Ownership {
    const UNITS: u32 = 1_000_000;

    pub(super) fn sole(firm: Identity, household: Identity) -> Self {
        Self {
            firm,
            shares: vec![OwnershipShare {
                household,
                units: Self::UNITS,
            }],
        }
    }

    pub(super) fn pooled(
        firm: Identity,
        owner: Identity,
        parts: [(Vec<OwnershipShare>, u64); 2],
    ) -> Self {
        let firms = parts.iter().map(|(_, firms)| firms).sum::<u64>().max(1);
        let held = parts
            .iter()
            .flat_map(|(shares, firms)| shares.iter().map(move |share| (share, firms)))
            .fold(BTreeMap::new(), |mut held, (share, count)| {
                *held.entry(share.household).or_insert(0) += u64::from(share.units) * count;
                held
            })
            .into_iter()
            .map(|(household, units)| (household, (units / firms) as u32))
            .collect::<BTreeMap<_, _>>();
        let rest = Self::UNITS - held.values().sum::<u32>();
        let shares = held
            .into_iter()
            .map(|(household, units)| OwnershipShare {
                household,
                units: units + rest * u32::from(household == owner),
            })
            .filter(|share| share.units > 0)
            .collect();
        Self { firm, shares }
    }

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
            .collect::<BTreeSet<_>>();
        (total == u64::from(Self::UNITS)
            && unique.len() == ownership.shares.len()
            && ownership.shares.iter().all(|share| share.units > 0))
        .then_some(ownership)
        .context("ownership requires unique households and one million share units")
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
    pub household: Identity,
    pub plots: u32,
}
impl LandAccess {
    pub(super) fn allocated(&self) -> u64 {
        self.allocations
            .iter()
            .map(|grant| u64::from(grant.plots))
            .sum()
    }

    fn checked(self) -> Result<Self> {
        let unique = self
            .allocations
            .iter()
            .map(|grant| grant.household)
            .collect::<BTreeSet<_>>();
        (self.allocated() <= u64::from(self.total_plots)
            && unique.len() == self.allocations.len()
            && self
                .allocations
                .iter()
                .all(|grant| grant.household.0 > 0 && grant.plots <= 1000))
        .then_some(self)
        .context("land allocations exceed finite land or repeat a household")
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

impl WorkingConditions {
    fn checked(self) -> Result<Self> {
        (self.safety_provision <= 900)
            .then_some(self)
            .context("working conditions exceed per-mille bounds")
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
    pub const DIRECT_SALE_CAPACITY: u32 = 50;

    pub fn at(state: &State, site: usize) -> Self {
        state.code(site).unwrap_or_default()
    }

    pub fn is_merchant(self) -> bool {
        matches!(self, Self::Distributor | Self::Store)
    }

    pub const STORE_CREW: u32 = 3;
    pub const DISTRIBUTOR_CREW: u32 = 10;

    pub const fn unit_crew(self, good: Good) -> u32 {
        match self {
            Self::Store => Self::STORE_CREW,
            Self::Distributor => Self::DISTRIBUTOR_CREW,
            Self::Producer => Self::producer_crew(good),
        }
    }

    const fn producer_crew(good: Good) -> u32 {
        match good {
            Good::Grain | Good::Flax | Good::Cotton | Good::Dye => 5,
            Good::Flour => super::food::FlourMill::TowerWindmill.crew(),
            Good::Bread | Good::Tools => 3,
            Good::Wood => 4,
            Good::Clothes | Good::LuxuryClothes | Good::Furniture | Good::LuxuryFurniture => 6,
            Good::Steel => 8,
            Good::Linen | Good::Cloth | Good::Construction => 10,
            Good::Iron | Good::Glass => 30,
            Good::Coal | Good::Locomotives => 100,
            Good::Housing | Good::Railway | Good::Fodder => 0,
        }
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

    pub fn fields(self) -> usize {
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
        pub firm: Identity,
        pub good: Good,
        pub handling_minutes: u32,
        pub units_per_shift: u32,
        pub reserve_days: u32,
        pub margin_per_mille: PerMille,
    }
}
pub type Distributor = MerchantSite;

impl MerchantSite {
    pub const BULK_MARGIN: u32 = 50;
    pub const RETAIL_MARGIN: u32 = 250;
    pub const MARGIN_REVIEW_DAYS: u32 = 7;

    pub const fn starting_margin(model: EnterpriseModel, good: Good) -> u32 {
        match (model, Good::CONSUMER_MASK & (1 << good as u32)) {
            (EnterpriseModel::Distributor, 0) => Self::BULK_MARGIN,
            _ => Self::RETAIL_MARGIN,
        }
    }

    fn checked(self) -> Result<Self> {
        let reserve_limit = if self.good.is_crop() {
            super::calendar::DAYS_PER_YEAR
        } else {
            30
        };
        ((1..=1440).contains(&self.handling_minutes)
            && (1..=crate::shifts::MAXIMUM_SHIFT_UNITS).contains(&self.units_per_shift)
            && (1..=reserve_limit).contains(&self.reserve_days))
        .then_some(self)
        .context("merchant staffing, stock coverage, or margin is invalid")
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct FirmConditions {
    pub firm: Identity,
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

pub struct OwnershipRegistry;

impl OwnershipRegistry {
    pub fn new(state: &State) -> Result<Self> {
        let actors = state
            .actors
            .iter()
            .map(|actor| (actor.identity, actor.kind))
            .collect::<BTreeMap<_, _>>();
        let mut firms = BTreeSet::new();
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
            valid
                .then_some(())
                .context("invalid ownership registry membership")?;
        }
        (firms.len() == state.actors.firms())
            .then_some(Self)
            .context("every firm requires one ownership record")
    }
}
