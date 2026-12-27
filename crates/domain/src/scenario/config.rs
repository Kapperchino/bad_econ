use super::version::{SCENARIO_VERSION, ScenarioFeature, ScenarioVersion};
use crate::{
    BehaviorPolicy, Economy, Good, GroupTarget, HouseholdLiquidity, HouseholdPolicy, Legislation,
    PayrollPolicy, PerMille, Population, Position, RentPolicy, ResourceMap, Statute, bargaining,
    company, demography, enterprise, finance, food, labor, property, railway, research, supply,
};
use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, num::NonZeroU32};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, clap::ValueEnum)]
pub enum Experiment {
    Baseline,
    Shortage,
    Transport,
    Concentrated,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum MillModel {
    Historical,
    Generic,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum UnitSizing {
    Establishments,
    Crews,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum StoreNetwork {
    Separate,
    Combined,
}

macro_rules! scenario_config {
    ($($field:tt)*) => {
        #[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
        #[serde(try_from = "ScenarioDocument")]
        pub struct ScenarioConfig { $($field)* }

        #[derive(Deserialize)]
        #[serde(remote = "ScenarioConfig", deny_unknown_fields)]
        struct CurrentScenario { $($field)* }
    };
}

scenario_config! {
    #[serde(default)]
    pub economy: Economy,
    pub version: ScenarioVersion,
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub people: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub groups: Option<GroupTarget>,
    #[serde(default, skip_serializing_if = "is_zero_count")]
    pub households: u32,
    pub firms: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub firm_groups: Option<GroupTarget>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order_groups: Option<GroupTarget>,
    pub map_size: u32,
    #[serde(default)]
    pub resources: ResourceMap,
    pub search_radius: u32,
    pub commute_speed: u32,
    pub shipment_speed: u32,
    #[serde(default)]
    pub railway: railway::RailwayConfig,
    pub household_cash: u64,
    #[serde(default, skip_serializing_if = "HouseholdLiquidity::is_uniform")]
    pub household_liquidity: HouseholdLiquidity,
    #[serde(
        default,
        skip_serializing_if = "enterprise::EntrepreneurshipPolicy::is_default"
    )]
    pub entrepreneurship: enterprise::EntrepreneurshipPolicy,
    #[serde(default)]
    pub expansion: enterprise::ExpansionPolicy,
    pub firm_cash: u64,
    pub buffer_days: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub producer_buffer_days: Option<u32>,
    pub household_need: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub food: Option<food::FoodPolicy>,
    pub capacity: u32,
    pub packet_output: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub durable_packet_output: Option<u32>,
    pub packet_minutes: u32,
    #[serde(default, skip_serializing_if = "crate::shifts::ShiftLengths::is_packets")]
    pub shifts: crate::shifts::ShiftLengths,
    pub work_cap: u32,
    pub reserved_minutes: u32,
    pub wage: u32,
    pub prices: [u32; 3],
    pub reserve: u64,
    pub distribution_rate: PerMille,
    pub forecast_weight: PerMille,
    pub coverage: u32,
    pub minimum_price: NonZeroU32,
    pub delivery_penalty: u32,
    pub experiment: Experiment,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population: Option<Population>,
    #[serde(default, skip_serializing_if = "BehaviorPolicy::is_default")]
    pub behavior: BehaviorPolicy,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payroll: Option<PayrollPolicy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rent: Option<RentPolicy>,
    #[serde(default, skip_serializing_if = "Legislation::is_customary")]
    pub legislation: Legislation,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub household_policy: Option<HouseholdPolicy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finance: Option<finance::FinanceConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub research: Option<research::ResearchConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bargaining: Option<bargaining::BargainingPolicy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub labor: Option<labor::LaborRelations>,
    #[serde(default)]
    pub demography: demography::DemographicPolicy,
    #[serde(default)]
    pub household_production: enterprise::HouseholdProduction,
    #[serde(default)]
    pub distributors: Vec<enterprise::MerchantSite>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stores: Vec<enterprise::MerchantSite>,
    #[serde(default, skip_serializing_if = "enterprise::CommercialNetworks::is_disabled")]
    pub commercial_networks: enterprise::CommercialNetworks,
    #[serde(default)]
    pub ownership: Vec<enterprise::Ownership>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub companies: Vec<company::Company>,
    #[serde(default)]
    pub land_access: Option<enterprise::LandAccess>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub landless_share: Option<PerMille>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub property: Option<property::PropertyConfig>,
    #[serde(default)]
    pub working_conditions: Vec<enterprise::FirmConditions>,
}

fn is_zero_count(count: &u32) -> bool {
    *count == 0
}

impl ScenarioConfig {
    pub fn merchants(&self) -> impl Iterator<Item = &enterprise::MerchantSite> {
        self.distributors.iter().chain(&self.stores)
    }

    pub fn unit_sizing(&self) -> UnitSizing {
        match (&self.property, &self.population, self.economy) {
            (None, None, Economy::Industrial) => UnitSizing::Crews,
            _ => UnitSizing::Establishments,
        }
    }

    pub fn mill_model(&self) -> MillModel {
        match (
            self.economy,
            self.food.map(|food| food.milling),
            &self.population,
        ) {
            (Economy::Industrial, Some(_), None)
            | (Economy::Industrial, Some(food::MillCalibration::Historical), Some(_)) => {
                MillModel::Historical
            }
            _ => MillModel::Generic,
        }
    }

    pub fn store_network(&self) -> StoreNetwork {
        match !self.stores.is_empty()
            || (self.version.supports(ScenarioFeature::SeparateStores)
                && (self.economy == Economy::Industrial || !self.distributors.is_empty()))
        {
            true => StoreNetwork::Separate,
            false => StoreNetwork::Combined,
        }
    }

    pub(crate) fn region(&self, position: Position) -> Result<property::RegionIndex> {
        self.property
            .as_ref()
            .map_or(Ok(property::RegionIndex(0)), |property| {
                property.region(position)
            })
    }

    pub fn ring(&self) -> usize {
        self.search_radius.div_ceil(self.shipment_speed).max(1) as usize + 1
    }

    pub fn staffs_by_crews(&self) -> bool {
        self.finance.is_none() && self.payroll.is_none()
    }
    pub fn population_size(&self) -> u32 {
        self.people.unwrap_or(self.households)
    }

    pub(crate) fn firm_target(&self) -> u32 {
        self.firm_groups
            .map_or(self.firms, |groups| groups.get().min(self.firms))
    }

    pub(crate) fn owner_groups(&self) -> Option<usize> {
        self.groups
            .map(GroupTarget::get)
            .filter(|&groups| groups < self.population_size() && self.firm_target() < self.firms)
            .map(|groups| (groups / Self::GROUPS_PER_OWNER).max(1) as usize)
    }

    pub(crate) fn model_firms(&self) -> u32 {
        match self.version.supports(ScenarioFeature::FirmAttributes) {
            true => self
                .firm_target()
                .saturating_mul(2)
                .max(Self::FULLY_LISTED_FIRMS)
                .min(self.firms),
            false => self.firm_target(),
        }
    }

    pub(crate) fn most_firms_together(&self) -> u32 {
        let usual = self.firms.div_ceil(self.firm_target());
        usual
            .saturating_mul(Self::MOST_CROWDED)
            .min((Self::MOST_WORKERS / self.capacity).max(usual))
    }

    pub(crate) fn most_model_firms_together(&self) -> u32 {
        (self.most_firms_together() / self.firms.div_ceil(self.model_firms())).max(1)
    }

    pub fn chapters(&self) -> u32 {
        match self.firm_target() < self.firms {
            true => self
                .firms
                .div_ceil(self.firm_target())
                .saturating_mul(Self::MOST_CROWDED)
                .min(Self::MOST_CHAPTERS),
            false => 1,
        }
    }

    pub fn orders(&self) -> GroupTarget {
        self.order_groups.unwrap_or(GroupTarget::USUAL_ORDERS)
    }

    pub(crate) fn establishments(&self, model_firm: usize) -> u32 {
        let models = self.model_firms();
        self.firms / models + u32::from(model_firm < (self.firms % models) as usize)
    }

    pub(crate) fn firm_capacity(&self) -> u32 {
        self.capacity
            .min(Self::MOST_WORKERS / self.firms.div_ceil(self.firm_target()))
    }

    pub const MOST_PEOPLE: u32 = 4_000_000_000;
    pub const PEOPLE_PER_FIRM: u32 = 100;
    const MOST_FIRMS: u32 = Self::MOST_PEOPLE / Self::PEOPLE_PER_FIRM;
    const MOST_UNGROUPED_FIRMS: u32 = 20_000;
    const FULLY_LISTED_FIRMS: u32 = 200_000;
    const MOST_CROWDED: u32 = 4;
    const GROUPS_PER_OWNER: u32 = 8;
    const MOST_CHAPTERS: u32 = 64;
    pub(super) const MOST_FIRMS_PER_ROW: u32 = 20_000;
    pub const MOST_WORKERS: u32 = u32::MAX / 1440;
    pub(super) const HOUSEHOLDS: std::ops::RangeInclusive<u32> = 1..=1_000_000;

    pub(super) fn normalized(self) -> Result<Self> {
        let mut config = self;
        if let Some(people) = config.people {
            config.households = 0;
            config.demography.initial_household_members = 1;
            config.groups = config.groups.or(Some(GroupTarget::usual(people)));
        }
        config.property = config
            .property
            .take()
            .map(|property| property::PropertyConfig::new(property, config.map_size))
            .transpose()?;
        config.companies = config
            .companies
            .into_iter()
            .map(company::Company::new)
            .collect::<Result<_>>()?;
        config.ownership = config
            .ownership
            .into_iter()
            .map(enterprise::Ownership::new)
            .collect::<Result<Vec<_>>>()?;
        config.household_policy = config
            .household_policy
            .take()
            .map(|policy| HouseholdPolicy::new(policy, config.reserved_minutes))
            .transpose()?;
        config.population = config
            .population
            .take()
            .map(|population| Population::new(population, &config))
            .transpose()?;
        match (
            &config.labor,
            config.economy,
            config.household_production,
            &config.bargaining,
        ) {
            (None, ..)
            | (_, Economy::Industrial, enterprise::HouseholdProduction::Available { .. }, None) => {
                Ok(())
            }
            _ => Err(anyhow!(
                "labor relations need an industrial economy with household production and posted wages"
            )),
        }?;
        match (
            config.firm_groups,
            config.people,
            config.economy,
            &config.population,
            &config.property,
            &config.finance,
        ) {
            (None, ..) | (_, Some(_), Economy::Industrial, None, None, None) => Ok(()),
            _ => Err(anyhow!(
                "grouped firms need a generated industrial population without property or finance"
            )),
        }?;
        let bounds = [
            match config.people {
                Some(people) => (1..=ScenarioConfig::MOST_PEOPLE).contains(&people),
                None => ScenarioConfig::HOUSEHOLDS.contains(&config.households),
            },
            (3..=Self::MOST_FIRMS).contains(&config.firms),
            config.firm_target() >= 3,
            config.firms.div_ceil(config.firm_target()) <= Self::MOST_FIRMS_PER_ROW,
            (1..=100_000).contains(&config.map_size),
            (1..=config.map_size).contains(&config.search_radius),
            config.commute_speed > 0,
            (1..=1_000_000).contains(&config.shipment_speed),
            config.household_need > 0,
            config.household_need <= 100,
            (1..=10_000).contains(&config.capacity),
            (1..=100).contains(&config.packet_output),
            config
                .durable_packet_output
                .is_none_or(|output| (1..=100).contains(&output)),
            (1..=1440).contains(&config.packet_minutes),
            config.packet_minutes <= config.work_cap,
            config.work_cap <= 1440,
            config.reserved_minutes <= 1440,
            (1..=10_000).contains(&config.wage),
            config.minimum_price.get() <= crate::arithmetic::PRICE_LIMIT,
            config
                .prices
                .iter()
                .all(|p| (config.minimum_price.get()..=crate::arithmetic::PRICE_LIMIT).contains(p)),
            (1..=30).contains(&config.coverage),
            config.buffer_days <= 30,
            config.producer_buffer_days.is_none_or(|days| days <= 30),
            config.delivery_penalty <= 10_000,
        ];
        bounds
            .into_iter()
            .all(std::convert::identity)
            .then_some(config)
            .context("scenario parameter outside DeterministicV1 bounds")
    }

    pub(super) fn baseline(households: u32, seed: u64, experiment: Experiment) -> Result<Self> {
        (1..=Self::MOST_PEOPLE)
            .contains(&households)
            .then_some(())
            .context("scenario parameter outside DeterministicV1 bounds")?;
        let firms = (households / Self::PEOPLE_PER_FIRM).clamp(3, Self::MOST_UNGROUPED_FIRMS);
        let map_size = match households {
            0..=10_000 => 1000,
            10_001..=100_000 => 3000,
            _ => 10_000,
        };
        let mut config = Self {
            economy: Economy::Agrarian,
            version: ScenarioVersion::CURRENT,
            seed,
            people: None,
            groups: None,
            households,
            firms,
            firm_groups: None,
            order_groups: None,
            map_size,
            resources: ResourceMap::Generated,
            search_radius: 1000,
            commute_speed: 50,
            shipment_speed: 1000,
            railway: railway::RailwayConfig::default(),
            household_cash: 5000,
            household_liquidity: HouseholdLiquidity::Uniform,
            entrepreneurship: enterprise::EntrepreneurshipPolicy::default(),
            expansion: enterprise::ExpansionPolicy::default(),
            firm_cash: 200_000,
            buffer_days: 4,
            producer_buffer_days: None,
            household_need: 1,
            food: None,
            capacity: 100,
            packet_output: 3,
            durable_packet_output: None,
            packet_minutes: 360,
            shifts: crate::shifts::ShiftLengths::Packets,
            work_cap: 480,
            reserved_minutes: 960,
            wage: 1,
            prices: [150, 300, 450],
            reserve: 100_000,
            distribution_rate: PerMille::literal(100),
            forecast_weight: PerMille::literal(250),
            coverage: 2,
            minimum_price: NonZeroU32::MIN,
            delivery_penalty: 5,
            experiment,
            population: None,
            behavior: BehaviorPolicy::default(),
            payroll: None,
            rent: None,
            legislation: Legislation::default(),
            household_policy: None,
            finance: None,
            research: None,
            bargaining: None,
            labor: None,
            demography: demography::DemographicPolicy::default(),
            household_production: enterprise::HouseholdProduction::industrial(),
            distributors: Vec::new(),
            stores: Vec::new(),
            commercial_networks: enterprise::CommercialNetworks::Disabled,
            ownership: Vec::new(),
            companies: Vec::new(),
            land_access: None,
            landless_share: None,
            property: None,
            working_conditions: Vec::new(),
        };
        config.capacity = (supply::StartingDemand::new(&config)
            .production(Good::Bread)
            .div_ceil(u64::from(config.firms / 3) * u64::from(config.packet_output))
            as u32)
            .clamp(config.capacity, 10_000);
        match experiment {
            Experiment::Shortage => config.buffer_days = 0,
            Experiment::Transport => config.shipment_speed = 100,
            Experiment::Baseline | Experiment::Concentrated => (),
        }
        Ok(config)
    }
}

#[derive(Deserialize)]
#[serde(transparent)]
struct ScenarioDocument(serde_json::Value);

impl TryFrom<ScenarioDocument> for ScenarioConfig {
    type Error = anyhow::Error;
    fn try_from(document: ScenarioDocument) -> Result<Self> {
        let mut value = document.0;
        let version = value.get("version").and_then(serde_json::Value::as_u64);
        match version {
            Some(1) => {
                value["version"] = 2.into();
                forget(
                    value.get_mut("behavior"),
                    &["health_recovery", "hunger_damage"],
                );
                forget(
                    value.get_mut("household_policy"),
                    &["recovery", "deficit_damage", "fatigue_damage"],
                );
                value
                    .get_mut("population")
                    .and_then(|population| population.get_mut("households"))
                    .and_then(serde_json::Value::as_array_mut)
                    .into_iter()
                    .flatten()
                    .for_each(|household| forget(Some(household), &["health"]));
            }
            Some(version) if (2..=u64::from(SCENARIO_VERSION)).contains(&version) => (),
            _ => Err(anyhow!(
                "unsupported scenario format; expected version 1 through {SCENARIO_VERSION}"
            ))?,
        }
        if version < Some(ScenarioFeature::Legislation.introduced().into()) {
            legislate(&mut value)?;
        }
        if version < Some(ScenarioFeature::AttributeGroups.introduced().into()) {
            count_groups(&mut value)?;
        }
        if version < Some(ScenarioFeature::LightTrack.introduced().into()) {
            refine_track_upkeep(&mut value);
        }
        let current = CurrentScenario::deserialize(value)?;
        match (current.people, current.households) {
            (Some(_), 1..) => Err(anyhow!("choose one population count: people or households"))?,
            (None, _) if current.groups.is_some() => {
                Err(anyhow!("a number of groups requires a people count"))?
            }
            _ => (),
        }
        Ok(current)
    }
}

fn refine_track_upkeep(value: &mut serde_json::Value) {
    value
        .pointer_mut("/railway/maintenance")
        .and_then(serde_json::Value::as_object_mut)
        .into_iter()
        .flat_map(|upkeep| upkeep.values_mut())
        .for_each(|rate| {
            if let Some(old) = rate.as_u64() {
                *rate = (old * 10).into();
            }
        });
}

fn forget(value: Option<&mut serde_json::Value>, fields: &[&str]) {
    if let Some(object) = value.and_then(serde_json::Value::as_object_mut) {
        for field in fields {
            object.remove(*field);
        }
    }
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct CohortSizes {
    workers: NonZeroU32,
    farmers: NonZeroU32,
}

impl Default for CohortSizes {
    fn default() -> Self {
        let usual = NonZeroU32::new(GroupTarget::USUAL_SIZE).expect("a usual group has people");
        Self {
            workers: usual,
            farmers: usual,
        }
    }
}

fn count_groups(value: &mut serde_json::Value) -> Result<()> {
    let sizes = value
        .as_object_mut()
        .and_then(|scenario| scenario.remove("cohort_sizes"))
        .map(CohortSizes::deserialize)
        .transpose()?;
    let people = value
        .get("people")
        .and_then(serde_json::Value::as_u64)
        .map(u32::try_from)
        .transpose()?;
    match (people, sizes) {
        (Some(people), sizes) => {
            let CohortSizes { workers, farmers } = sizes.unwrap_or_default();
            let size = workers.min(farmers).get();
            value["groups"] = serde_json::to_value(GroupTarget::averaging(people, size))?;
            Ok(())
        }
        (None, None) => Ok(()),
        (None, Some(_)) => Err(anyhow!("cohort sizes require a people count")),
    }
}

fn legislate(value: &mut serde_json::Value) -> Result<()> {
    let relief = value
        .as_object_mut()
        .and_then(|scenario| scenario.remove("poor_law"))
        .map(|law| {
            law.get("relief_days")
                .and_then(serde_json::Value::as_u64)
                .context("a poor law requires relief days")
        })
        .transpose()?;
    let working_age = value
        .get_mut("demography")
        .and_then(serde_json::Value::as_object_mut)
        .and_then(|demography| demography.remove("minimum_work_age_years"))
        .map(|age| age.as_u64().context("a working age requires whole years"))
        .transpose()?;
    let settings = relief
        .into_iter()
        .flat_map(|days| {
            [
                (Statute::PoorRelief, days),
                (
                    Statute::PoorRate,
                    u64::from(crate::legislation::SETTING_SCALE),
                ),
            ]
        })
        .chain(working_age.map(|years| (Statute::ChildLabor, years)))
        .collect::<BTreeMap<_, _>>();
    if !settings.is_empty() {
        value["legislation"] = serde_json::to_value(settings)?;
    }
    Ok(())
}
