use super::policy::policy_document;
use super::{
    Good, MillModel, ProductionMethod, ScenarioConfig, Technique,
    industry::Recipe,
    inputs::InputTicks,
    recipes::BuildingRecipe,
    shifts::{ShiftLengths, Trade},
};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, Hash, Serialize, Deserialize, PartialEq, Eq)]
pub enum FoodIncome {
    #[default]
    Nominal,
    PurchasingPower,
}

impl FoodIncome {
    fn is_nominal(&self) -> bool {
        *self == Self::Nominal
    }
}

#[derive(Clone, Copy, Debug, Default, Hash, Serialize, Deserialize, PartialEq, Eq)]
pub enum WheatHusbandry {
    #[default]
    AnnualWheat,
    NorfolkFourCourse,
}

impl WheatHusbandry {
    pub const FODDER_PER_WHEAT: u32 = 1;
    pub const FODDER_PRICE_THIRDS: u32 = 2;
    pub const DIRECT_MILL_HECTARES: u32 = 100;
    pub const ROTATION_FIELDS: u32 = 4;
    pub const GROSS_PARTS: u32 = 8;
    pub const MARKETABLE_PARTS: u32 = 7;
    pub const HARVEST_WORK_PER_PACKET: u32 = 8;
    pub const COMMERCIAL_WORK_MINUTES_PER_UNIT: u32 = 31;
    pub const HOUSEHOLD_WORK_MINUTES_PER_UNIT: u32 = 63;

    fn is_annual(&self) -> bool {
        *self == Self::AnnualWheat
    }

    pub const fn wheat_fields(self) -> u32 {
        match self {
            Self::AnnualWheat => 1,
            Self::NorfolkFourCourse => Self::ROTATION_FIELDS,
        }
    }

    pub(crate) fn paid_days(self, growing_days: u32) -> u32 {
        match self {
            Self::AnnualWheat => growing_days,
            Self::NorfolkFourCourse => {
                growing_days + growing_days.div_ceil(Self::HARVEST_WORK_PER_PACKET)
            }
        }
    }
}

policy_document! {
    #[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
    #[serde(try_from = "FoodDocument")]
    pub struct FoodPolicy from #[serde(deny_unknown_fields)] FoodDocument {
        #[serde(default, skip_serializing_if = "MillCalibration::is_automatic")]
        pub milling: MillCalibration,
        pub medium_daily_salary: u32,
        pub rich_daily_salary: u32,
        pub wheat_kg_per_hectare: u32,
        #[serde(default, skip_serializing_if = "WheatHusbandry::is_annual")]
        pub commercial_wheat: WheatHusbandry,
        #[serde(default, skip_serializing_if = "FoodIncome::is_nominal")]
        pub income: FoodIncome,
    }
}

impl TryFrom<FoodDocument> for FoodPolicy {
    type Error = anyhow::Error;

    fn try_from(document: FoodDocument) -> Result<Self> {
        let policy = document.policy();
        (policy.medium_daily_salary > 0
            && policy.medium_daily_salary < policy.rich_daily_salary
            && (1..=10_000).contains(&policy.wheat_kg_per_hectare))
        .then_some(policy)
        .context("food policy requires ordered salary thresholds and a positive crop yield")
    }
}

impl Default for FoodPolicy {
    fn default() -> Self {
        Self {
            milling: MillCalibration::Automatic,
            medium_daily_salary: 2000,
            rich_daily_salary: 10_000,
            wheat_kg_per_hectare: 1601,
            commercial_wheat: WheatHusbandry::AnnualWheat,
            income: FoodIncome::Nominal,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum MillCalibration {
    #[default]
    Automatic,
    Historical,
}

impl MillCalibration {
    fn is_automatic(&self) -> bool {
        *self == Self::Automatic
    }
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub enum FlourMill {
    TraditionalWindmill,
    TowerWindmill,
    Watermill,
    SteamMill,
}

impl std::fmt::Display for FlourMill {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::TraditionalWindmill => "Traditional windmill (1 pair of stones)",
            Self::TowerWindmill => "Tower windmill (2 pairs of stones)",
            Self::Watermill => "Watermill (4 pairs of stones)",
            Self::SteamMill => "Steam mill (5 pairs of stones)",
        })
    }
}

impl FlourMill {
    pub const BASIC_BATCH_KG: u32 = 400;
    pub const STEAM_BATCH_KG: u32 = 800;

    pub fn installed(crew: u32, method: Option<ProductionMethod>) -> Self {
        match (Self::of_crew(crew), method) {
            (Self::TraditionalWindmill, _) => Self::TraditionalWindmill,
            (_, Some(ProductionMethod::SteamMilling)) => Self::SteamMill,
            (mill, _) => mill,
        }
    }

    pub fn of_crew(crew: u32) -> Self {
        match crew {
            crew if crew >= Self::Watermill.crew() => Self::Watermill,
            crew if crew >= Self::TowerWindmill.crew() => Self::TowerWindmill,
            _ => Self::TraditionalWindmill,
        }
    }

    pub fn steam_capable(crew: u32) -> bool {
        crew >= Self::TowerWindmill.crew()
    }

    pub const fn crew(self) -> u32 {
        self.weekly_shifts().div_ceil(7)
    }

    pub const fn daily_flour_kg(self) -> u32 {
        self.weekly_flour_kg().div_ceil(7)
    }

    pub const fn weekly_flour_kg(self) -> u32 {
        match self {
            Self::TraditionalWindmill => 2_000,
            Self::TowerWindmill => 10_000,
            Self::Watermill => 24_000,
            Self::SteamMill => 32_000,
        }
    }

    pub const fn batch_kg(self) -> u32 {
        match self {
            Self::SteamMill => Self::STEAM_BATCH_KG,
            _ => Self::BASIC_BATCH_KG,
        }
    }

    pub const fn weekly_shifts(self) -> u32 {
        self.weekly_flour_kg() / self.batch_kg()
    }

    pub const fn grain_per_batch(self) -> u32 {
        self.batch_kg() * 5 / 4
    }

    pub fn recipe(self, config: &ScenarioConfig) -> Recipe {
        let output = self.batch_kg();
        Recipe {
            technique: Technique {
                labor_minutes: config
                    .shifts
                    .mill_minutes(config.packet_minutes * (Self::BASIC_BATCH_KG / 20))
                    .min(config.work_cap)
                    .min(1440 - config.reserved_minutes)
                    .max(1),
                input_ticks: InputTicks::each(self.grain_per_batch()),
                output_ticks: output,
                crew: Technique::SINGLE,
            },
            inputs: [
                Some(Good::Grain),
                match self {
                    Self::SteamMill => Some(Good::Coal),
                    _ => None,
                },
            ],
        }
    }
}

impl FoodPolicy {
    pub const PRICES: [u32; 3] = [697, 1087, 468];
    pub const MAXIMUM_PORTIONS: u32 = 2;

    pub fn rotated_wheat_per_hectare(self) -> u32 {
        self.wheat_kg_per_hectare / self.commercial_wheat.wheat_fields()
    }

    pub fn industrial() -> Self {
        Self {
            income: FoodIncome::PurchasingPower,
            commercial_wheat: WheatHusbandry::NorfolkFourCourse,
            ..Self::default()
        }
    }

    pub(super) fn reserve_portions(self, config: &ScenarioConfig) -> u64 {
        match self.income {
            FoodIncome::Nominal => 1,
            FoodIncome::PurchasingPower => (u64::from(config.wage)
                * u64::from(config.packet_minutes)
                / (2 * u64::from(config.demography.initial_household_members)
                    * u64::from(config.household_need)
                    * u64::from(config.prices[2])))
            .clamp(1, u64::from(Self::MAXIMUM_PORTIONS)),
        }
    }

    pub fn inputs(self, good: Good, output: u64) -> u64 {
        match good {
            Good::Flour => (output * 5).div_ceil(4),
            Good::Bread => (output * 25).div_ceil(64),
            _ => output,
        }
    }

    pub fn bread(self, grain: u64) -> u64 {
        grain * 256 / 125
    }

    pub fn hectares(self, workers: u32, technique: Technique) -> u64 {
        self.land(u64::from(workers) * u64::from(technique.output_ticks))
    }

    pub fn land(self, daily_output: u64) -> u64 {
        let annual_output = daily_output * 365;
        let yield_kg = u64::from(self.wheat_kg_per_hectare);
        match self.commercial_wheat {
            WheatHusbandry::AnnualWheat => annual_output.div_ceil(yield_kg),
            WheatHusbandry::NorfolkFourCourse => (annual_output
                * u64::from(WheatHusbandry::ROTATION_FIELDS * WheatHusbandry::GROSS_PARTS))
            .div_ceil(yield_kg * u64::from(WheatHusbandry::MARKETABLE_PARTS)),
        }
    }
}

pub(super) fn technique(config: &ScenarioConfig, good: Good) -> Technique {
    building_technique(config, good)
        .unwrap_or_else(|| config.shifts.producer(good, packet_technique(config, good)))
}

pub(super) fn entry_technique(config: &ScenarioConfig, good: Good) -> Result<Technique> {
    building_technique(config, good).map_or_else(
        || {
            let packets = config.shifts.producer(good, Technique::new(240, 20, 20)?);
            Ok(match good {
                Good::Construction => Technique {
                    input_ticks: BuildingRecipe::materials(good, packets.output_ticks, |input| {
                        super::prices::production_price(config, input)
                    }),
                    ..packets
                },
                _ => packets,
            })
        },
        Ok,
    )
}

fn building_technique(config: &ScenarioConfig, good: Good) -> Option<Technique> {
    match (
        config.shifts,
        Trade::producing(good),
        BuildingRecipe::of(good),
    ) {
        (ShiftLengths::Historical, Some(trade), Some(recipe)) => {
            Some(recipe.technique(config, good, trade, |input| {
                super::prices::production_price(config, input)
            }))
        }
        _ => None,
    }
}

fn packet_technique(config: &ScenarioConfig, good: Good) -> Technique {
    let output_ticks = match good.consumption_interval() {
        2.. => config.durable_packet_output.unwrap_or(config.packet_output),
        _ => config.packet_output,
    };
    let base = Technique {
        labor_minutes: config.packet_minutes,
        input_ticks: match good.inputs()[0] {
            None => InputTicks::NONE,
            Some(_) => InputTicks::each(output_ticks),
        },
        output_ticks,
        crew: Technique::SINGLE,
    };
    match (config.food, good) {
        (Some(food), Good::Grain) if food.commercial_wheat == WheatHusbandry::NorfolkFourCourse => {
            let minutes = WheatHusbandry::COMMERCIAL_WORK_MINUTES_PER_UNIT.min(config.work_cap);
            let output_ticks = base.output_ticks.min(config.work_cap / minutes);
            Technique {
                labor_minutes: output_ticks * minutes,
                output_ticks,
                ..base
            }
        }
        (Some(_), Good::Flour) => Technique {
            input_ticks: InputTicks::each(25),
            output_ticks: 20,
            ..base
        },
        (Some(_), Good::Bread) => Technique {
            input_ticks: InputTicks::each(25),
            output_ticks: 64,
            ..base
        },
        (_, Good::Construction) => Technique {
            input_ticks: InputTicks::each(1),
            output_ticks: 1,
            ..base
        },
        _ => base,
    }
}

pub fn upgraded_recipe(
    config: &ScenarioConfig,
    method: ProductionMethod,
    good: Good,
    base: Technique,
) -> Recipe {
    match (method, good, config.mill_model()) {
        (ProductionMethod::SteamMilling, Good::Flour, MillModel::Historical) => {
            FlourMill::SteamMill.recipe(config)
        }
        _ => configured_upgrade(config, method, good, base),
    }
}

pub fn configured_upgrade(
    config: &ScenarioConfig,
    method: ProductionMethod,
    good: Good,
    base: Technique,
) -> Recipe {
    let limit = crate::shifts::MAXIMUM_SHIFT_UNITS;
    let mut recipe = method.recipe(good, base);
    if let (Some(_), Good::Flour | Good::Bread) = (config.food, good) {
        let batches = (limit / base.output_ticks)
            .min(limit / base.input_ticks.largest().max(1))
            .min(2);
        recipe.technique.input_ticks = base.input_ticks.map(|ticks| ticks * batches);
        recipe.technique.output_ticks = base.output_ticks * batches;
    }
    recipe.technique = config.shifts.producer(good, recipe.technique);
    recipe
}
