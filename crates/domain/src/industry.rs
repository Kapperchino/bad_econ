use super::codes::{StateCode, word_codes};
use super::{Field, Good, Technique};
use enumflags2::BitFlags;
use serde::{Deserialize, Serialize};

#[derive(
    Clone, Copy, Debug, Default, Hash, Serialize, Deserialize, PartialEq, Eq, clap::ValueEnum,
)]
pub enum Economy {
    #[default]
    Agrarian,
    Industrial,
}

word_codes! {
#[enumflags2::bitflags]
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Technology {
    Mechanization = 1,
    SteamPower = 2,
    Steelmaking = 4,
    PowerLooms = 8,
    SewingMachines = 16,
}
}

impl Technology {
    pub fn prerequisites(self) -> BitFlags<Self> {
        match self {
            Self::Mechanization => BitFlags::empty(),
            Self::SteamPower | Self::PowerLooms => Self::Mechanization.into(),
            Self::Steelmaking => Self::SteamPower.into(),
            Self::SewingMachines => Self::PowerLooms | Self::Steelmaking,
        }
    }
}

word_codes! {
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum ProductionMethod {
    MechanicalHarvesting = 1,
    SteamMilling = 2,
    MechanicalBaking = 3,
    SteamMining = 4,
    BessemerProcess = 5,
    PowerLooms = 6,
    SewingMachines = 7,
    Sawmills = 8,
    MachineTools = 9,
    FurnitureWorkshops = 10,
    Glassworks = 11,
    MechanizedConstruction = 12,
}
}

impl StateCode for ProductionMethod {
    const FIELD: Field = Field::ActiveMethod;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Recipe {
    pub technique: Technique,
    pub inputs: [Option<Good>; 2],
}

impl Recipe {
    pub(super) fn columns(self) -> [(Field, u64); 7] {
        let [first, second] = self.inputs.map(|input| input.map_or(0, |good| good as u64));
        let [first_ticks, second_ticks] = self.technique.input_ticks.into_array();
        [
            (Field::LaborMinutes, self.technique.labor_minutes.into()),
            (Field::FirstInputTicks, first_ticks.into()),
            (Field::SecondInputTicks, second_ticks.into()),
            (Field::OutputTicks, self.technique.output_ticks.into()),
            (Field::FirstInput, first),
            (Field::SecondInput, second),
            (Field::BatchCrew, self.technique.crew.into()),
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plant {
    pub building_work: u32,
    pub tools: u32,
}

impl Plant {
    pub const HANDICRAFT: Self = Self {
        building_work: 40,
        tools: 1,
    };

    pub const fn of(method: Option<ProductionMethod>) -> Self {
        match method {
            None => Self::HANDICRAFT,
            Some(method) => method.plant(),
        }
    }
}

pub struct ProductionScale;

impl ProductionScale {
    pub const BONUS_PER_DOUBLING: u32 = 50;
    pub const MAX_DOUBLINGS: u32 = 3;

    pub(super) fn bonus_per_mille(plots: u64) -> u32 {
        plots.max(1).ilog2().min(Self::MAX_DOUBLINGS) * Self::BONUS_PER_DOUBLING
    }
}

impl ProductionMethod {
    pub const fn plant(self) -> Plant {
        match self {
            Self::SewingMachines => Plant {
                building_work: 40,
                tools: 2,
            },
            Self::MechanicalHarvesting
            | Self::MechanicalBaking
            | Self::FurnitureWorkshops
            | Self::MechanizedConstruction => Plant {
                building_work: 40,
                tools: 3,
            },
            Self::Sawmills => Plant {
                building_work: 50,
                tools: 4,
            },
            Self::Glassworks => Plant {
                building_work: 60,
                tools: 4,
            },
            Self::SteamMining | Self::MachineTools => Plant {
                building_work: 60,
                tools: 5,
            },
            Self::SteamMilling | Self::PowerLooms => Plant {
                building_work: 60,
                tools: 6,
            },
            Self::BessemerProcess => Plant {
                building_work: 80,
                tools: 8,
            },
        }
    }

    pub fn technology(self) -> Technology {
        match self {
            Self::MechanicalHarvesting
            | Self::MechanicalBaking
            | Self::Sawmills
            | Self::FurnitureWorkshops
            | Self::MechanizedConstruction => Technology::Mechanization,
            Self::SteamMilling | Self::SteamMining | Self::Glassworks => Technology::SteamPower,
            Self::BessemerProcess | Self::MachineTools => Technology::Steelmaking,
            Self::PowerLooms => Technology::PowerLooms,
            Self::SewingMachines => Technology::SewingMachines,
        }
    }

    pub fn supports(self, good: Good) -> bool {
        Self::available(good) == Some(self)
    }

    pub fn available(good: Good) -> Option<Self> {
        match good {
            Good::Grain | Good::Flax | Good::Cotton | Good::Dye => Some(Self::MechanicalHarvesting),
            Good::Flour => Some(Self::SteamMilling),
            Good::Bread => Some(Self::MechanicalBaking),
            Good::Iron | Good::Coal => Some(Self::SteamMining),
            Good::Steel => Some(Self::BessemerProcess),
            Good::Linen | Good::Cloth => Some(Self::PowerLooms),
            Good::Clothes | Good::LuxuryClothes => Some(Self::SewingMachines),
            Good::Wood => Some(Self::Sawmills),
            Good::Tools => Some(Self::MachineTools),
            Good::Furniture | Good::LuxuryFurniture => Some(Self::FurnitureWorkshops),
            Good::Glass => Some(Self::Glassworks),
            Good::Construction => Some(Self::MechanizedConstruction),
            Good::Housing | Good::Locomotives | Good::Railway | Good::Fodder => None,
        }
    }

    pub fn recipe(self, good: Good, base: Technique) -> Recipe {
        let inputs = match self {
            Self::MechanicalHarvesting | Self::Sawmills => [Some(Good::Tools), None],
            Self::SteamMining => [Some(Good::Tools), Some(Good::Coal)],
            Self::SteamMilling => [Some(Good::Grain), Some(Good::Coal)],
            Self::MachineTools => [Some(Good::Steel), Some(Good::Wood)],
            _ => good.inputs(),
        };
        Recipe {
            technique: Technique {
                labor_minutes: (base.labor_minutes * 2 / 3).max(1),
                input_ticks: base.input_ticks.map(|ticks| ticks.max(1)),
                output_ticks: (base.output_ticks * 2).min(crate::shifts::MAXIMUM_BATCH_UNITS),
                crew: base.crew,
            },
            inputs,
        }
    }
}

pub fn goods_array<'de, D, T>(deserializer: D) -> Result<[T; Good::COUNT], D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de> + Default + Copy,
{
    super::PerGood::legacy(deserializer).map(super::PerGood::into_array)
}
