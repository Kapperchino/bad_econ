use bad_econ_compute::{
    storage::{codes::Code, tiles::Words},
    system::{AsBufferArg, Resource},
};
use bad_econ_core::{
    Ticks, parameters, table,
    table::{Ref, Unique},
};
use bad_econ_domain::{
    Good, MillModel, ProductionMethod,
    codes::word_codes,
    research::{AdoptionPolicy, Consent},
};
use bad_econ_world::tables::{Actor, EachGood};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttemptOutcome {
    Idle = 0,
    Ineligible = 1,
    MissingResources = 2,
    NoTime = 3,
    Failed = 4,
    Discovered = 5,
}
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrikeParticipation {
    Working = 0,
    Striking = 1,
}
}

#[table]
pub struct Lab {
    discovered: u32,
    mastered: u32,
    permitted: u32,
    adopted: u32,
    consumed: Indexed<EachGood, Ticks>,
}

#[table]
pub struct LabRule {
    owner: Unique<Actor>,
    researcher: Unique<Actor>,
    adoption: Code<AdoptionPolicy>,
    consent: Code<Consent>,
    production_requirements: u32,
    discovered: u32,
    mastered: u32,
    permitted: u32,
    adopted: u32,
}

#[table]
pub struct Method {
    lab: Ref<Lab>,
    identity: u32,
    requirements: u32,
    labor_minutes: u32,
    first_input_ticks: u32,
    second_input_ticks: u32,
    output_ticks: u32,
    first_input: u32,
    second_input: u32,
}

#[table]
pub struct Project {
    attempts: Ticks,
    discoveries: Ticks,
    exposure: u32,
    outcome: Code<AttemptOutcome>,
    probability: u32,
}

#[table]
pub struct ProjectRule {
    lab: Ref<Lab>,
    prerequisites: u32,
    outcomes: u32,
    inputs: Indexed<EachGood, u32>,
    labor_minutes: u32,
    minimum_effort: u32,
    pioneer_effort: u32,
    capacity: u32,
    relatedness: u32,
    shape: u32,
    signal: u32,
}

#[table]
pub struct Machine {
    remaining: Ticks,
    condition: u32,
    produced_before: Ticks,
    consumed: Ticks,
    maintenance_restoration: u32,
}

#[table]
pub struct MachineRule {
    firm: Unique<Actor>,
    initial_service: Ticks,
    maximum_packets: u32,
    nameplate: u32,
    downtime: u32,
    wear: u32,
    maintenance_good: Code<Good>,
    maintenance_ticks: u32,
    restoration: u32,
}

#[table]
pub struct MachineReport {
    consumed: Indexed<EachGood, Ticks>,
}

#[table]
pub struct Stock {
    stock: u32,
    produced_before: Ticks,
    extracted: Ticks,
}

#[table]
pub struct StockRule {
    firm: Unique<Actor>,
    maximum_packets: u32,
    capacity: u32,
    renewal: u32,
    extraction: u32,
}

#[table]
pub struct Strike {
    score: u32,
    probability: u32,
    participation: Code<StrikeParticipation>,
}

#[table]
pub struct StrikeRule {
    household: Unique<Actor>,
    grievance: u32,
    solidarity: u32,
    trust: u32,
    efficacy: u32,
    peers: u32,
    cost: u32,
    risk: u32,
}

#[parameters]
pub struct MillRule {
    separate_method: u32,
}

impl MillRule {
    pub fn of(mills: MillModel) -> Self {
        Self {
            separate_method: match mills {
                MillModel::Historical => ProductionMethod::SteamMilling as u32,
                _ => u32::MAX,
            },
        }
    }
}

#[parameters]
pub struct WorkdayRule {
    limit: u32,
}

macro_rules! shared_words {
    ($($resource:ident, $launch:ident => $name:literal),+ $(,)?) => {
        $(
            #[derive(CubeType, CubeLaunch, Clone)]
            #[expand(derive(Clone))]
            pub struct $resource {
                words: Words,
            }

            impl Resource for $resource {
                const NAME: &'static str = $name;

                fn standing() -> Option<Self::CompilationArg> {
                    Some(Self::CompilationArg {
                        words: Words::standing(),
                    })
                }
            }

            impl $resource {
                pub fn launch(words: &CubeTensor) -> $launch {
                    $launch::new(words.buffer_arg())
                }
            }
        )+
    };
}

shared_words!(
    HazardTable, HazardTableLaunch => "research_hazards",
    DiscoverySamples, DiscoverySamplesLaunch => "discovery_samples",
    StrikeSamples, StrikeSamplesLaunch => "strike_samples",
);

#[cube]
impl HazardTable {
    pub fn words(&self) -> Words {
        self.words.clone()
    }
}

#[cube]
impl DiscoverySamples {
    pub fn value(&self, project: u32) -> f32 {
        f32::reinterpret(self.words.get(project))
    }
}

#[cube]
impl StrikeSamples {
    pub fn value(&self, strike: u32) -> f32 {
        f32::reinterpret(self.words.get(strike))
    }
}
