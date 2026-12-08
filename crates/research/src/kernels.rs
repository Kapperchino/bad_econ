use super::{
    capacity::Capacity, layout::KernelResearchConfig, monitor::Monitor, projects::Laboratories,
};
use bad_econ_compute::system::WORK;
pub use bad_econ_compute::{
    gpu::random::Stream,
    system::{Kernel, Partitioning},
};
use bad_econ_domain::{codes::word_codes, research::RESEARCH_SCALE};
use cubecl::prelude::*;
use cubecl::tile::TileTensor;

#[derive(Clone, Copy)]
pub(super) enum StageOutput {
    Shards,
    Summary,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResearchStage {
    Opening,
    ProductionReadiness,
    MachineCapacity,
    StockCapacity,
    Strike,
    Maintenance,
    Attempt,
    MachineClose,
    StockClose,
    Summary,
    Audit,
}

impl ResearchStage {
    pub(super) fn stream(self) -> Option<Stream> {
        match self {
            Self::Strike => Some(Stream::Strikes),
            Self::Attempt => Some(Stream::Research),
            _ => None,
        }
    }

    pub(super) fn output(self) -> StageOutput {
        match self {
            Self::Summary => StageOutput::Shards,
            _ => StageOutput::Summary,
        }
    }
}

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

pub(super) const STRIKE_BIAS: u32 = 1500;
const STRIKE_PRESSURE_WEIGHT: u32 = 6;
const STRIKE_DETERRENT_WEIGHT: u32 = 3;
pub(super) const STRIKE_SCORE_OFFSET: i32 =
    (STRIKE_DETERRENT_WEIGHT * RESEARCH_SCALE + STRIKE_BIAS) as i32;
pub(super) const STRIKE_SCORE_SPAN: u32 =
    STRIKE_SCORE_OFFSET as u32 + STRIKE_PRESSURE_WEIGHT * RESEARCH_SCALE - STRIKE_BIAS;
const _: () = assert!(STRIKE_SCORE_OFFSET == 4500 && STRIKE_SCORE_SPAN == 9000);

#[derive(CubeType, Clone, Copy, Debug, PartialEq, Eq)]
pub struct StrikeScore {
    word: u32,
}

impl StrikeScore {
    pub fn stored(word: u32) -> Self {
        Self { word }
    }

    pub fn signed(self) -> i32 {
        self.word as i32 - STRIKE_SCORE_OFFSET
    }
}

#[cube]
impl StrikeScore {
    pub fn encode(score: i32) -> StrikeScore {
        StrikeScore {
            word: u32::cast_from(score + STRIKE_SCORE_OFFSET),
        }
    }

    pub fn word(&self) -> u32 {
        self.word
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct ResearchInput {
    pub main: TileTensor<'static>,
    pub state: TileTensor<'static>,
    pub config: KernelResearchConfig,
    pub table: TileTensor<'static>,
    pub samples: TileTensor<'static>,
    pub output: TileTensor<'static>,
    pub control: Box<[u32]>,
    pub shards: u32,
    #[cube(comptime)]
    pub stage: ResearchStage,
}

pub(super) struct ResearchSystem;

#[cube]
impl Kernel for ResearchSystem {
    type Input = ResearchInput;

    fn execute(mut input: ResearchInput, space: &Partitioning) {
        let stage = comptime!(input.stage);
        let mut laboratories = Laboratories::new(&mut input, space);
        let mut capacity = Capacity::new(&mut input, space);
        let mut monitor = Monitor::new(&mut input, space);
        let control: &mut [u32] = &mut input.control;
        for group in space {
            for unit in &group {
                let id = unit.origin(WORK);
                match stage {
                    ResearchStage::Opening => {
                        laboratories.select_method(id);
                        capacity.open_machine(id);
                        capacity.open_stock(id);
                        laboratories.open_project(id);
                    }
                    ResearchStage::ProductionReadiness => laboratories.production_readiness(id),
                    ResearchStage::MachineCapacity => capacity.machine_capacity(id),
                    ResearchStage::StockCapacity => capacity.stock_capacity(id),
                    ResearchStage::Strike => laboratories.strike(id),
                    ResearchStage::Maintenance => capacity.maintain(id, control),
                    ResearchStage::Attempt => laboratories.research(id, control),
                    ResearchStage::MachineClose => capacity.close_machine(id, control),
                    ResearchStage::StockClose => capacity.close_stock(id, control),
                    ResearchStage::Summary => monitor.summarize(id, control),
                    ResearchStage::Audit => monitor.audit(id, control),
                }
            }
        }
    }
}
