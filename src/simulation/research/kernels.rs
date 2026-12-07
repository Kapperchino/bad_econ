use super::{access::ResearchView, layout::KernelResearchConfig};
use crate::domain::{codes::word_codes, research::RESEARCH_SCALE};
use crate::simulation::{
    gpu::random::Stream,
    system::{Kernel, Partitioning},
};
use cubecl::prelude::*;
use cubecl::tile::{Dimension, TileTensor};

pub(super) const WORK: Dimension = Dimension(2);
pub(super) const WORD: Dimension = Dimension(3);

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

    fn execute(input: ResearchInput, space: &Partitioning) {
        let stage = comptime!(input.stage);
        let mut research = ResearchView::new(input, space);
        for group in space {
            for unit in &group {
                let id = unit.origin(WORK);
                match stage {
                    ResearchStage::Opening => {
                        research.select_method(id);
                        research.open_machine(id);
                        research.open_stock(id);
                        research.open_project(id);
                    }
                    ResearchStage::ProductionReadiness => research.production_readiness(id),
                    ResearchStage::MachineCapacity => research.machine_capacity(id),
                    ResearchStage::StockCapacity => research.stock_capacity(id),
                    ResearchStage::Strike => research.strike(id),
                    ResearchStage::Maintenance => research.maintain(id),
                    ResearchStage::Attempt => research.research(id),
                    ResearchStage::MachineClose => research.close_machine(id),
                    ResearchStage::StockClose => research.close_stock(id),
                    ResearchStage::Summary => research.summarize(id),
                    ResearchStage::Audit => research.audit(id),
                }
            }
        }
    }
}
