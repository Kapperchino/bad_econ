use super::*;
use crate::simulation::system::Kernel;

#[derive(CubeType, CubeLaunch)]
pub(super) struct BankInput {
    pub state: Box<[u32]>,
    pub banks: Box<[u32]>,
    pub loans: Box<[u32]>,
    pub output: Box<[u32]>,
    pub decisions: Box<[u32]>,
    pub control: Box<[Atomic<u32>]>,
    pub day: u32,
    pub count: u32,
    #[cube(comptime)]
    pub stage: FinanceStage,
}

pub(super) struct BankAccounting;

#[cube]
impl Kernel for BankAccounting {
    type Input = BankInput;

    fn execute(mut input: BankInput) {
        let stage = comptime!(input.stage);
        bank::account(&mut input, stage);
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct SupportNeedsInput {
    pub state: Box<[u32]>,
    pub recipients: Box<[u32]>,
    pub output: Box<[u32]>,
    pub count: u32,
}

pub(super) struct SupportNeeds;

#[cube]
impl Kernel for SupportNeeds {
    type Input = SupportNeedsInput;

    fn execute(mut input: SupportNeedsInput) {
        support::needs(&mut input);
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct SupportPlanInput {
    pub state: Box<[u32]>,
    pub recipients: Box<[u32]>,
    pub scanned: Box<[u32]>,
    pub output: Box<[u32]>,
    pub control: Box<[Atomic<u32>]>,
    pub count: u32,
    pub treasury: u32,
}

pub(super) struct SupportPlanning;

#[cube]
impl Kernel for SupportPlanning {
    type Input = SupportPlanInput;

    fn execute(mut input: SupportPlanInput) {
        support::plan(&mut input);
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct SupportPostInput {
    pub state: Box<[u32]>,
    pub recipients: Box<[u32]>,
    pub output: Box<[u32]>,
    pub count: u32,
    pub treasury: u32,
}

pub(super) struct SupportPosting;

#[cube]
impl Kernel for SupportPosting {
    type Input = SupportPostInput;

    fn execute(mut input: SupportPostInput) {
        support::post(&mut input);
    }
}
