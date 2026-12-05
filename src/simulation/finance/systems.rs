use super::*;
use crate::simulation::parallel::workgroup::{TreeStorage, TreeStorageExpand, WorkgroupTree};
use crate::simulation::storage::tiles::Words;
use crate::simulation::system::{Kernel, Members, Partitioning};
use cubecl::tile::{Dimension, Tile, TileTensor};

pub(super) const ITEM: Dimension = Dimension(2);
pub(super) const ITEM_WORD: Dimension = Dimension(3);
pub(super) const LOAN: Dimension = Dimension(4);
pub(super) const LOAN_WORD: Dimension = Dimension(5);
pub(super) const WORD: Dimension = Dimension(6);
pub(super) const OUTCOME_WORD: Dimension = Dimension(7);
pub(super) const TICK_WORD: Dimension = Dimension(8);

#[derive(CubeType, Clone)]
pub(super) struct Balances {
    words: Words,
}

#[cube]
impl Balances {
    pub fn of(tile: &Tile) -> Balances {
        Balances {
            words: Words::of(tile, WORD),
        }
    }

    pub fn value(&self, coordinate: u32) -> Ticks {
        self.words.amount(coordinate * TICK_WORDS as u32)
    }

    pub fn set(&mut self, coordinate: u32, value: Ticks) {
        self.words.set_amount(coordinate * TICK_WORDS as u32, value);
    }
}

#[derive(CubeType)]
struct OutcomeLanes {
    faults: Shared<[u32]>,
    events: Shared<[u32]>,
}

#[cube]
impl TreeStorage for OutcomeLanes {
    fn merge(&mut self, destination: usize, source: usize) {
        self.faults[destination] |= self.faults[source];
        self.events[destination] += self.events[source];
    }
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct GroupOutcome {
    pub faults: u32,
    pub events: u32,
}

#[cube]
impl GroupOutcome {
    pub fn fold(faults: u32, events: u32, members: &Members) -> GroupOutcome {
        let mut lanes = OutcomeLanes {
            faults: WorkgroupTree::lanes::<u32>(faults, members),
            events: WorkgroupTree::lanes::<u32>(events, members),
        };
        WorkgroupTree::reduce::<OutcomeLanes>(&mut lanes, members);
        let outcome = GroupOutcome {
            faults: lanes.faults[0],
            events: lanes.events[0],
        };
        sync_cube();
        outcome
    }

    pub fn write(&self, outcomes: &mut Words, group: u32) {
        let row = group * PhaseOutcome::WORDS as u32;
        outcomes.set(row + PhaseOutcome::FAULTS as u32, self.faults);
        outcomes.set(row + PhaseOutcome::EVENTS as u32, self.events);
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct BankTiles {
    pub state: TileTensor<'static>,
    pub banks: TileTensor<'static>,
    pub loans: TileTensor<'static>,
    pub totals: TileTensor<'static>,
    pub decisions: TileTensor<'static>,
    pub outcomes: TileTensor<'static>,
    pub day: u32,
    pub count: u32,
    pub loan_count: u32,
    #[cube(comptime)]
    pub stage: FinanceStage,
}

pub(super) struct BankAccounting;

#[cube]
impl Kernel for BankAccounting {
    type Input = BankTiles;

    fn execute(input: BankTiles, space: &Partitioning) {
        bank::account(input, space);
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct SupportNeedTiles {
    pub state: TileTensor<'static>,
    pub recipients: TileTensor<'static>,
    pub needs: TileTensor<'static>,
    pub count: u32,
}

pub(super) struct SupportNeeds;

#[cube]
impl Kernel for SupportNeeds {
    type Input = SupportNeedTiles;

    fn execute(input: SupportNeedTiles, space: &Partitioning) {
        support::needs(input, space);
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct SupportPlanTiles {
    pub state: TileTensor<'static>,
    pub recipients: TileTensor<'static>,
    pub scanned: TileTensor<'static>,
    pub output: TileTensor<'static>,
    pub outcomes: TileTensor<'static>,
    pub count: u32,
    pub treasury: u32,
}

pub(super) struct SupportPlanning;

#[cube]
impl Kernel for SupportPlanning {
    type Input = SupportPlanTiles;

    fn execute(input: SupportPlanTiles, space: &Partitioning) {
        support::plan(input, space);
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct SupportPostTiles {
    pub state: TileTensor<'static>,
    pub recipients: TileTensor<'static>,
    pub output: TileTensor<'static>,
    pub count: u32,
    pub treasury: u32,
}

pub(super) struct SupportPosting;

#[cube]
impl Kernel for SupportPosting {
    type Input = SupportPostTiles;

    fn execute(input: SupportPostTiles, space: &Partitioning) {
        support::post(input, space);
    }
}
