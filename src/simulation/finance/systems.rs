use super::*;
use crate::simulation::parallel::workgroup::{TreeStorage, TreeStorageExpand, WorkgroupTree};
use crate::simulation::storage::tiles::Words;
use crate::simulation::system::Members;
use cubecl::tile::{Dimension, Tile};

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

    pub fn set_total(&mut self, #[comptime] channel: BankTotal, count: u32, id: u32, value: Ticks) {
        self.set(comptime!(channel as u32) * count + id, value);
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
