use super::*;
pub use bad_econ_compute::parallel::workgroup::{TreeStorage, TreeStorageExpand, WorkgroupTree};
pub use bad_econ_compute::storage::tiles::Words;
use bad_econ_compute::system::Members;
use bad_econ_core::{
    system::{touch_read, touch_write},
    table::ColumnMarker,
};
use bad_econ_world::tables::actor;

#[derive(CubeType, Clone)]
pub(super) struct Balances {
    words: Words,
}

#[cube]
impl Balances {
    pub fn new(words: &Words) -> Balances {
        Balances {
            words: words.clone(),
        }
    }

    pub fn cash(&self, coordinate: u32) -> Ticks {
        comptime!(touch_read(actor::cash::ID));
        self.value(coordinate)
    }

    pub fn set_cash(&mut self, coordinate: u32, value: Ticks) {
        comptime!(touch_write(actor::cash::ID));
        self.set(coordinate, value);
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
