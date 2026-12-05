use super::{ScratchRegion, SortedOrders, scratch_slot};
use crate::domain::Field;
use crate::simulation::storage::codes::field_word;
use crate::simulation::storage::state::{Ledger, ReadLedger, ReadLedgerExpand};
use crate::simulation::storage::tiles::Words;
use cubecl::prelude::*;

pub(in crate::simulation) mod batch;
pub(in crate::simulation::economy) mod clearing;
pub(in crate::simulation::economy) mod events;
pub(in crate::simulation::economy) mod groups;
pub(in crate::simulation) mod ledger;
pub(in crate::simulation) mod payroll;
pub(in crate::simulation) mod scheduler;

pub(in crate::simulation::economy) const INPUT_SLOTS: u32 = 2;

#[cube]
pub(in crate::simulation::economy) fn input_good_field(slot: u32) -> u32 {
    field_word(Field::FirstInput) + slot
}

#[cube]
pub(in crate::simulation::economy) fn input_cost_field(slot: u32) -> u32 {
    field_word(Field::FirstInputCost) + slot
}

#[derive(CubeType, Clone, Copy)]
pub(in crate::simulation::economy) struct InputGoods {
    pub first: u32,
    pub second: u32,
}

#[cube]
impl InputGoods {
    pub(in crate::simulation::economy) fn load(ledger: &Ledger<'_>, peer: u32) -> InputGoods {
        InputGoods {
            first: ledger.number(Field::FirstInput, peer),
            second: ledger.number(Field::SecondInput, peer),
        }
    }
}

#[derive(CubeType, Clone, Copy)]
pub(in crate::simulation::economy) struct JobRange {
    pub start: u32,
    pub length: u32,
    pub peer: u32,
}

#[cube]
impl JobRange {
    pub(in crate::simulation::economy) fn load(
        scratch: &Words,
        count: u32,
        source: u32,
        job: u32,
    ) -> JobRange {
        let start = scratch.get(scratch_slot(ScratchRegion::RangeStarts, count, job));
        let length = scratch.get(scratch_slot(ScratchRegion::RangeLengths, count, job));
        JobRange {
            start,
            length,
            peer: scratch.get(SortedOrders::new(source, count).peer(start) as u32),
        }
    }

    pub(in crate::simulation::economy) fn end(&self) -> u32 {
        self.start + self.length
    }

    pub(in crate::simulation::economy) fn complete(&self, control: &[Atomic<u32>]) {
        control[crate::simulation::storage::flags::PROGRESS_WORD].fetch_max(self.length);
        control[crate::simulation::storage::flags::COMPLETED_WORD].fetch_add(self.length);
    }
}
