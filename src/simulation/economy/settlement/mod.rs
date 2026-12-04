use super::{ScratchRegion, parameters::EconomyParameters, scratch_slot};
use crate::domain::Field;
use crate::simulation::storage::codes::field_word;
use crate::simulation::storage::state::{Ledger, ReadLedger, ReadLedgerExpand};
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
pub(in crate::simulation::economy) struct SortedOrders {
    source: u32,
    count: u32,
}

#[cube]
impl SortedOrders {
    pub(in crate::simulation::economy) fn new(source: u32, count: u32) -> SortedOrders {
        SortedOrders { source, count }
    }

    pub(in crate::simulation::economy) fn of(parameters: &EconomyParameters) -> SortedOrders {
        SortedOrders::new(parameters.sort_source, parameters.count)
    }

    pub(in crate::simulation::economy) fn peer(&self, position: u32) -> usize {
        (self.source + position) as usize
    }

    pub(in crate::simulation::economy) fn buyer(&self, position: u32) -> usize {
        (self.source + self.count + position) as usize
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
        scratch: &[u32],
        count: u32,
        source: u32,
        job: u32,
    ) -> JobRange {
        let start = scratch[scratch_slot(ScratchRegion::RangeStarts, count, job) as usize];
        let length = scratch[scratch_slot(ScratchRegion::RangeLengths, count, job) as usize];
        JobRange {
            start,
            length,
            peer: scratch[SortedOrders::new(source, count).peer(start)],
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
