use super::{ScratchRegion, scratch_slot};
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
    comptime!(crate::domain::Field::FirstInput as u32) + slot
}

#[cube]
pub(in crate::simulation::economy) fn input_cost_field(slot: u32) -> u32 {
    comptime!(crate::domain::Field::FirstInputCost as u32) + slot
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
            peer: scratch[(source + start) as usize],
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
