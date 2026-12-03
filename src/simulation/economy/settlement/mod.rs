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

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::simulation::economy) enum OrderScratch {
    Statuses = 4,
    RangeStarts = 5,
    RangeLengths = 6,
    Remainders = 7,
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
        let start = scratch[order_slot(OrderScratch::RangeStarts, count, job) as usize];
        let length = scratch[order_slot(OrderScratch::RangeLengths, count, job) as usize];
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

#[cube]
pub(in crate::simulation::economy) fn order_slot(
    #[comptime] region: OrderScratch,
    count: u32,
    row: u32,
) -> u32 {
    comptime!(region as u32) * count + row
}
