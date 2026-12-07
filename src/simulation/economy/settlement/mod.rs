use super::market::pricing;
use super::{ScratchRegion, SortedOrders, scratch_slot};
use crate::domain::Field;
use crate::simulation::parallel::{self, Reduction};
use crate::simulation::storage::codes::field_word;
use crate::simulation::storage::flags::{COMPLETED_WORD, PROGRESS_WORD};
use crate::simulation::storage::state::{ActorTable, Ledger, ReadLedger, ReadLedgerExpand};
use crate::simulation::storage::tiles::Words;
use crate::simulation::storage::words::Ticks;
use cubecl::prelude::*;

pub(in crate::simulation) mod batch;
pub(in crate::simulation::economy) mod clearing;
pub(in crate::simulation::economy) mod events;
pub(in crate::simulation::economy) mod groups;
pub(in crate::simulation) mod payroll;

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

    pub(in crate::simulation::economy) fn record_cost(
        ledger: &mut Ledger<'_>,
        actors: &ActorTable,
        buyer: u32,
        good: u32,
        cost: Ticks,
    ) {
        for input in 0u32..INPUT_SLOTS {
            if ledger.number_at(input_good_field(input), buyer) == good {
                ledger.set_at(input_cost_field(input), buyer, cost);
            }
        }
        if pricing::merchant(&*ledger, buyer) {
            let field = pricing::cost_field(ledger.config, actors.kind(buyer).bits(), good);
            ledger.set_at(field, buyer, cost);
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

    pub(in crate::simulation::economy) fn complete(
        &self,
        scratch: &mut Words,
        count: u32,
        job: u32,
    ) {
        record_evidence(scratch, count, job, self.length);
    }
}

#[cube]
pub(in crate::simulation::economy) fn record_evidence(
    scratch: &mut Words,
    count: u32,
    job: u32,
    completed: u32,
) {
    scratch.set(scratch_slot(ScratchRegion::Evidence, count, job), completed);
}

#[derive(CubeType, Clone, Copy)]
pub(in crate::simulation::economy) struct Evidence {
    pub completed: u32,
    pub progress: u32,
}

#[cube]
impl Evidence {
    pub(in crate::simulation::economy) fn empty() -> Evidence {
        Evidence {
            completed: 0u32,
            progress: 0u32,
        }
    }

    pub(in crate::simulation::economy) fn add(&mut self, completed: u32) {
        self.completed += completed;
        self.progress = max(self.progress, completed);
    }

    pub(in crate::simulation::economy) fn commit(
        &self,
        control: &mut [u32],
        members: &crate::simulation::system::Members,
    ) {
        let completed = parallel::reduce::<u32>(self.completed, comptime!(Reduction::Sum), members);
        let progress =
            parallel::reduce::<u32>(self.progress, comptime!(Reduction::Maximum), members);
        if members.unit == 0 {
            control[COMPLETED_WORD] = control[COMPLETED_WORD] + completed;
            control[PROGRESS_WORD] = max(control[PROGRESS_WORD], progress);
        }
    }
}

#[cube]
pub(in crate::simulation::economy) fn fold_evidence(
    scratch: &mut Words,
    control: &mut [u32],
    count: u32,
    jobs: u32,
    members: &crate::simulation::system::Members,
) {
    let mut evidence = Evidence::empty();
    let mut job = members.unit;
    while job < jobs {
        let cell = scratch_slot(ScratchRegion::Evidence, count, job);
        evidence.add(scratch.get(cell));
        scratch.set(cell, 0u32);
        job += members.width;
    }
    evidence.commit(control, members);
}
