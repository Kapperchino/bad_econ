use super::feedback::{FeedbackEntry, FeedbackJournal, SegmentTotal, add_count};
use crate::ledger::TickLayout;
use crate::simulation::storage::tiles::{SharedWords, SharedWordsExpand};
use crate::simulation::{
    economy::*,
    parallel::group::{Grouped, clear_key, store_key},
    parallel::workgroup::{TreeStorage, TreeStorageExpand, WorkgroupTree},
    storage::{flags::FeedbackHeader, rows::word_layout},
    system::{Kernel, Partitioning},
};

word_layout!(
    struct StapleRecord {
        next: u32 => NEXT,
        seller: u32 => SELLER,
        unmet: TickLayout => UNMET,
    }
);

impl StapleRecord {
    const UNMET_LOW: usize = Self::UNMET + TickLayout::LOW;
    const UNMET_HIGH: usize = Self::UNMET + TickLayout::HIGH;
}

pub(in crate::simulation) const RECORD_WORDS: usize = StapleRecord::WORDS;

pub(in crate::simulation) fn fixed_words(actors: usize) -> usize {
    FeedbackHeader::WORDS + 6 * actors
}

#[cube]
pub(in crate::simulation) fn unfilled_offset(firm: u32) -> u32 {
    comptime!(FeedbackHeader::WORDS as u32) + firm * comptime!(TICK_WORDS as u32)
}

pub(in crate::simulation) fn record_capacity(words: usize, actors: usize) -> usize {
    words.saturating_sub(fixed_words(actors) + actors + 1) / RECORD_WORDS
}

pub(in crate::simulation) fn initial_words(actors: usize) -> usize {
    fixed_words(actors) + actors + 1 + 2 * actors * RECORD_WORDS
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct FeedbackRecord {
    at: u32,
}

#[cube]
impl FeedbackRecord {
    pub(super) fn at(at: u32) -> FeedbackRecord {
        FeedbackRecord { at }
    }

    pub(super) fn word(&self, #[comptime] offset: usize) -> usize {
        offset_word(self.at, offset) as usize
    }

    pub(super) fn count(&self, feedback: &[u32]) -> Ticks {
        ticks(
            feedback[self.word(LOW_WORD)],
            feedback[self.word(HIGH_WORD)],
        )
    }

    fn take_count(&self, feedback: &[u32]) -> Ticks {
        let count = self.count(feedback);
        feedback.store_word(self.word(LOW_WORD), 0);
        feedback.store_word(self.word(HIGH_WORD), 0);
        count
    }
}

#[derive(CubeType)]
pub(super) struct StapleJournal {
    terminal: u32,
    observations: u32,
    heads: u32,
    cursor: u32,
    records: u32,
}

#[derive(CubeType)]
pub(super) struct StapleOrder {
    pub actor: u32,
    pub seller: u32,
    pub funded: Ticks,
    pub filled: Ticks,
}

#[cube]
impl StapleJournal {
    pub fn new(actors: u32) -> Self {
        let terminal = comptime!(FeedbackHeader::WORDS as u32) + 2 * actors;
        let observations = terminal + 2 * actors;
        let heads = observations + 2 * actors;
        let cursor = heads + actors;
        StapleJournal {
            terminal,
            observations,
            heads,
            cursor,
            records: cursor + 1,
        }
    }

    pub fn terminal_offset(&self, seller: u32) -> u32 {
        self.terminal + 2 * seller
    }

    fn observation_offset(&self, seller: u32) -> u32 {
        self.observations + 2 * seller
    }

    fn entry(&self, record: u32) -> FeedbackRecord {
        FeedbackRecord::at(self.records + record * comptime!(RECORD_WORDS as u32))
    }

    pub fn observe(
        &self,
        feedback: &[u32],
        journal: &mut FeedbackJournal,
        id: u32,
        order: &StapleOrder,
    ) {
        let shortage = positive(order.funded, order.filled);
        let head = self.heads + order.actor;
        let mut link = feedback[head as usize];
        let mut record = 0;
        while link > 0 && record == 0 {
            let entry = self.entry(link - 1);
            if feedback[entry.word(StapleRecord::SELLER)] == order.seller {
                record = link;
            }
            link = feedback[entry.word(StapleRecord::NEXT)];
        }
        if record == 0 && !equal(shortage, zero()) {
            journal.request_record(id, order, shortage);
        }
        if record > 0 {
            let entry = self.entry(record - 1);
            let previous = ticks(
                feedback[entry.word(StapleRecord::UNMET_LOW)],
                feedback[entry.word(StapleRecord::UNMET_HIGH)],
            );
            let visible = maximum(positive(previous, order.filled), shortage);
            feedback.store_word(
                entry.word(StapleRecord::UNMET_LOW),
                visible.extract(LOW_WORD),
            );
            feedback.store_word(
                entry.word(StapleRecord::UNMET_HIGH),
                visible.extract(HIGH_WORD),
            );
        }
    }

    pub fn allocate(&self, feedback: &[u32], journal: &FeedbackJournal, id: u32, next: u32) {
        let capacity = (feedback.len() as u32 - self.records) / comptime!(RECORD_WORDS as u32);
        if next < capacity {
            let actor = journal.field(id, comptime!(FeedbackEntry::ACTOR));
            let head = self.heads + actor;
            let entry = self.entry(next);
            feedback.store_word(
                entry.word(StapleRecord::SELLER),
                journal.field(id, comptime!(FeedbackEntry::SELLER)),
            );
            feedback.store_word(
                entry.word(StapleRecord::UNMET_LOW),
                journal.field(id, comptime!(FeedbackEntry::SHORTAGE_LOW)),
            );
            feedback.store_word(
                entry.word(StapleRecord::UNMET_HIGH),
                journal.field(id, comptime!(FeedbackEntry::SHORTAGE_HIGH)),
            );
            feedback.store_word(entry.word(StapleRecord::NEXT), feedback[head as usize]);
            feedback.store_word(head as usize, next + 1);
        } else {
            KernelFaults::new(comptime!(FaultFlags::STAPLE_OBSERVATION_CAPACITY)).record(feedback);
        }
    }

    pub fn records(&self, feedback: &[u32]) -> u32 {
        feedback[self.cursor as usize]
    }

    pub fn advance_to(&self, feedback: &[u32], records: u32) {
        feedback.store_word(self.cursor as usize, records);
    }

    pub fn corrected(&self, feedback: &[u32], seller: u32, legacy: Ticks) -> Ticks {
        let terminal = FeedbackRecord::at(self.terminal_offset(seller));
        let observed = FeedbackRecord::at(self.observation_offset(seller));
        let exclude = terminal.take_count(feedback);
        let include = observed.take_count(feedback);
        plus(positive(legacy, exclude), include).record(feedback)
    }
}

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct ObservationInput {
    pub feedback: Box<[u32]>,
    pub keys: Box<[u32]>,
    pub actors: u32,
}

pub(in crate::simulation) struct PublishStapleObservations;

#[cube]
impl Kernel for PublishStapleObservations {
    type Input = ObservationInput;

    fn execute(input: ObservationInput, space: &Partitioning) {
        let feedback = &input.feedback;
        let mut keys = Words::buffer(&input.keys);
        let journal = StapleJournal::new(input.actors);
        for group in space {
            for unit in &group {
                let record = Members::of(space, &unit).item;
                let count = feedback[journal.cursor as usize];
                clear_key(&mut keys, record);
                if record < count && KernelFaults::load(feedback).is_empty() {
                    let entry = journal.entry(record);
                    let seller = feedback[entry.word(StapleRecord::SELLER)];
                    let quantity = ticks(
                        feedback[entry.word(StapleRecord::UNMET_LOW)],
                        feedback[entry.word(StapleRecord::UNMET_HIGH)],
                    );
                    if !equal(quantity, zero()) {
                        store_key(&mut keys, record, seller);
                    }
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct FoldObservationsInput {
    pub feedback: Box<[u32]>,
    pub groups: Box<[u32]>,
    pub items: u32,
    pub region: u32,
    pub actors: u32,
    #[cube(comptime)]
    pub pass: ObservationPass,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum ObservationPass {
    Partials,
    Totals,
}

#[derive(CubeType)]
struct RunTotals {
    values: Shared<[u64]>,
    flags: Shared<[u32]>,
}

#[cube]
impl TreeStorage for RunTotals {
    fn merge(&mut self, destination: usize, source: usize) {
        let flags = self.flags[destination];
        let previous = self.values[destination];
        let sum = self.values[source] + previous;
        let open = (flags & 1) == 0;
        self.values[destination] = select(open, sum, previous);
        self.flags[destination] = select(
            open,
            flags | self.flags[source] | (u32::cast_from(sum < previous) << 1),
            flags,
        );
    }
}

#[derive(CubeType, Clone, Copy)]
struct ObservationRun {
    seller: u32,
    position: u32,
    total: SegmentTotal,
}

#[cube]
impl ObservationRun {
    fn scan(
        feedback: &[u32],
        groups: &Words,
        grouped: &Grouped,
        journal: &StapleJournal,
        members: &Members,
    ) -> ObservationRun {
        let position = members.item;
        let count = grouped.count(groups);
        let mut seller = u32::MAX.runtime();
        let mut unmet = 0u64.runtime();
        let mut head = members.unit == 0;
        if position < count {
            let entry = journal.entry(grouped.item(groups, position));
            seller = grouped.key(groups, position);
            unmet = native(ticks(
                feedback[entry.word(StapleRecord::UNMET_LOW)],
                feedback[entry.word(StapleRecord::UNMET_HIGH)],
            ));
            head |= grouped.first(groups, position);
        }
        let mut tree = RunTotals {
            values: WorkgroupTree::lanes::<u64>(unmet, members),
            flags: WorkgroupTree::lanes::<u32>(u32::cast_from(head), members),
        };
        WorkgroupTree::inclusive_scan::<RunTotals>(&mut tree, members);
        let flags = tree.flags[members.unit as usize];
        ObservationRun {
            seller,
            position,
            total: SegmentTotal {
                value: tree.values[members.unit as usize],
                overflow: (flags & 2) != 0,
            },
        }
    }
}

#[cube]
fn store_partial(groups: &mut Words, grouped: &Grouped, group: u32, run: &ObservationRun) {
    groups.set(grouped.spare(3 * group), run.total.value as u32);
    groups.set(grouped.spare(3 * group + 1), (run.total.value >> 32) as u32);
    groups.set(
        grouped.spare(3 * group + 2),
        u32::cast_from(run.total.overflow),
    );
}

#[cube]
fn load_partial(groups: &Words, grouped: &Grouped, group: u32) -> SegmentTotal {
    SegmentTotal {
        value: u64::cast_from(groups.get(grouped.spare(3 * group)))
            | (u64::cast_from(groups.get(grouped.spare(3 * group + 1))) << 32),
        overflow: groups.get(grouped.spare(3 * group + 2)) != 0,
    }
}

pub(in crate::simulation) struct FoldObservations;

#[cube]
impl Kernel for FoldObservations {
    type Input = FoldObservationsInput;

    fn execute(input: FoldObservationsInput, space: &Partitioning) {
        let feedback = &input.feedback;
        let mut groups = Words::buffer(&input.groups);
        let grouped = Grouped::new(input.items, input.region);
        let journal = StapleJournal::new(input.actors);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let run = ObservationRun::scan(feedback, &groups, &grouped, &journal, &members);
                match comptime!(input.pass) {
                    ObservationPass::Partials => {
                        if members.unit + 1 == members.width
                            && (members.group + 1) * members.width < grouped.count(&groups)
                        {
                            store_partial(&mut groups, &grouped, members.group, &run);
                        }
                    }
                    ObservationPass::Totals => {
                        if run.seller != u32::MAX && grouped.last(&groups, run.position) {
                            let mut total = run.total;
                            let mut start = members.group * members.width;
                            while start > 0
                                && grouped.key(&groups, start) == run.seller
                                && grouped.key(&groups, start - 1) == run.seller
                            {
                                let previous = start / members.width - 1;
                                total.merge(&load_partial(&groups, &grouped, previous));
                                start = previous * members.width;
                            }
                            add_count(feedback, journal.observation_offset(run.seller), &total);
                        }
                    }
                }
            }
        }
    }
}
