use crate::ledger::TickLayout;
use crate::simulation::{
    economy::*,
    storage::{
        flags::{FAULT_WORD, FeedbackHeader},
        rows::word_layout,
    },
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

    pub(super) fn count(&self, feedback: &[Atomic<u32>]) -> Ticks {
        ticks(
            feedback[self.word(LOW_WORD)].load(),
            feedback[self.word(HIGH_WORD)].load(),
        )
    }

    fn take_count(&self, feedback: &[Atomic<u32>]) -> Ticks {
        ticks(
            feedback[self.word(LOW_WORD)].exchange(0),
            feedback[self.word(HIGH_WORD)].exchange(0),
        )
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

    pub fn observe(&self, feedback: &[Atomic<u32>], order: &StapleOrder) {
        let shortage = positive(order.funded, order.filled);
        let head = self.heads + order.actor;
        let mut link = feedback[head as usize].load();
        let mut record = 0;
        while link > 0 && record == 0 {
            let entry = self.entry(link - 1);
            if feedback[entry.word(StapleRecord::SELLER)].load() == order.seller {
                record = link;
            }
            link = feedback[entry.word(StapleRecord::NEXT)].load();
        }
        if record == 0 && !equal(shortage, zero()) {
            let next = feedback[self.cursor as usize].fetch_add(1);
            let capacity = (feedback.len() as u32 - self.records) / comptime!(RECORD_WORDS as u32);
            if next < capacity {
                let entry = self.entry(next);
                feedback[entry.word(StapleRecord::SELLER)].store(order.seller);
                feedback[entry.word(StapleRecord::UNMET_LOW)].store(0);
                feedback[entry.word(StapleRecord::UNMET_HIGH)].store(0);
                feedback[entry.word(StapleRecord::NEXT)].store(feedback[head as usize].load());
                feedback[head as usize].store(next + 1);
                record = next + 1;
            } else {
                KernelFaults::new(comptime!(FaultFlags::STAPLE_OBSERVATION_CAPACITY))
                    .record(feedback);
            }
        }
        if record > 0 {
            let entry = self.entry(record - 1);
            let previous = ticks(
                feedback[entry.word(StapleRecord::UNMET_LOW)].load(),
                feedback[entry.word(StapleRecord::UNMET_HIGH)].load(),
            );
            let visible = maximum(positive(previous, order.filled), shortage);
            feedback[entry.word(StapleRecord::UNMET_LOW)].store(visible.extract(LOW_WORD));
            feedback[entry.word(StapleRecord::UNMET_HIGH)].store(visible.extract(HIGH_WORD));
        }
    }

    pub fn corrected(&self, feedback: &[Atomic<u32>], seller: u32, legacy: Ticks) -> Ticks {
        let terminal = FeedbackRecord::at(self.terminal_offset(seller));
        let observed = FeedbackRecord::at(self.observation_offset(seller));
        let exclude = terminal.take_count(feedback);
        let include = observed.take_count(feedback);
        plus(positive(legacy, exclude), include).record(feedback)
    }
}

#[derive(CubeType, CubeLaunch)]
pub(in crate::simulation) struct ObservationInput {
    pub feedback: Box<[Atomic<u32>]>,
    pub actors: u32,
}

pub(in crate::simulation) struct PublishStapleObservations;

#[cube]
impl Kernel for PublishStapleObservations {
    type Input = ObservationInput;

    fn execute(input: ObservationInput, space: &Partitioning) {
        let feedback = &input.feedback;
        let journal = StapleJournal::new(input.actors);
        for group in space {
            for unit in &group {
                let record = Members::of(space, &unit).item;
                let count = feedback[journal.cursor as usize].load();
                if record < count && feedback[FAULT_WORD].load() == 0 {
                    let entry = journal.entry(record);
                    let seller = feedback[entry.word(StapleRecord::SELLER)].load();
                    let quantity = ticks(
                        feedback[entry.word(StapleRecord::UNMET_LOW)].load(),
                        feedback[entry.word(StapleRecord::UNMET_HIGH)].load(),
                    );
                    if !equal(quantity, zero()) {
                        market::feedback::add_count(
                            feedback,
                            journal.observation_offset(seller),
                            quantity,
                        );
                    }
                }
            }
        }
    }
}
