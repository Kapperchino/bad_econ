use crate::simulation::{
    economy::*,
    storage::flags::{FAULT_WORD, FeedbackHeader},
};

pub(in crate::simulation) const RECORD_WORDS: usize = 4;

pub(in crate::simulation) fn fixed_words(actors: usize) -> usize {
    FeedbackHeader::WORDS + 6 * actors
}

#[cube]
pub(in crate::simulation) fn unfilled_offset(firm: u32) -> u32 {
    comptime!(FeedbackHeader::WORDS as u32) + firm * comptime!(TICK_WORDS as u32)
}

pub(in crate::simulation) fn initial_words(actors: usize) -> usize {
    fixed_words(actors) + actors + 1 + 2 * actors * RECORD_WORDS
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

    fn record_offset(&self, record: u32) -> u32 {
        self.records + record * comptime!(RECORD_WORDS as u32)
    }

    pub fn observe(&self, feedback: &[Atomic<u32>], order: &StapleOrder) {
        let shortage = positive(order.funded, order.filled);
        let head = self.heads + order.actor;
        let mut link = feedback[head as usize].load();
        let mut record = 0;
        while link > 0 && record == 0 {
            let at = self.record_offset(link - 1);
            if feedback[(at + 1) as usize].load() == order.seller {
                record = link;
            }
            link = feedback[at as usize].load();
        }
        if record == 0 && !equal(shortage, zero()) {
            let next = feedback[self.cursor as usize].fetch_add(1);
            let capacity = (feedback.len() as u32 - self.records) / comptime!(RECORD_WORDS as u32);
            if next < capacity {
                let at = self.record_offset(next);
                feedback[(at + 1) as usize].store(order.seller);
                feedback[(at + 2) as usize].store(0);
                feedback[(at + 3) as usize].store(0);
                feedback[at as usize].store(feedback[head as usize].load());
                feedback[head as usize].store(next + 1);
                record = next + 1;
            } else {
                KernelFaults::new(comptime!(FaultFlags::STAPLE_OBSERVATION_CAPACITY))
                    .record(feedback);
            }
        }
        if record > 0 {
            let at = self.record_offset(record - 1);
            let previous = ticks(
                feedback[(at + 2) as usize].load(),
                feedback[(at + 3) as usize].load(),
            );
            let visible = maximum(positive(previous, order.filled), shortage);
            feedback[(at + 2) as usize].store(visible.extract(LOW_WORD));
            feedback[(at + 3) as usize].store(visible.extract(HIGH_WORD));
        }
    }

    pub fn corrected(&self, feedback: &[Atomic<u32>], seller: u32, legacy: Ticks) -> Ticks {
        let terminal = self.terminal_offset(seller);
        let observed = self.observations + 2 * seller;
        let exclude = ticks(
            feedback[terminal as usize].exchange(0),
            feedback[(terminal + 1) as usize].exchange(0),
        );
        let include = ticks(
            feedback[observed as usize].exchange(0),
            feedback[(observed + 1) as usize].exchange(0),
        );
        plus(positive(legacy, exclude), include).record(feedback)
    }
}

#[cube(launch)]
pub(in crate::simulation) fn publish_staple_observations(feedback: &[Atomic<u32>], actors: u32) {
    let journal = StapleJournal::new(actors);
    let count = feedback[journal.cursor as usize].load();
    let mut record = grid_position();
    while record < count as usize && feedback[FAULT_WORD].load() == 0 {
        let at = journal.record_offset(record as u32);
        let seller = feedback[(at + 1) as usize].load();
        let quantity = ticks(
            feedback[(at + 2) as usize].load(),
            feedback[(at + 3) as usize].load(),
        );
        if !equal(quantity, zero()) {
            market::feedback::add_count(feedback, journal.observations + 2 * seller, quantity);
        }
        record += grid_cubes() as usize * CUBE_DIM as usize;
    }
}
