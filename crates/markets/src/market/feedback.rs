use crate::*;
use bad_econ_compute::storage::flags::CONTROL_WORDS;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum StapleRequests {
    Observed,
    Unobserved,
}

impl StapleRequests {
    pub fn of(stores: StoreNetwork, market: MarketFlag) -> Self {
        match (stores, market) {
            (
                StoreNetwork::Separate,
                MarketFlag::Household | MarketFlag::Input(InputMarket::Flour),
            ) => Self::Observed,
            _ => Self::Unobserved,
        }
    }
}

#[cube]
pub fn apply_feedback(ledger: &mut Ledger<'_>, feedback: &[u32], id: u32) {
    let config = ledger.config;
    if id < config.actors {
        let unfilled = FeedbackRecord::at(unfilled_offset(id)).count(feedback);
        ledger.set(Field::Unfilled, id, unfilled);
    }
}

pub fn words(actors: usize) -> usize {
    CONTROL_WORDS + actors * TICK_WORDS
}

#[cube]
pub(crate) fn unfilled_offset(firm: u32) -> u32 {
    comptime!(CONTROL_WORDS as u32) + firm * comptime!(TICK_WORDS as u32)
}

#[derive(CubeType, Clone, Copy)]
pub struct FeedbackRecord {
    at: u32,
}

#[cube]
impl FeedbackRecord {
    pub(super) fn at(at: u32) -> FeedbackRecord {
        FeedbackRecord { at }
    }

    fn word(&self, #[comptime] offset: usize) -> usize {
        offset_word(self.at, offset) as usize
    }

    pub(super) fn add(&self, feedback: &mut [u32], units: u32) {
        let reported = plus(self.count(&*feedback), ticks(units, 0)).value;
        feedback[self.word(LOW_WORD)] = reported.extract(LOW_WORD);
        feedback[self.word(HIGH_WORD)] = reported.extract(HIGH_WORD);
    }

    pub(super) fn count(&self, feedback: &[u32]) -> Ticks {
        ticks(
            feedback[self.word(LOW_WORD)],
            feedback[self.word(HIGH_WORD)],
        )
    }
}
