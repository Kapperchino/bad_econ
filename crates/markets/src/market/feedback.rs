use super::distribution;
use crate::*;
use bad_econ_compute::{Device, storage::flags::CONTROL_WORDS};
use bad_econ_core::{
    system,
    system::{Config, FrameArg, Res, ResMut, Resource, RowId},
};
use bad_econ_world::{
    host::{Books, EconomyHost},
    tables::{Actor, LaterActor},
};
use burn_wgpu::CubeTensor;

#[derive(CubeType, CubeLaunch, FrameArg)]
pub struct Feedback {
    pub words: Box<[u32]>,
}

impl Resource for Feedback {
    const NAME: &'static str = "feedback";
}

#[cube]
impl Feedback {
    pub fn turn_away(&mut self, seller: u32, units: u32) {
        FeedbackRecord::at(unfilled_offset(seller)).add(&mut self.words, units);
    }
}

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

pub fn apply(host: &EconomyHost<'_>, feedback: &CubeTensor) {
    host.play()
        .supply::<Feedback>(|| FeedbackLaunch {
            words: feedback.buffer_arg(),
        })
        .run(apply_feedback);
}

pub fn record_orders(
    host: &EconomyHost<'_>,
    feedback: &CubeTensor,
    parameters: &EconomyParameters,
) {
    host.play()
        .supply::<EconomyParameters>(|| parameters.launch())
        .supply::<Feedback>(|| FeedbackLaunch {
            words: feedback.buffer_arg(),
        })
        .run(record_retail_orders);
}

#[system(over = Actor)]
fn apply_feedback(id: RowId, mut books: Books, feedback: Res<Feedback>) {
    let unfilled = FeedbackRecord::at(unfilled_offset(id.row)).count(&feedback.get().words);
    Ledger::new(&books.words, &books.config).set(Field::Unfilled, id.row, unfilled);
}

#[system(over = LaterActor)]
fn record_retail_orders(
    id: RowId,
    mut books: Books,
    terms: Config<EconomyParameters>,
    mut feedback: ResMut<Feedback>,
) {
    distribution::record(
        &mut EconomyView::of(&books),
        &mut feedback.value.words,
        terms.value.traded_good(),
        books.later(id.row),
    );
}

fn words(actors: usize) -> usize {
    CONTROL_WORDS + actors * TICK_WORDS
}

pub fn buffer(device: &Device, actors: usize) -> CubeTensor {
    device.tensor(&vec![0; words(actors)])
}

pub fn resized(device: &Device, feedback: &CubeTensor, actors: usize) -> CubeTensor {
    device.resize_scratch(feedback, words(actors))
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
