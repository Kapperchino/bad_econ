use bad_econ_compute::storage::{
    layout::{HIGH_WORD, LOW_WORD, TICK_WORDS},
    tiles::Words,
    words::{Ticks, ticks},
};
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Domain {
    Unbounded,
    Codes(u32),
    Rows(&'static str),
    Links(&'static str),
}

pub trait Column: ColumnLoad {
    const WORDS: usize;
    type Host: Copy + Default + PartialEq + std::fmt::Debug + Send + Sync + 'static;

    fn encode(host: Self::Host, words: &mut Vec<u32>);
    fn decode(words: &[u32]) -> Self::Host;

    fn domain() -> Domain {
        Domain::Unbounded
    }
}

#[cube]
pub trait ColumnLoad: CubeType + Sized + 'static {
    fn load(words: &Words, at: u32) -> Self;
    fn store(words: &mut Words, at: u32, value: Self);
}

#[cube]
impl ColumnLoad for Ticks {
    fn load(words: &Words, at: u32) -> Ticks {
        ticks(
            words.get(at + comptime!(LOW_WORD as u32)),
            words.get(at + comptime!(HIGH_WORD as u32)),
        )
    }

    fn store(words: &mut Words, at: u32, value: Ticks) {
        words.set(at + comptime!(LOW_WORD as u32), value.extract(LOW_WORD));
        words.set(at + comptime!(HIGH_WORD as u32), value.extract(HIGH_WORD));
    }
}

impl Column for Ticks {
    const WORDS: usize = TICK_WORDS;
    type Host = u64;

    fn encode(host: u64, words: &mut Vec<u32>) {
        words.extend([host as u32, (host >> u32::BITS) as u32]);
    }

    fn decode(words: &[u32]) -> u64 {
        u64::from(words[LOW_WORD]) | u64::from(words[HIGH_WORD]) << u32::BITS
    }
}

#[cube]
impl ColumnLoad for u32 {
    fn load(words: &Words, at: u32) -> u32 {
        words.get(at)
    }

    fn store(words: &mut Words, at: u32, value: u32) {
        words.set(at, value);
    }
}

impl Column for u32 {
    const WORDS: usize = 1;
    type Host = u32;

    fn encode(host: u32, words: &mut Vec<u32>) {
        words.push(host);
    }

    fn decode(words: &[u32]) -> u32 {
        words[0]
    }
}
