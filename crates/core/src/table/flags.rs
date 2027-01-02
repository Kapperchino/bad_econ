use super::{Column, ColumnLoad};
use crate::gift::{AtomicWords, Giveable, Given};
use bad_econ_compute::kernel::prelude::*;
use bad_econ_compute::{storage::tiles::Words, system::GiftKind};

#[derive(KernelType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Flags {
    word: u32,
}

impl Flags {
    pub const COUNT: u32 = u32::BITS;
}

#[device_fn]
impl Flags {
    pub fn only(flag: u32) -> Flags {
        Flags { word: 1u32 << flag }
    }

    pub fn has(self, flag: u32) -> bool {
        (self.word >> flag) & 1 == 1
    }

    pub fn is_empty(self) -> bool {
        self.word == 0
    }

    pub fn take_first(&mut self) -> u32 {
        let first = self.word.trailing_zeros();
        self.word = self.word & (self.word - 1);
        first
    }
}

#[device_fn]
impl ColumnLoad for Flags {
    fn load(words: &Words, at: u32) -> Flags {
        Flags {
            word: words.get(at),
        }
    }

    fn store(words: &mut Words, at: u32, value: Flags) {
        words.set(at, value.word);
    }

    fn vacant(value: &Flags) -> bool {
        value.word == 0
    }
}

impl Column for Flags {
    const WORDS: usize = 1;
    type Host = u32;

    fn encode(host: u32, words: &mut Vec<u32>) {
        words.push(host);
    }

    fn decode(words: &[u32]) -> u32 {
        words[0]
    }
}

#[device_fn]
impl Given for Flags {
    fn fits(_amount: &Flags) -> bool {
        true
    }

    fn give(amount: &Flags, words: &AtomicWords, at: u32) {
        words[at as usize].fetch_or(amount.word);
    }
}

impl Giveable for Flags {
    const KIND: GiftKind = GiftKind::Flag;
}

#[derive(KernelType)]
pub struct DirtyRows {
    pending: u32,
    settled: u32,
}

#[device_fn]
impl DirtyRows {
    pub fn empty() -> DirtyRows {
        DirtyRows {
            pending: 0u32,
            settled: 0u32,
        }
    }

    pub fn mark(&mut self, slot: u32) {
        self.pending |= (1u32 << slot) & !self.settled;
    }

    pub fn settle(&mut self, slot: u32) {
        let bit = 1u32 << slot;
        self.pending &= !bit;
        self.settled |= bit;
    }

    pub fn settled(&self, slot: u32) -> bool {
        (self.settled >> slot) & 1u32 != 0
    }

    pub fn pending(&self) -> Flags {
        Flags { word: self.pending }
    }
}
