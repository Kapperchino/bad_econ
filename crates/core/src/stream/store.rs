use super::{Record, StreamInput, StreamInputLaunch};
use crate::kernel::BoundArgument;
use anyhow::Result;
use bad_econ_compute::{
    Device,
    gpu::tensor::word_slice,
    system::{AsBufferArg, DISPATCH_WORDS},
};
use burn_wgpu::CubeTensor;

pub const DISPATCH_GROUPS: u32 = 1 << 15;
const COUNT_WORDS: usize = 1 + DISPATCH_WORDS;
const FLAG_ALIGNMENT: usize = 64;

#[derive(Clone)]
pub struct Counts {
    pub words: CubeTensor,
}

impl Counts {
    pub fn new(device: &Device, streams: usize) -> Self {
        Self {
            words: device.tensor(&vec![0; streams.max(1) * COUNT_WORDS]),
        }
    }

    pub fn count_word(stream: usize) -> usize {
        stream * COUNT_WORDS
    }

    pub fn dispatch_word(stream: usize) -> usize {
        Self::count_word(stream) + 1
    }
}

#[derive(Clone)]
pub struct StreamStore {
    pub label: std::sync::Arc<str>,
    pub words: CubeTensor,
    pub capacity: usize,
    pub slot: usize,
    pub record_words: usize,
    pub base: usize,
}

impl StreamStore {
    pub fn raw_words(record_words: usize, capacity: usize) -> usize {
        Self::flag_words(capacity) + record_words * capacity
    }

    fn flag_words(capacity: usize) -> usize {
        capacity.next_multiple_of(FLAG_ALIGNMENT)
    }

    pub fn new<R: Record>(device: &Device, label: &str, capacity: usize, slot: usize) -> Self {
        Self::over(
            device.empty(Self::raw_words(R::WORDS, capacity)),
            label,
            R::WORDS,
            capacity,
            slot,
        )
    }

    pub fn over(
        words: CubeTensor,
        label: &str,
        record_words: usize,
        capacity: usize,
        slot: usize,
    ) -> Self {
        Self {
            label: label.into(),
            words: word_slice(&words, 0, Self::raw_words(record_words, capacity)),
            capacity,
            slot,
            record_words,
            base: 0,
        }
    }

    pub fn clear_flags(&self, device: &Device) {
        device.clear(&word_slice(&self.words, 0, self.capacity));
    }

    pub fn flags(&self) -> CubeTensor {
        word_slice(&self.words, 0, self.capacity)
    }

    pub fn records(&self) -> CubeTensor {
        word_slice(
            &self.words,
            Self::flag_words(self.capacity),
            self.record_words * self.capacity,
        )
    }

    pub fn emit_argument(&self) -> BoundArgument {
        self.argument(&self.words)
    }

    pub fn read_argument(&self) -> BoundArgument {
        self.argument(&self.records())
    }

    fn argument(&self, words: &CubeTensor) -> BoundArgument {
        BoundArgument::new::<StreamInput>(
            &self.label,
            StreamInputLaunch {
                words: words.buffer_arg(),
                capacity: self.capacity as u32,
                flags: Self::flag_words(self.capacity) as u32,
                count_word: Counts::count_word(self.slot) as u32,
                base: self.base as u32,
            },
        )
    }

    pub fn download<R: Record>(&self, device: &Device, counts: &Counts) -> Result<Vec<R::Host>> {
        let count = device.read_range(&counts.words, Counts::count_word(self.slot), 1)?[0] as usize;
        let words = device.read(&self.records())?;
        Ok((0..count)
            .map(|row| R::decode(&words, self.capacity, row))
            .collect())
    }
}
