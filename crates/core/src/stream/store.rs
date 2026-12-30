use super::{Record, StreamInput, StreamInputLaunch, Strip};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    gpu::tensor::word_slice,
    parallel::columns::{WordPatch, patch_words},
    storage::tiles::Words,
    system,
    system::{AsBufferArg, Config, DISPATCH_WORDS, InstanceArgument, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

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
            words: device.tensor(&vec![0; Self::width(streams)]),
        }
    }

    pub const fn width(streams: usize) -> usize {
        match streams {
            0 => COUNT_WORDS,
            _ => streams * COUNT_WORDS,
        }
    }

    pub fn unset_strip(device: &Device, streams: usize, count: usize) -> Strip {
        Strip::new(device, std::iter::repeat_n(Self::width(streams), count))
    }

    pub fn part(strip: &Strip, part: usize) -> Self {
        Self {
            words: strip.part(part),
        }
    }

    pub fn strip(
        device: &Device,
        streams: usize,
        holdings: impl IntoIterator<Item = usize>,
    ) -> Vec<Self> {
        let width = Self::width(streams);
        let words = holdings
            .into_iter()
            .flat_map(|count| std::iter::repeat_n(count as u32, width))
            .collect::<Vec<_>>();
        Strip::holding(device, &words, width)
            .parts()
            .into_iter()
            .map(|words| Self { words })
            .collect()
    }

    pub fn holding(device: &Device, stream: &StreamStore, count: usize) -> Self {
        Self {
            words: device.tensor(&vec![count as u32; Self::width(stream.slot + 1)]),
        }
    }

    pub fn unset(device: &Device, streams: usize) -> Self {
        Self {
            words: device.empty(Self::width(streams)),
        }
    }

    pub fn full(device: &Device, stream: &StreamStore) -> Self {
        Self::holding(device, stream, stream.capacity)
    }

    pub fn count_word(stream: usize) -> usize {
        stream * COUNT_WORDS
    }

    pub fn dispatch_word(stream: usize) -> usize {
        Self::count_word(stream) + 1
    }

    pub fn note(&self, device: &Device, stream: usize, log: &CubeTensor, at: usize) {
        dispatch(
            device,
            note_count,
            Tiling::items(1),
            NoteInputLaunch {
                counts: self.words.buffer_arg(),
                log: log.buffer_arg(),
                count_word: Self::count_word(stream) as u32,
                at: at as u32,
            },
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct NoteInput {
    counts: Words,
    log: Words,
    count_word: u32,
    at: u32,
}

#[system(threads)]
fn note_count(input: Config<NoteInput>, members: Members) {
    let mut input = input.value;
    if members.item == 0 {
        input.log.set(input.at, input.counts.get(input.count_word));
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placed<H> {
    pub row: u32,
    pub record: H,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Layout {
    Columns,
    Packed { width: u32 },
    Interleaved { record_words: u32 },
}

#[derive(Clone)]
pub struct StreamStore {
    pub label: std::sync::Arc<str>,
    pub words: CubeTensor,
    pub capacity: usize,
    pub slot: usize,
    pub record_words: usize,
    pub base: usize,
    pub(crate) layout: Layout,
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

    pub fn vacant<R: Record>(device: &Device) -> Self {
        Self::sized(device, std::any::type_name::<R>(), R::WORDS, 0)
    }

    pub fn placed<R: Record>(
        device: &Device,
        capacity: usize,
        records: &[Placed<R::Host>],
    ) -> Self {
        let store = Self::new::<R>(device, std::any::type_name::<R>(), capacity, 0);
        store.clear_flags(device);
        let patches = records
            .iter()
            .flat_map(|placed| store.record_patches::<R>(placed))
            .collect::<Vec<_>>();
        patch_words(device, &store.words, &patches);
        store
    }

    fn record_patches<R: Record>(&self, placed: &Placed<R::Host>) -> Vec<WordPatch> {
        let words = R::encode(&[placed.record], 1);
        R::fields()
            .iter()
            .flat_map(|field| {
                let first = self.records_start()
                    + field.start as usize * self.capacity
                    + (placed.row * field.words) as usize;
                words[field.start as usize..]
                    .iter()
                    .take(field.words as usize)
                    .enumerate()
                    .map(move |(word, &value)| WordPatch {
                        at: (first + word) as u32,
                        value,
                    })
            })
            .chain([WordPatch {
                at: placed.row,
                value: 1,
            }])
            .collect()
    }

    pub(crate) fn sized(
        device: &Device,
        label: &str,
        record_words: usize,
        capacity: usize,
    ) -> Self {
        match capacity {
            0 => Self {
                label: label.into(),
                words: device.tensor(&[0; FLAG_ALIGNMENT]),
                capacity,
                slot: 0,
                record_words,
                base: 0,
                layout: Layout::Columns,
            },
            rows => Self::over(
                device.empty(Self::raw_words(record_words, rows)),
                label,
                record_words,
                rows,
                0,
            ),
        }
    }

    pub fn strip<R: Record>(
        device: &Device,
        label: &str,
        capacities: impl IntoIterator<Item = usize>,
        slot: usize,
    ) -> Vec<Self> {
        Self::strip_of(device, label, R::WORDS, capacities, slot)
    }

    pub fn strip_of(
        device: &Device,
        label: &str,
        record_words: usize,
        capacities: impl IntoIterator<Item = usize>,
        slot: usize,
    ) -> Vec<Self> {
        let capacities = capacities.into_iter().collect::<Vec<_>>();
        let strip = Strip::new(
            device,
            capacities
                .iter()
                .map(|&capacity| Self::raw_words(record_words, capacity)),
        );
        capacities
            .iter()
            .zip(strip.parts())
            .map(|(&capacity, words)| Self::over(words, label, record_words, capacity, slot))
            .collect()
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
            layout: Layout::Columns,
        }
    }

    pub(crate) fn interleaved(self) -> Self {
        Self {
            layout: Layout::Interleaved {
                record_words: self.record_words as u32,
            },
            ..self
        }
    }

    pub fn clear_flags(&self, device: &Device) {
        device.clear(&self.flags());
    }

    pub fn flags(&self) -> CubeTensor {
        word_slice(&self.words, 0, self.capacity)
    }

    pub fn records_start(&self) -> usize {
        Self::flag_words(self.capacity)
    }

    pub fn records(&self) -> CubeTensor {
        word_slice(
            &self.words,
            self.records_start(),
            self.record_words * self.capacity,
        )
    }

    pub fn emit_argument(&self) -> InstanceArgument {
        self.argument(&self.words)
    }

    pub fn read_argument(&self) -> InstanceArgument {
        self.argument(&self.records())
    }

    fn argument(&self, words: &CubeTensor) -> InstanceArgument {
        InstanceArgument::of::<StreamInput>(
            &self.label,
            StreamInputLaunch {
                words: words.buffer_arg(),
                capacity: self.capacity as u32,
                flags: self.records_start() as u32,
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
