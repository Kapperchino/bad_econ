use super::{ScanHierarchy, scan};
use crate::GpuBuffer;
use crate::{
    Device,
    storage::{
        layout::{TICK_WORDS, decode},
        tiles::Words,
    },
    system,
    system::{AsBufferArg, Config, Members, Tiling, dispatch, word_count},
};
use anyhow::Result;
use bad_econ_compute::kernel::prelude::*;
use std::hint::black_box;

const STRIP: usize = 32;
const PACKED_STRIP: usize = STRIP + 1;
const PACKED_MIN_TICKS: usize = 16_384;
const STRIPS_PER_EXPECTED: usize = 8;
const PAGE_TICKS: usize = 512;

#[derive(KernelType, KernelArgs, crate::system::shader::ShaderInput)]
struct StripInput {
    ticks: Words,
    places: Words,
    packed: Words,
    strips: u32,
}

#[crate::calculation]
#[shader]
impl StripInput {
    fn word(&self, strip: u32, at: u32) -> u32 {
        let ticks = strip / comptime!(TICK_WORDS as u32) * comptime!(STRIP as u32) + at;
        let half = strip % comptime!(TICK_WORDS as u32);
        self.ticks.get(ticks * comptime!(TICK_WORDS as u32) + half)
    }
}

#[system(threads)]
#[shader]
fn find_strips(input: Config<StripInput>, members: Members) {
    let mut input = input.value;
    let strip = members.item;
    if strip < input.strips {
        let mut held = 0u32;
        for at in 0..comptime!(STRIP as u32) {
            held |= input.word(strip, at);
        }
        input.places.set(strip, (held != 0) as u32);
    }
}

#[system(threads)]
#[shader]
fn pack_strips(input: Config<StripInput>, members: Members) {
    let mut input = input.value;
    let strip = members.item;
    if strip < input.strips {
        let through = input.places.get(strip);
        let place = select(strip > 0, input.places.get(max(strip, 1) - 1), 0u32);
        if strip == 0 {
            input.packed.set(0u32, input.places.get(input.strips - 1));
        }
        if through > place {
            let first = 1 + place * comptime!(PACKED_STRIP as u32);
            input.packed.set(first, strip);
            for at in 0..comptime!(STRIP as u32) {
                input.packed.set(first + 1 + at, input.word(strip, at));
            }
        }
    }
}

struct PackedStrips {
    words: GpuBuffer,
    strips: usize,
}

impl PackedStrips {
    fn read(&self, device: &Device) -> Result<Vec<u32>> {
        device.read_counted(&self.words, PACKED_STRIP, self.strips / STRIPS_PER_EXPECTED)
    }
}

fn pack(device: &Device, ticks: &GpuBuffer) -> PackedStrips {
    let strips = word_count(ticks).div_ceil(STRIP * TICK_WORDS) * TICK_WORDS;
    let places = device.empty(ScanHierarchy::new(0, strips, device.workgroup(), 1).end);
    let packed = device.empty(1 + strips * PACKED_STRIP);
    let input = || StripInputLaunch {
        ticks: ticks.buffer_arg(),
        places: places.buffer_arg(),
        packed: packed.buffer_arg(),
        strips: strips as u32,
    };
    dispatch(device, find_strips, Tiling::items(strips), input());
    scan(device, &places, 0, strips);
    dispatch(device, pack_strips, Tiling::items(strips), input());
    PackedStrips {
        words: packed,
        strips,
    }
}

struct HeldStrip<'a> {
    chunk: usize,
    shift: u32,
    words: &'a [u32],
}

impl<'a> HeldStrip<'a> {
    fn of(packed: &'a [u32]) -> Self {
        let strip = packed[0] as usize;
        Self {
            chunk: strip / TICK_WORDS,
            shift: (strip % TICK_WORDS) as u32 * u32::BITS,
            words: &packed[1..],
        }
    }

    fn lay(&self, values: &mut [u64]) {
        values
            .iter_mut()
            .zip(self.words)
            .for_each(|(value, &word)| *value |= u64::from(word) << self.shift);
    }
}

enum HeldTicks {
    Strips(Vec<u32>),
    Whole(Vec<u64>),
}

enum Awaited {
    Nothing,
    Strips(PackedStrips),
    Whole(GpuBuffer),
}

pub fn resident_zeros(count: usize) -> Vec<u64> {
    let mut zeros = vec![0; count];
    zeros
        .chunks_mut(PAGE_TICKS)
        .for_each(|page| page[0] = black_box(0));
    zeros
}

pub struct AwaitedTicks {
    count: usize,
    awaited: Awaited,
}

impl AwaitedTicks {
    pub fn nothing() -> Self {
        Self {
            count: 0,
            awaited: Awaited::Nothing,
        }
    }

    pub fn of(device: &Device, ticks: &GpuBuffer) -> Self {
        let count = word_count(ticks) / TICK_WORDS;
        Self {
            count,
            awaited: match count {
                PACKED_MIN_TICKS.. => Awaited::Strips(pack(device, ticks)),
                _ => Awaited::Whole(ticks.clone()),
            },
        }
    }

    pub fn read(self, device: &Device) -> Result<SparseTicks> {
        Ok(SparseTicks {
            count: self.count,
            held: match self.awaited {
                Awaited::Nothing => HeldTicks::Whole(Vec::new()),
                Awaited::Strips(strips) => HeldTicks::Strips(strips.read(device)?),
                Awaited::Whole(ticks) => HeldTicks::Whole(decode(&device.read(&ticks)?)),
            },
        })
    }
}

pub struct SparseTicks {
    count: usize,
    held: HeldTicks,
}

impl SparseTicks {
    pub fn values(&self) -> Vec<u64> {
        let mut values = vec![0; self.count];
        self.lay(&mut values);
        values
    }

    pub fn lay(&self, values: &mut [u64]) {
        match &self.held {
            HeldTicks::Whole(held) => values[..self.count].copy_from_slice(held),
            HeldTicks::Strips(words) => words
                .chunks_exact(PACKED_STRIP)
                .map(HeldStrip::of)
                .for_each(|strip| strip.lay(&mut values[strip.chunk * STRIP..self.count])),
        }
    }

    pub fn changed(&self, after: &[u64]) -> Vec<usize> {
        let differing = |chunk: usize, before: &[u64], after: &[u64]| {
            before
                .iter()
                .zip(after)
                .enumerate()
                .filter(|(_, (before, after))| before != after)
                .map(|(at, _)| chunk * STRIP + at)
                .collect::<Vec<_>>()
        };
        let chunks = after.chunks(STRIP).enumerate();
        match &self.held {
            HeldTicks::Whole(before) => chunks
                .zip(before.chunks(STRIP))
                .filter(|((_, after), before)| before != after)
                .flat_map(|((chunk, after), before)| differing(chunk, before, after))
                .collect(),
            HeldTicks::Strips(words) => {
                let mut strips = words
                    .chunks_exact(PACKED_STRIP)
                    .map(HeldStrip::of)
                    .peekable();
                chunks
                    .flat_map(|(chunk, after)| {
                        let held = strips.peek().is_some_and(|strip| strip.chunk == chunk);
                        let empty = after.iter().fold(0, |all, value| all | value) == 0;
                        match held || !empty {
                            true => {
                                let mut before = [0; STRIP];
                                while let Some(strip) = strips.next_if(|strip| strip.chunk == chunk)
                                {
                                    strip.lay(&mut before);
                                }
                                differing(chunk, &before, after)
                            }
                            false => Vec::new(),
                        }
                    })
                    .collect()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn sparse_ticks_read_back_whole_from_their_occupied_strips_on_gpu() -> Result<()> {
        let device = crate::testing::device(64)?.metered();
        for count in [1usize, 31, 33, 4097] {
            for spacing in [1usize, 7, 701] {
                let values = (0..count as u64)
                    .map(|at| match at as usize % spacing {
                        0 => (at + 1) << (at % 40),
                        _ => 0,
                    })
                    .collect::<Vec<_>>();
                let ticks = device.tensor(bytemuck::cast_slice(&values));
                let strips = SparseTicks {
                    count,
                    held: HeldTicks::Strips(pack(&device, &ticks).read(&device)?),
                };
                let whole = SparseTicks {
                    count,
                    held: HeldTicks::Whole(values.clone()),
                };
                let places = [0, count / 2, count - 1]
                    .into_iter()
                    .collect::<BTreeSet<_>>();
                let mut after = values.clone();
                places.iter().for_each(|&place| after[place] ^= 1 << 35 | 1);
                [
                    strips,
                    whole,
                    AwaitedTicks::of(&device, &ticks).read(&device)?,
                ]
                .iter()
                .for_each(|held| {
                    assert_eq!(held.values(), values, "{count} by {spacing}");
                    assert!(held.changed(&values).is_empty());
                    assert!(held.changed(&after).into_iter().eq(places.iter().copied()));
                });
            }
        }
        let mut values = vec![0u64; PACKED_MIN_TICKS];
        values[40] = 11;
        values[41] = 1 << 40;
        values[PACKED_MIN_TICKS - 1] = 9;
        let ticks = device.tensor(bytemuck::cast_slice(&values));
        let before = device.readbacks.bytes();
        assert_eq!(
            AwaitedTicks::of(&device, &ticks).read(&device)?.values(),
            values
        );
        assert!(device.readbacks.bytes() - before < (PACKED_MIN_TICKS * 4) as u64);
        Ok(())
    }
}
