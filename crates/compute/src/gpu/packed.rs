use crate::{
    Device,
    gpu::device::WordRange,
    parallel::{ScanHierarchy, scan},
    storage::{tiles::Words, words::ceildiv},
    system,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::ops::Range;

const MASK_WORDS: usize = 4;
const BLOCK_WORDS: usize = MASK_WORDS * u32::BITS as usize;
const SPARE_SHARE: usize = 8;

pub struct PackedBuffer {
    ends: CubeTensor,
    packed: CubeTensor,
    words: usize,
}

pub struct Measured {
    ends: CubeTensor,
    held: Option<CubeTensor>,
    words: usize,
}

fn capacity(tensor: &CubeTensor) -> usize {
    tensor.meta.num_elements()
}

impl Measured {
    pub fn of(device: &Device, source: &CubeTensor, held: Option<PackedBuffer>) -> Self {
        let words = capacity(source);
        let blocks = words.div_ceil(BLOCK_WORDS);
        let room = ScanHierarchy::new(0, blocks, device.workgroup(), 1).end;
        let (ends, held) = held.map(|held| (held.ends, held.packed)).unzip();
        let ends = ends
            .filter(|ends| capacity(ends) == room)
            .unwrap_or_else(|| device.state_buffer(room));
        dispatch(
            device,
            measure_blocks,
            Tiling::items(blocks),
            MeasureInputLaunch {
                source: source.buffer_arg(),
                ends: ends.buffer_arg(),
                blocks: blocks as u32,
            },
        );
        scan(device, &ends, 0, blocks);
        Self { ends, held, words }
    }

    pub fn total(&self) -> WordRange<'_> {
        WordRange {
            tensor: &self.ends,
            start: self.words.div_ceil(BLOCK_WORDS) - 1,
            words: 1,
        }
    }

    pub fn pack(self, device: &Device, source: &CubeTensor, total: usize) -> PackedBuffer {
        let roomy = (total + total / SPARE_SHARE).next_multiple_of(BLOCK_WORDS);
        let fitting = total.max(1)..=2 * roomy.max(BLOCK_WORDS);
        let Self { ends, held, words } = self;
        let held = held.filter(|held| fitting.contains(&capacity(held)));
        let packed = held.unwrap_or_else(|| device.state_buffer(roomy.max(BLOCK_WORDS)));
        let blocks = words.div_ceil(BLOCK_WORDS);
        dispatch(
            device,
            pack_blocks,
            Tiling::items(blocks),
            PackInputLaunch {
                source: source.buffer_arg(),
                ends: ends.buffer_arg(),
                packed: packed.buffer_arg(),
                blocks: blocks as u32,
            },
        );
        PackedBuffer {
            ends,
            packed,
            words,
        }
    }
}

impl PackedBuffer {
    pub fn words(&self) -> usize {
        self.words
    }

    pub fn held_words(&self) -> usize {
        capacity(&self.ends) + capacity(&self.packed)
    }

    pub fn unpack(&self, device: &Device, words: Range<usize>, target: &CubeTensor) {
        let first = words.start / BLOCK_WORDS;
        let blocks = words.end.div_ceil(BLOCK_WORDS) - first;
        dispatch(
            device,
            unpack_blocks,
            Tiling::items(blocks),
            UnpackInputLaunch {
                ends: self.ends.buffer_arg(),
                packed: self.packed.buffer_arg(),
                target: target.buffer_arg(),
                first: first as u32,
                blocks: blocks as u32,
                skipped: (words.start % BLOCK_WORDS) as u32,
                words: words.len() as u32,
            },
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct MeasureInput {
    source: Words,
    ends: Words,
    blocks: u32,
}

#[derive(CubeType, CubeLaunch)]
struct PackInput {
    source: Words,
    ends: Words,
    packed: Words,
    blocks: u32,
}

#[derive(CubeType, CubeLaunch)]
struct UnpackInput {
    ends: Words,
    packed: Words,
    target: Words,
    first: u32,
    blocks: u32,
    skipped: u32,
    words: u32,
}

#[derive(CubeType, Clone, Copy)]
struct Bale {
    first: u32,
    words: u32,
}

#[cube]
impl Bale {
    fn of(ends: &Words, block: u32) -> Bale {
        let mut first = 0u32;
        if block > 0 {
            first = ends.get(block - 1);
        }
        Bale {
            first,
            words: ends.get(block) - first,
        }
    }

    fn values(&self) -> u32 {
        self.first + comptime!(MASK_WORDS as u32)
    }

    fn width(&self, held: u32) -> u32 {
        let room = (self.words - comptime!(MASK_WORDS as u32)) * comptime!(u32::BITS);
        min(room / max(held, 1u32), comptime!(u32::BITS))
    }
}

#[system(threads)]
fn measure_blocks(input: Config<MeasureInput>, members: Members) {
    let mut input = input.value;
    let block = members.item;
    if block < input.blocks {
        let first = block * comptime!(BLOCK_WORDS as u32);
        let mut bits = 0u32;
        let mut held = 0u32;
        for at in 0..comptime!(BLOCK_WORDS as u32) {
            let value = input.source.get(first + at);
            bits |= value;
            held += u32::cast_from(value != 0);
        }
        let width = comptime!(u32::BITS) - bits.leading_zeros();
        let words = comptime!(MASK_WORDS as u32) + ceildiv(held * width, comptime!(u32::BITS));
        input.ends.set(block, select(held > 0, words, 0u32));
    }
}

#[system(threads)]
fn pack_blocks(input: Config<PackInput>, members: Members) {
    let mut input = input.value;
    let block = members.item;
    if block < input.blocks {
        let bale = Bale::of(&input.ends, block);
        if bale.words > 0 {
            let first = block * comptime!(BLOCK_WORDS as u32);
            let mut held = 0u32;
            for part in 0..comptime!(MASK_WORDS as u32) {
                let mut mask = 0u32;
                for bit in 0..comptime!(u32::BITS) {
                    let value = input.source.get(first + part * comptime!(u32::BITS) + bit);
                    mask |= u32::cast_from(value != 0) << bit;
                }
                held += mask.count_ones();
                input.packed.set(bale.first + part, mask);
            }
            let width = bale.width(held);
            let mut place = bale.values();
            let mut pending = 0u64;
            let mut bits = 0u32;
            for at in 0..comptime!(BLOCK_WORDS as u32) {
                let value = input.source.get(first + at);
                if value != 0 {
                    pending |= u64::cast_from(value) << u64::cast_from(bits);
                    bits += width;
                    if bits >= comptime!(u32::BITS) {
                        input.packed.set(place, u32::cast_from(pending));
                        place += 1;
                        pending >>= 32u64;
                        bits -= comptime!(u32::BITS);
                    }
                }
            }
            if bits > 0 {
                input.packed.set(place, u32::cast_from(pending));
            }
        }
    }
}

#[system(threads)]
fn unpack_blocks(input: Config<UnpackInput>, members: Members) {
    let mut input = input.value;
    if members.item < input.blocks {
        let bale = Bale::of(&input.ends, input.first + members.item);
        let mut held = 0u32;
        if bale.words > 0 {
            for part in 0..comptime!(MASK_WORDS as u32) {
                held += input.packed.get(bale.first + part).count_ones();
            }
        }
        let width = bale.width(held);
        let mut place = bale.values();
        let mut pending = 0u64;
        let mut bits = 0u32;
        for part in 0..comptime!(MASK_WORDS as u32) {
            let mut mask = 0u32;
            if held > 0 {
                mask = input.packed.get(bale.first + part);
            }
            for bit in 0..comptime!(u32::BITS) {
                let mut value = 0u32;
                if (mask >> bit) & 1 == 1 {
                    if bits < width {
                        let next = u64::cast_from(input.packed.get(place));
                        pending |= next << u64::cast_from(bits);
                        place += 1;
                        bits += comptime!(u32::BITS);
                    }
                    let kept =
                        u32::new(comptime!(i64::from(u32::MAX))) >> (comptime!(u32::BITS) - width);
                    value = u32::cast_from(pending) & kept;
                    pending >>= u64::cast_from(width);
                    bits -= width;
                }
                let at = members.item * comptime!(BLOCK_WORDS as u32)
                    + part * comptime!(u32::BITS)
                    + bit;
                if at >= input.skipped && at - input.skipped < input.words {
                    input.target.set(at - input.skipped, value);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;

    fn packed(device: &Device, values: &[u32], held: Option<PackedBuffer>) -> Result<PackedBuffer> {
        let source = device.tensor(values);
        let measured = Measured::of(device, &source, held);
        let total = device.read_batch([measured.total()])?[0][0] as usize;
        Ok(measured.pack(device, &source, total))
    }

    fn unpacked(device: &Device, packed: &PackedBuffer, words: Range<usize>) -> Result<Vec<u32>> {
        let target = device.tensor(&vec![u32::MAX; words.len()]);
        packed.unpack(device, words, &target);
        device.read(&target)
    }

    fn noise(index: usize) -> u32 {
        let mixed = (index as u32 ^ 0x9e37_79b9).wrapping_mul(2_654_435_761);
        (mixed ^ (mixed >> 15)).wrapping_mul(2_246_822_519)
    }

    #[test]
    fn packed_words_come_back_as_they_were_on_gpu() -> Result<()> {
        for workgroup in [32, 256] {
            let device = crate::testing::device(workgroup)?;
            for count in [1usize, 127, 128, 129, 4_096, 70_001] {
                let of_width = |index: usize| match index / BLOCK_WORDS % 40 {
                    width @ 1..=32 => noise(index) >> (32 - width),
                    _ => 0,
                };
                let filled = (0..count).map(of_width).collect::<Vec<_>>();
                let thinned = (0..count)
                    .map(|index| match noise(index + 7) % (1 + index as u32 / 900) {
                        0 => of_width(index),
                        _ => 0,
                    })
                    .collect::<Vec<_>>();
                let states = [vec![0; count], filled, thinned, vec![u32::MAX; count]];
                states
                    .iter()
                    .chain(&states)
                    .try_fold(None, |held, values| {
                        let packed = packed(&device, values, held)?;
                        assert!(unpacked(&device, &packed, 0..count)? == *values);
                        let part = count / 3..count - count / 5;
                        assert!(unpacked(&device, &packed, part.clone())? == values[part]);
                        anyhow::Ok(Some(packed))
                    })?;
            }
        }
        Ok(())
    }

    #[test]
    fn small_and_rare_values_take_little_room_on_gpu() -> Result<()> {
        let device = crate::testing::device(64)?;
        let words = 1 << 20;
        let values = (0..words)
            .map(|index| match index % 10 {
                0 => noise(index) % 256,
                _ => 0,
            })
            .collect::<Vec<_>>();
        let held = packed(&device, &values, None)?.held_words();
        assert!(held < words / 12, "{held}");
        Ok(())
    }
}
