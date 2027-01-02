use crate::GpuBuffer;
use crate::{
    Device,
    gpu::device::WordRange,
    parallel::prefix_sum,
    storage::{tiles::Words, words::ceildiv},
    system,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use bad_econ_compute::kernel::prelude::*;
use std::ops::Range;

const MASK_WORDS: usize = 4;
const HEAD_WORDS: usize = MASK_WORDS + 1;
const BLOCK_WORDS: usize = MASK_WORDS * u32::BITS as usize;
const SPARE_SHARE: usize = 8;

pub struct PackedBuffer {
    places: GpuBuffer,
    packed: GpuBuffer,
    words: usize,
}

pub struct Packing {
    buffer: PackedBuffer,
    used: GpuBuffer,
}

fn capacity(tensor: &GpuBuffer) -> usize {
    tensor.meta.num_elements()
}

impl Packing {
    pub fn of(device: &Device, source: &GpuBuffer, held: Option<PackedBuffer>) -> Self {
        let words = capacity(source);
        let blocks = words.div_ceil(BLOCK_WORDS);
        let (places, packed) = held.map(|held| (held.places, held.packed)).unzip();
        let places = places
            .filter(|places| capacity(places) == blocks)
            .unwrap_or_else(|| device.empty(blocks));
        let packed = packed.unwrap_or_else(|| device.empty(BLOCK_WORDS));
        Self::into_room(
            device,
            source,
            PackedBuffer {
                places,
                packed,
                words,
            },
        )
    }

    fn into_room(device: &Device, source: &GpuBuffer, buffer: PackedBuffer) -> Self {
        let used = device.tensor(&[0]);
        let blocks = capacity(&buffer.places);
        dispatch(
            device,
            pack_blocks,
            Tiling::items(blocks),
            PackInputLaunch {
                source: source.buffer_arg(),
                places: buffer.places.buffer_arg(),
                packed: buffer.packed.buffer_arg(),
                used: used.buffer_arg(),
                blocks: blocks as u32,
            },
        );
        Self { buffer, used }
    }

    pub fn total(&self) -> WordRange<'_> {
        WordRange {
            tensor: &self.used,
            start: 0,
            words: 1,
        }
    }

    pub fn settled(self, device: &Device, source: &GpuBuffer, total: usize) -> PackedBuffer {
        let roomy = (total + total / SPARE_SHARE)
            .next_multiple_of(BLOCK_WORDS)
            .max(BLOCK_WORDS);
        match (total..=2 * roomy).contains(&capacity(&self.buffer.packed)) {
            true => self.buffer,
            false => {
                let PackedBuffer { places, words, .. } = self.buffer;
                let packed = device.empty(roomy);
                let buffer = PackedBuffer {
                    places,
                    packed,
                    words,
                };
                Self::into_room(device, source, buffer).buffer
            }
        }
    }
}

impl PackedBuffer {
    pub fn words(&self) -> usize {
        self.words
    }

    pub fn held_words(&self) -> usize {
        capacity(&self.places) + capacity(&self.packed)
    }

    pub fn unpack(&self, device: &Device, words: Range<usize>, target: &GpuBuffer) {
        let first = words.start / BLOCK_WORDS;
        let blocks = words.end.div_ceil(BLOCK_WORDS) - first;
        dispatch(
            device,
            unpack_blocks,
            Tiling::items(blocks),
            UnpackInputLaunch {
                places: self.places.buffer_arg(),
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

#[derive(KernelType, KernelArgs)]
struct PackInput {
    source: Words,
    places: Words,
    packed: Words,
    used: Box<[Atomic<u32>]>,
    blocks: u32,
}

#[derive(KernelType, KernelArgs)]
struct UnpackInput {
    places: Words,
    packed: Words,
    target: Words,
    first: u32,
    blocks: u32,
    skipped: u32,
    words: u32,
}

#[derive(KernelType)]
struct Bale {
    mask: Array<u32>,
    held: u32,
    width: u32,
}

#[device_fn]
impl Bale {
    fn of(source: &Words, block: u32) -> Bale {
        let first = block * comptime!(BLOCK_WORDS as u32);
        let mut mask = Array::<u32>::new(MASK_WORDS);
        let mut bits = 0u32;
        let mut held = 0u32;
        for part in 0..comptime!(MASK_WORDS as u32) {
            let mut filled = 0u32;
            for bit in 0..comptime!(u32::BITS) {
                let value = source.get(first + part * comptime!(u32::BITS) + bit);
                bits |= value;
                filled |= u32::cast_from(value != 0) << bit;
            }
            held += filled.count_ones();
            mask[part as usize] = filled;
        }
        Bale {
            mask,
            held,
            width: comptime!(u32::BITS) - bits.leading_zeros(),
        }
    }

    fn words(&self) -> u32 {
        let values = ceildiv(self.held * self.width, comptime!(u32::BITS));
        select(self.held > 0, comptime!(HEAD_WORDS as u32) + values, 0u32)
    }

    fn store(&self, source: &Words, block: u32, packed: &mut Words, start: u32) {
        #[unroll]
        for part in 0..comptime!(MASK_WORDS as u32) {
            packed.set(start + part, self.mask[part as usize]);
        }
        packed.set(start + comptime!(MASK_WORDS as u32), self.width);
        let first = block * comptime!(BLOCK_WORDS as u32);
        let mut place = start + comptime!(HEAD_WORDS as u32);
        let mut pending = 0u64;
        let mut bits = 0u32;
        for at in 0..comptime!(BLOCK_WORDS as u32) {
            let value = source.get(first + at);
            if value != 0 {
                pending |= u64::cast_from(value) << u64::cast_from(bits);
                bits += self.width;
                if bits >= comptime!(u32::BITS) {
                    packed.set(place, u32::cast_from(pending));
                    place += 1;
                    pending >>= 32u64;
                    bits -= comptime!(u32::BITS);
                }
            }
        }
        if bits > 0 {
            packed.set(place, u32::cast_from(pending));
        }
    }
}

#[system(threads)]
fn pack_blocks(input: Config<PackInput>, members: Members) {
    let mut input = input.value;
    let block = members.item;
    let present = block < input.blocks;
    let bale = Bale::of(&input.source, select(present, block, 0u32));
    let words = select(present, bale.words(), 0u32);
    let claimed = prefix_sum::<u32>(words, &members);
    let mut start = Shared::<[u32]>::new_slice(1usize);
    if members.unit == 0 {
        start[0] = input.used[0].fetch_add(claimed.total);
    }
    sync_group();
    let start = start[0] + claimed.inclusive - words;
    if present {
        input.places.set(block, select(words > 0, start + 1, 0u32));
        if words > 0 {
            bale.store(&input.source, block, &mut input.packed, start);
        }
    }
}

#[system(threads)]
fn unpack_blocks(input: Config<UnpackInput>, members: Members) {
    let mut input = input.value;
    if members.item < input.blocks {
        let place = input.places.get(input.first + members.item);
        let filled = place != 0;
        let start = max(place, 1u32) - 1;
        let width = input.packed.get(start + comptime!(MASK_WORDS as u32));
        let mut place = start + comptime!(HEAD_WORDS as u32);
        let mut pending = 0u64;
        let mut bits = 0u32;
        for part in 0..comptime!(MASK_WORDS as u32) {
            let mut mask = 0u32;
            if filled {
                mask = input.packed.get(start + part);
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
        let packing = Packing::of(device, &source, held);
        let total = device.read_batch([packing.total()])?[0][0] as usize;
        Ok(packing.settled(device, &source, total))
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
        assert!(held < words / 11, "{held}");
        Ok(())
    }
}
