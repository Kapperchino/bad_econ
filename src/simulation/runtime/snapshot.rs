use crate::simulation::{
    Device,
    capabilities::{PlaneOps, Platform, SIMDGROUP_WIDTH},
    gpu::tensor::{copy_contiguous, word_slice},
    storage::tiles::{CellMut, Words},
    system::{Kernel, Partitioning, System, Tiling},
};
use anyhow::Result;
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use cubecl::tile::{Dimension, TileTensor};

const WORD: Dimension = Dimension(2);
const BLOCK: Dimension = Dimension(3);
const LANE: Dimension = Dimension(4);
const SNAPSHOT_LANES: u32 = 32;
const LINE_WORDS: u32 = 4;
pub(in crate::simulation) const SNAPSHOT_PARTS: usize = 4;
pub(in crate::simulation) const SNAPSHOT_BLOCK_WORDS: usize =
    SNAPSHOT_PARTS * SNAPSHOT_LANES as usize * LINE_WORDS as usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::simulation) enum RingMaskState {
    Empty,
    Unknown,
}

pub(in crate::simulation) fn reset_ring_mask(
    device: &Device,
    mask: &CubeTensor,
    state: RingMaskState,
) {
    let blocks = mask.meta.num_elements();
    RingMaskReset::launch_tiled(
        device,
        Tiling::over(BLOCK, blocks, device.workgroup),
        |binder| RingMaskTilesLaunch {
            mask: binder.bind(mask, &[BLOCK], &[blocks]),
            count: blocks as u32,
            state,
        },
    );
}

#[derive(CubeType, CubeLaunch)]
struct RingMaskTiles {
    mask: TileTensor<'static>,
    count: u32,
    #[cube(comptime)]
    state: RingMaskState,
}

struct RingMaskReset;

#[cube]
impl Kernel for RingMaskReset {
    type Input = RingMaskTiles;

    fn execute(mut input: RingMaskTiles, space: &Partitioning) {
        let mask = input.mask.tile_mut(space);
        for group in space {
            for unit in &group {
                if (unit.origin(BLOCK) as u32) < input.count {
                    CellMut::of(mask.at(&unit)).set(comptime!(match input.state {
                        RingMaskState::Empty => 0u32,
                        RingMaskState::Unknown => 1u32,
                    }));
                }
            }
        }
    }
}

#[derive(Clone, Default)]
pub(in crate::simulation) struct AuditedBuffer {
    segments: Vec<CubeTensor>,
    capacity: usize,
}

struct SnapshotSegment {
    offset: usize,
    live: CubeTensor,
    audited: CubeTensor,
}

impl AuditedBuffer {
    pub(in crate::simulation) fn additional_words(&self, words: usize) -> usize {
        words
            .saturating_sub(self.capacity)
            .next_multiple_of(SNAPSHOT_BLOCK_WORDS)
    }

    pub(in crate::simulation) fn extended(&self, device: &Device, words: usize) -> Self {
        let mut next = self.clone();
        let additional = self.additional_words(words);
        if additional > 0 {
            next.segments.push(device.state_buffer(additional));
            next.capacity += additional;
        }
        next
    }

    fn parts(&self, live: &CubeTensor) -> impl Iterator<Item = SnapshotSegment> {
        self.segments.iter().scan(0, |offset, segment| {
            let words = segment
                .meta
                .num_elements()
                .min(live.meta.num_elements() - *offset);
            let part = SnapshotSegment {
                offset: *offset,
                live: word_slice(live, *offset, words),
                audited: word_slice(segment, 0, words),
            };
            *offset += words;
            Some(part)
        })
    }

    pub(in crate::simulation) fn read_ticks(
        &self,
        device: &Device,
        live: &CubeTensor,
    ) -> Result<Vec<u64>> {
        let mut ticks = Vec::with_capacity(live.meta.num_elements() / 2);
        for part in self.parts(live) {
            device.read_ticks_into(&part.audited, &mut ticks)?;
        }
        Ok(ticks)
    }

    pub(in crate::simulation) fn restore(&self, device: &Device, live: &CubeTensor) {
        for part in self.parts(live) {
            copy_contiguous(device, &part.audited, &part.live);
        }
    }

    #[cfg(test)]
    pub(in crate::simulation) fn shares_prefix(&self, previous: &Self) -> bool {
        self.segments.len() >= previous.segments.len()
            && self
                .segments
                .iter()
                .zip(&previous.segments)
                .all(|(a, b)| crate::simulation::gpu::tensor::same_buffer(a, b))
    }
}

#[derive(Clone)]
pub(in crate::simulation) struct SparseMasks {
    nonzero: CubeTensor,
    current: CubeTensor,
}

#[derive(Clone)]
pub(in crate::simulation) enum SnapshotCopy {
    Full,
    Sparse(Box<SparseMasks>),
}

impl SnapshotCopy {
    pub(in crate::simulation) fn new(device: &Device, words: usize) -> Self {
        let blocks = words.div_ceil(SNAPSHOT_BLOCK_WORDS);
        match (
            words >= 1024 && words.is_multiple_of(4),
            device.capabilities.plane_ops,
            device.capabilities.planes.min >= SIMDGROUP_WIDTH,
        ) {
            (true, PlaneOps::Supported, true) => Self::Sparse(Box::new(SparseMasks {
                nonzero: device.dedicated_tensor(&vec![1; blocks]),
                current: device.dedicated_tensor(&vec![1; blocks]),
            })),
            _ => Self::Full,
        }
    }

    #[cfg(test)]
    pub(in crate::simulation) fn save(
        &self,
        device: &Device,
        source: &CubeTensor,
        target: &CubeTensor,
    ) {
        self.save_range(device, source, target, 0, 0, 0);
    }

    pub(in crate::simulation) fn save_state(
        &self,
        device: &Device,
        source: &CubeTensor,
        target: &AuditedBuffer,
        stride: usize,
        ring: usize,
    ) {
        let start = crate::domain::BASE_FIELDS * stride * 2;
        let end = (crate::domain::BASE_FIELDS + 2 * ring * crate::domain::Good::COUNT) * stride * 2;
        for part in target.parts(source) {
            self.save_range(
                device,
                &part.live,
                &part.audited,
                start.saturating_sub(part.offset),
                end.saturating_sub(part.offset),
                part.offset / SNAPSHOT_BLOCK_WORDS,
            );
        }
    }

    pub(in crate::simulation) fn ring_mask(&self) -> Option<&CubeTensor> {
        match self {
            Self::Full => None,
            Self::Sparse(masks) => Some(&masks.current),
        }
    }

    fn save_range(
        &self,
        device: &Device,
        source: &CubeTensor,
        target: &CubeTensor,
        ring_start: usize,
        ring_end: usize,
        group_offset: usize,
    ) {
        let hardware = &device.client.properties().hardware;
        let workgroup = match (
            hardware.max_units_per_cube >= 1024,
            hardware.max_cube_dim.0 >= 1024,
        ) {
            (true, true) => 1024,
            _ => 256,
        };
        match self {
            Self::Full => copy_contiguous(device, source, target),
            Self::Sparse(masks)
                if device.capabilities.platform == Platform::MetalSimdgroups
                    && ring_start.div_ceil(SNAPSHOT_BLOCK_WORDS)
                        < ring_end.min(source.meta.num_elements()) / SNAPSHOT_BLOCK_WORDS =>
            {
                let first = ring_start.next_multiple_of(SNAPSHOT_BLOCK_WORDS);
                let past = ring_end.min(source.meta.num_elements()) / SNAPSHOT_BLOCK_WORDS
                    * SNAPSHOT_BLOCK_WORDS;
                let groups = (past - first) / SNAPSHOT_BLOCK_WORDS;
                for (start, end) in [(0, first), (past, source.meta.num_elements())] {
                    if start < end {
                        self.save_range(
                            device,
                            &word_slice(source, start, end - start),
                            &word_slice(target, start, end - start),
                            0,
                            0,
                            group_offset + start / SNAPSHOT_BLOCK_WORDS,
                        );
                    }
                }
                let words = past - first;
                let blocks = masks.nonzero.meta.num_elements();
                let units = groups.next_multiple_of(RING_WIDTH as usize);
                RingBlockCopy::launch_tiled(
                    device,
                    Tiling::over(LANE, units, RING_WIDTH)
                        .axis(WORD, words)
                        .axis(BLOCK, blocks),
                    |binder| RingBlockTilesLaunch {
                        source: binder.bind(&word_slice(source, first, words), &[WORD], &[words]),
                        target: binder.bind(&word_slice(target, first, words), &[WORD], &[words]),
                        previous: binder.bind(&masks.nonzero, &[BLOCK], &[blocks]),
                        current: binder.bind(&masks.current, &[BLOCK], &[blocks]),
                        offset: (group_offset + first / SNAPSHOT_BLOCK_WORDS) as u32,
                        groups: groups as u32,
                    },
                );
            }
            Self::Sparse(masks) => SparseSave {
                source,
                target,
                nonzero: &masks.nonzero,
                current: &masks.current,
                ring_start,
                ring_end,
                group_offset,
            }
            .launch(device, workgroup),
        }
    }
}

const RING_WIDTH: u32 = 256;

struct SparseSave<'a> {
    source: &'a CubeTensor,
    target: &'a CubeTensor,
    nonzero: &'a CubeTensor,
    current: &'a CubeTensor,
    ring_start: usize,
    ring_end: usize,
    group_offset: usize,
}

impl SparseSave<'_> {
    fn groups(&self) -> usize {
        self.source
            .meta
            .num_elements()
            .div_ceil(SNAPSHOT_BLOCK_WORDS)
    }

    fn launch(&self, device: &Device, workgroup: u32) {
        self.launch_units(
            device,
            workgroup,
            self.groups() * SNAPSHOT_LANES as usize,
            self.groups(),
        );
    }

    fn launch_units(&self, device: &Device, workgroup: u32, units: usize, groups: usize) {
        let words = self.source.meta.num_elements();
        let blocks = self.nonzero.meta.num_elements();
        SparseCopy::launch_tiled(
            device,
            Tiling::over(LANE, units.next_multiple_of(workgroup as usize), workgroup)
                .axis(WORD, words)
                .axis(BLOCK, blocks),
            |binder| SnapshotTilesLaunch {
                source: binder.bind(self.source, &[WORD], &[words]),
                target: binder.bind(self.target, &[WORD], &[words]),
                nonzero: binder.bind(self.nonzero, &[BLOCK], &[blocks]),
                current: binder.bind(self.current, &[BLOCK], &[blocks]),
                words: words as u32,
                groups: groups as u32,
                ring_start: self.ring_start as u32,
                ring_end: self.ring_end as u32,
                group_offset: self.group_offset as u32,
                parts: SNAPSHOT_PARTS as u32,
                range: match self.ring_start < self.ring_end {
                    true => SnapshotRange::Ring,
                    false => SnapshotRange::Unobserved,
                },
            },
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SnapshotRange {
    Ring,
    Unobserved,
}

#[derive(CubeType, CubeLaunch)]
struct SnapshotTiles {
    source: TileTensor<'static>,
    target: TileTensor<'static>,
    nonzero: TileTensor<'static>,
    current: TileTensor<'static>,
    words: u32,
    groups: u32,
    ring_start: u32,
    ring_end: u32,
    group_offset: u32,
    #[cube(comptime)]
    parts: u32,
    #[cube(comptime)]
    range: SnapshotRange,
}

#[derive(CubeType, Clone, Copy)]
struct SnapshotLine {
    first: u32,
    second: u32,
    third: u32,
    fourth: u32,
}

#[cube]
impl SnapshotLine {
    fn load(&mut self, words: &Words, line: u32) {
        let base = line * LINE_WORDS;
        self.first = words.get(base);
        self.second = words.get(base + 1);
        self.third = words.get(base + 2);
        self.fourth = words.get(base + 3);
    }

    fn empty() -> SnapshotLine {
        SnapshotLine {
            first: 0u32,
            second: 0u32,
            third: 0u32,
            fourth: 0u32,
        }
    }

    fn bits(&self) -> u32 {
        self.first | self.second | self.third | self.fourth
    }

    fn write(&self, words: &mut Words, line: u32) {
        let base = line * LINE_WORDS;
        words.set(base, self.first);
        words.set(base + 1, self.second);
        words.set(base + 2, self.third);
        words.set(base + 3, self.fourth);
    }
}

#[cube]
fn observed_zero(input: &SnapshotTiles, current: &Words, block: u32, mask: u32) -> bool {
    match comptime!(input.range) {
        SnapshotRange::Ring => {
            let width = comptime!(input.parts) * SNAPSHOT_LANES * LINE_WORDS;
            let start = block * width;
            start >= input.ring_start && start + width <= input.ring_end && current.get(mask) == 0
        }
        SnapshotRange::Unobserved => false,
    }
}

#[cube]
fn plane_block_any(local: u32) -> bool {
    plane_any(local != 0)
}

#[cube]
fn plane_blocks_unaligned() -> bool {
    PLANE_DIM != SNAPSHOT_LANES
}

struct SparseCopy;

#[cube]
impl Kernel for SparseCopy {
    type Input = SnapshotTiles;

    fn execute(mut input: SnapshotTiles, space: &Partitioning) {
        let source = Words::of(&input.source.tile(space), WORD);
        let mut target = Words::of(&input.target.tile_mut(space), WORD);
        let mut nonzero = Words::of(&input.nonzero.tile_mut(space), BLOCK);
        let current = Words::of(&input.current.tile(space), BLOCK);
        for group in space {
            for unit in &group {
                let position = unit.origin(LANE) as u32;
                let block = position / SNAPSHOT_LANES;
                let lane = position % SNAPSHOT_LANES;
                if block < input.groups {
                    let mask = input.group_offset + block;
                    let previous = nonzero.get(mask);
                    let zeroed = observed_zero(&input, &current, block, mask);
                    if plane_blocks_unaligned() || !zeroed || previous > 0 {
                        let mut local = 0u32;
                        #[unroll]
                        for part in 0..comptime!(input.parts) {
                            let line = block * (comptime!(input.parts) * SNAPSHOT_LANES)
                                + part * SNAPSHOT_LANES
                                + lane;
                            if line * LINE_WORDS < input.words && (!zeroed || previous > 0) {
                                let mut value = SnapshotLine::empty();
                                if !zeroed {
                                    value.load(&source, line);
                                }
                                let bits = value.bits();
                                local |= bits;
                                if (bits | previous) != 0 {
                                    value.write(&mut target, line);
                                }
                            }
                        }
                        let present = plane_block_any(local);
                        if lane == 0 {
                            nonzero.set(mask, u32::cast_from(present));
                        }
                    }
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct RingBlockTiles {
    source: TileTensor<'static>,
    target: TileTensor<'static>,
    previous: TileTensor<'static>,
    current: TileTensor<'static>,
    offset: u32,
    groups: u32,
}

#[derive(CubeType, Clone, Copy)]
struct RingBallot {
    populated: u32,
    pending: u32,
}

#[cube]
impl RingBallot {
    fn cast(present: u32, changed: u32) -> RingBallot {
        RingBallot {
            populated: plane_ballot(present != 0).extract(0usize),
            pending: plane_ballot(changed != 0).extract(0usize),
        }
    }
}

struct RingBlockCopy;

#[cube]
impl Kernel for RingBlockCopy {
    type Input = RingBlockTiles;

    fn execute(mut input: RingBlockTiles, space: &Partitioning) {
        let source = Words::of(&input.source.tile(space), WORD);
        let mut target = Words::of(&input.target.tile_mut(space), WORD);
        let mut previous = Words::of(&input.previous.tile_mut(space), BLOCK);
        let current = Words::of(&input.current.tile(space), BLOCK);
        for group in space {
            for unit in &group {
                let block = unit.origin(LANE) as u32;
                let lane = block % SNAPSHOT_LANES;
                let mut present = 0u32;
                let mut prior = 0u32;
                if block < input.groups {
                    let mask = input.offset + block;
                    present = current.get(mask);
                    prior = previous.get(mask);
                    previous.set(mask, present);
                }
                let ballot = RingBallot::cast(present, present | prior);
                let mut pending = ballot.pending;
                let first = block - lane;
                while pending != 0 {
                    let next = pending.trailing_zeros();
                    let copy = (ballot.populated & (1u32 << next)) != 0;
                    let base =
                        (first + next) * comptime!(SNAPSHOT_PARTS as u32 * SNAPSHOT_LANES) + lane;
                    #[unroll]
                    for part in 0..SNAPSHOT_PARTS {
                        let line = base + part as u32 * SNAPSHOT_LANES;
                        let mut value = SnapshotLine::empty();
                        if copy {
                            value.load(&source, line);
                        }
                        value.write(&mut target, line);
                    }
                    pending &= pending - 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_gpu_snapshot_preserves_transitions_and_restore() -> Result<()> {
        let small = crate::simulation::tests::device(32)?;
        let large = crate::simulation::tests::device(256)?;
        for (count, device) in [
            (1, &small),
            (2, &small),
            (3, &small),
            (4, &small),
            (255, &small),
            (260, &small),
            (1020, &small),
            (1024, &small),
            (1028, &small),
            (2048, &small),
            (2052, &small),
            (4092, &large),
            (4096, &large),
            (4100, &large),
            (65_540, &large),
            (65_541, &large),
        ] {
            let snapshot = SnapshotCopy::new(device, count);
            let audited = device.tensor(&vec![u32::MAX; count]);
            let initial = vec![0; count];
            let populated = (0..count)
                .map(|index| match index / 1024 % 3 {
                    0 => (index as u32).wrapping_mul(2_654_435_761),
                    _ => 0,
                })
                .collect::<Vec<_>>();
            let changed = (0..count)
                .map(|index| match index / 1024 % 3 {
                    1 => u32::MAX - index as u32,
                    _ => 0,
                })
                .collect::<Vec<_>>();
            for values in [&initial, &populated, &changed, &initial, &populated] {
                let source = device.tensor(values);
                snapshot.save(device, &source, &audited);
                assert_eq!(device.read(&audited)?, *values);
                let restored = device.tensor(&vec![17; count]);
                copy_contiguous(device, &audited, &restored);
                assert_eq!(device.read(&restored)?, *values);
            }
        }
        Ok(())
    }

    #[test]
    fn audited_zero_ring_blocks_preserve_snapshot_transitions_and_boundaries_on_gpu() -> Result<()>
    {
        let device = crate::simulation::tests::device(64)?;
        for count in [1024, 2052, 65_540] {
            let snapshot = SnapshotCopy::new(&device, count);
            let audited = device.tensor(&vec![u32::MAX; count]);
            let mask = snapshot.ring_mask().expect("sparse snapshot mask");
            let start = SNAPSHOT_BLOCK_WORDS / 2;
            let end = count - SNAPSHOT_BLOCK_WORDS / 2;
            for populated in [0usize, 1, 2, 0, 1] {
                let values = (0..count)
                    .map(|index| {
                        if index / SNAPSHOT_BLOCK_WORDS % 3 == populated {
                            index as u32 + 1
                        } else {
                            0
                        }
                    })
                    .collect::<Vec<_>>();
                let source = device.tensor(&values);
                let observed = values
                    .chunks(SNAPSHOT_BLOCK_WORDS)
                    .map(|block| u32::from(block.iter().any(|&value| value > 0)))
                    .collect::<Vec<_>>();
                device.write(mask, &observed);
                snapshot.save_range(&device, &source, &audited, start, end, 0);
                assert_eq!(device.read(&audited)?, values);
                reset_ring_mask(&device, mask, RingMaskState::Unknown);
                snapshot.save_range(&device, &source, &audited, start, end, 0);
                assert_eq!(device.read(&audited)?, values);
            }
        }
        Ok(())
    }

    #[test]
    fn sparse_gpu_snapshot_ignores_dispatch_groups_past_the_logical_extent() -> Result<()> {
        let device = crate::simulation::tests::device(64)?;
        let group_words = SNAPSHOT_PARTS * 32 * 4;
        let source = device.tensor(&vec![17; group_words * 2]);
        let sentinel = 0xdead_beef;
        let target = device.tensor(&vec![sentinel; group_words * 2]);
        let metadata = device.tensor(&[1, sentinel]);
        let current = device.tensor(&[1]);
        SparseSave {
            source: &source,
            target: &target,
            nonzero: &metadata,
            current: &current,
            ring_start: 0,
            ring_end: 0,
            group_offset: 0,
        }
        .launch_units(&device, 32, 64, 1);
        assert_eq!(
            device.read_range(&target, 0, group_words)?,
            vec![17; group_words],
        );
        assert_eq!(
            device.read_range(&target, group_words, group_words)?,
            vec![sentinel; group_words],
        );
        assert_eq!(device.read(&metadata)?, [1, sentinel]);
        Ok(())
    }
}
