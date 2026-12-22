use crate::system::AsBufferArg;
use crate::system::Members;
use crate::{
    Device,
    capabilities::{PlaneOps, Platform, SIMDGROUP_WIDTH},
    gpu::{
        device::{WordRange, joined},
        tensor::{copy_contiguous, word_slice},
    },
    storage::tiles::Words,
    system,
    system::{Config, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::ops::Range;
const SNAPSHOT_LANES: u32 = 32;
pub const SNAPSHOT_LINE_WORDS: u32 = 4;
const SNAPSHOT_PARTS: usize = 4;
pub const SNAPSHOT_BLOCK_WORDS: usize =
    SNAPSHOT_PARTS * SNAPSHOT_LANES as usize * SNAPSHOT_LINE_WORDS as usize;
const SNAPSHOT_GAP_WORDS: usize = 1 << 19;

fn bridged(mut spans: Vec<Range<usize>>, next: Range<usize>) -> Vec<Range<usize>> {
    match spans.last_mut() {
        Some(last) if next.start <= last.end + SNAPSHOT_GAP_WORDS => {
            last.end = last.end.max(next.end)
        }
        _ => spans.push(next),
    }
    spans
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Blocks {
    spans: Vec<Range<usize>>,
}

impl Blocks {
    pub fn covering(spans: impl IntoIterator<Item = Range<usize>>, words: usize) -> Self {
        let mut rounded = spans
            .into_iter()
            .filter(|span| !span.is_empty())
            .map(|span| {
                let start = span.start / SNAPSHOT_BLOCK_WORDS * SNAPSHOT_BLOCK_WORDS;
                start..span.end.next_multiple_of(SNAPSHOT_BLOCK_WORDS).min(words)
            })
            .collect::<Vec<_>>();
        rounded.sort_unstable_by_key(|span| span.start);
        Self {
            spans: rounded.into_iter().fold(Vec::new(), joined),
        }
    }

    pub fn bridged(self) -> Self {
        Self {
            spans: self.spans.into_iter().fold(Vec::new(), bridged),
        }
    }

    fn all(live: &CubeTensor) -> Self {
        let words = live.meta.num_elements();
        Self::covering(std::iter::once(0..words), words)
    }

    fn within(&self, held: Range<usize>) -> impl Iterator<Item = Range<usize>> {
        self.spans
            .iter()
            .map(move |span| span.start.max(held.start)..span.end.min(held.end))
            .filter(|span| !span.is_empty())
    }
}

#[derive(Clone, Default)]
pub struct AuditedBuffer {
    segments: Vec<CubeTensor>,
    capacity: usize,
}

struct HeldSegment<'a> {
    words: &'a CubeTensor,
    range: Range<usize>,
}

struct SnapshotSegment {
    offset: usize,
    live: CubeTensor,
    audited: CubeTensor,
}

impl AuditedBuffer {
    pub fn additional_words(&self, words: usize) -> usize {
        words
            .saturating_sub(self.capacity)
            .next_multiple_of(SNAPSHOT_BLOCK_WORDS)
    }

    pub fn extended(&self, device: &Device, words: usize) -> Self {
        let mut next = self.clone();
        let additional = self.additional_words(words);
        if additional > 0 {
            next.segments.push(device.state_buffer(additional));
            next.capacity += additional;
        }
        next
    }

    fn held(&self) -> impl Iterator<Item = HeldSegment<'_>> {
        self.segments.iter().scan(0, |offset, segment| {
            let start = *offset;
            *offset += segment.meta.num_elements();
            Some(HeldSegment {
                words: segment,
                range: start..*offset,
            })
        })
    }

    fn parts(&self, live: &CubeTensor, blocks: &Blocks) -> impl Iterator<Item = SnapshotSegment> {
        self.held().flat_map(move |held| {
            blocks.within(held.range.clone()).map(move |span| {
                let offset = span.start;
                SnapshotSegment {
                    offset,
                    live: word_slice(live, offset, span.len()),
                    audited: word_slice(held.words, offset - held.range.start, span.len()),
                }
            })
        })
    }

    pub fn pieces(&self, words: Range<usize>) -> impl Iterator<Item = WordRange<'_>> {
        self.held().filter_map(move |held| {
            let start = words.start.max(held.range.start);
            let end = words.end.min(held.range.end);
            (start < end).then(|| WordRange {
                tensor: held.words,
                start: start - held.range.start,
                words: end - start,
            })
        })
    }

    pub fn restore(&self, device: &Device, live: &CubeTensor) {
        self.restore_blocks(device, live, &Blocks::all(live));
    }

    pub fn restore_blocks(&self, device: &Device, live: &CubeTensor, blocks: &Blocks) {
        for part in self.parts(live, blocks) {
            copy_contiguous(device, &part.audited, &part.live);
        }
    }
}

#[derive(Clone)]
pub struct SparseMasks {
    nonzero: CubeTensor,
    current: CubeTensor,
}

#[derive(Clone)]
pub enum SnapshotCopy {
    Full,
    Sparse(Box<SparseMasks>),
}

impl SnapshotCopy {
    pub fn new(device: &Device, words: usize) -> Self {
        let blocks = words.div_ceil(SNAPSHOT_BLOCK_WORDS);
        match (
            words >= 1024 && words.is_multiple_of(SNAPSHOT_LINE_WORDS as usize),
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

    #[cfg(any(test, feature = "testing"))]
    pub fn save(&self, device: &Device, source: &CubeTensor, target: &CubeTensor) {
        self.save_range(device, source, target, 0, 0, 0);
    }

    pub fn save_blocks(
        &self,
        device: &Device,
        source: &CubeTensor,
        target: &AuditedBuffer,
        blocks: &Blocks,
        marked: Range<usize>,
    ) {
        for part in target.parts(source, blocks) {
            self.save_range(
                device,
                &part.live,
                &part.audited,
                marked.start.saturating_sub(part.offset),
                marked.end.saturating_sub(part.offset),
                part.offset / SNAPSHOT_BLOCK_WORDS,
            );
        }
    }

    pub fn marks(&self) -> Option<&CubeTensor> {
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
        marked_start: usize,
        marked_end: usize,
        group_offset: usize,
    ) {
        let total = source.meta.num_elements();
        let first = marked_start.next_multiple_of(SNAPSHOT_BLOCK_WORDS);
        let past = marked_end.min(total) / SNAPSHOT_BLOCK_WORDS * SNAPSHOT_BLOCK_WORDS;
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
                if device.capabilities.platform == Platform::MetalSimdgroups && first < past =>
            {
                let words = past - first;
                let groups = words / SNAPSHOT_BLOCK_WORDS;
                for (start, end) in [(0, first), (past, total)] {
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
                let _blocks = masks.nonzero.meta.num_elements();
                let units = groups.next_multiple_of(MARKED_WIDTH as usize);
                dispatch(
                    device,
                    save_marked_blocks,
                    Tiling::over(units, MARKED_WIDTH),
                    MarkedBlockInputLaunch {
                        source: word_slice(source, first, words).buffer_arg(),
                        target: word_slice(target, first, words).buffer_arg(),
                        previous: masks.nonzero.buffer_arg(),
                        current: masks.current.buffer_arg(),
                        offset: (group_offset + first / SNAPSHOT_BLOCK_WORDS) as u32,
                        groups: groups as u32,
                    },
                );
            }
            Self::Sparse(masks) => {
                let groups = total.div_ceil(SNAPSHOT_BLOCK_WORDS);
                SparseSave {
                    source,
                    target,
                    nonzero: &masks.nonzero,
                    current: &masks.current,
                    marked_start,
                    marked_end,
                    group_offset,
                }
                .launch(
                    device,
                    workgroup,
                    groups * SNAPSHOT_LANES as usize,
                    groups,
                );
            }
        }
    }
}

const MARKED_WIDTH: u32 = 256;

struct SparseSave<'a> {
    source: &'a CubeTensor,
    target: &'a CubeTensor,
    nonzero: &'a CubeTensor,
    current: &'a CubeTensor,
    marked_start: usize,
    marked_end: usize,
    group_offset: usize,
}

impl SparseSave<'_> {
    fn launch(&self, device: &Device, workgroup: u32, units: usize, groups: usize) {
        let words = self.source.meta.num_elements();
        let _blocks = self.nonzero.meta.num_elements();
        dispatch(
            device,
            save_changed_blocks,
            Tiling::over(units.next_multiple_of(workgroup as usize), workgroup),
            SnapshotInputLaunch {
                source: self.source.buffer_arg(),
                target: self.target.buffer_arg(),
                nonzero: self.nonzero.buffer_arg(),
                current: self.current.buffer_arg(),
                words: words as u32,
                groups: groups as u32,
                marked_start: self.marked_start as u32,
                marked_end: self.marked_end as u32,
                group_offset: self.group_offset as u32,

                range: match self.marked_start < self.marked_end {
                    true => SnapshotRange::Marked,
                    false => SnapshotRange::Unobserved,
                },
            },
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SnapshotRange {
    Marked,
    Unobserved,
}

#[derive(CubeType, CubeLaunch)]
struct SnapshotInput {
    source: Words,
    target: Words,
    nonzero: Words,
    current: Words,
    words: u32,
    groups: u32,
    marked_start: u32,
    marked_end: u32,
    group_offset: u32,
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
        let base = line * SNAPSHOT_LINE_WORDS;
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
        let base = line * SNAPSHOT_LINE_WORDS;
        words.set(base, self.first);
        words.set(base + 1, self.second);
        words.set(base + 2, self.third);
        words.set(base + 3, self.fourth);
    }
}

#[cube]
fn observed_zero(input: &SnapshotInput, block: u32, mask: u32) -> bool {
    match comptime!(input.range) {
        SnapshotRange::Marked => {
            let width = comptime!(SNAPSHOT_BLOCK_WORDS as u32);
            let start = block * width;
            start >= input.marked_start
                && start + width <= input.marked_end
                && input.current.get(mask) == 0
        }
        SnapshotRange::Unobserved => false,
    }
}

#[system(threads)]
fn save_changed_blocks(input: Config<SnapshotInput>, members: Members) {
    let mut input = input.value;
    let position = members.item;
    let block = position / SNAPSHOT_LANES;
    let lane = position % SNAPSHOT_LANES;
    if block < input.groups {
        let mask = input.group_offset + block;
        let previous = input.nonzero.get(mask);
        let zeroed = observed_zero(&input, block, mask);
        if PLANE_DIM != SNAPSHOT_LANES || !zeroed || previous > 0 {
            let mut local = 0u32;
            #[unroll]
            for part in 0..comptime!(SNAPSHOT_PARTS as u32) {
                let line =
                    (block * comptime!(SNAPSHOT_PARTS as u32) + part) * SNAPSHOT_LANES + lane;
                if line * SNAPSHOT_LINE_WORDS < input.words && (!zeroed || previous > 0) {
                    let mut value = SnapshotLine::empty();
                    if !zeroed {
                        value.load(&input.source, line);
                    }
                    let bits = value.bits();
                    local |= bits;
                    if (bits | previous) != 0 {
                        value.write(&mut input.target, line);
                    }
                }
            }
            let present = plane_any(local != 0);
            if lane == 0 {
                input.nonzero.set(mask, u32::cast_from(present));
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct MarkedBlockInput {
    source: Words,
    target: Words,
    previous: Words,
    current: Words,
    offset: u32,
    groups: u32,
}

#[derive(CubeType, Clone, Copy)]
struct BlockBallot {
    populated: u32,
    pending: u32,
}

#[cube]
impl BlockBallot {
    fn cast(present: u32, changed: u32) -> BlockBallot {
        BlockBallot {
            populated: plane_ballot(present != 0).extract(0usize),
            pending: plane_ballot(changed != 0).extract(0usize),
        }
    }
}

#[system(threads)]
fn save_marked_blocks(input: Config<MarkedBlockInput>, members: Members) {
    let mut input = input.value;
    let source = input.source;
    let mut target = input.target;
    let mut previous = input.previous;
    let current = input.current;
    let block = members.item;
    let lane = block % SNAPSHOT_LANES;
    let mut present = 0u32;
    let mut prior = 0u32;
    if block < input.groups {
        let mask = input.offset + block;
        present = current.get(mask);
        prior = previous.get(mask);
        previous.set(mask, present);
    }
    let ballot = BlockBallot::cast(present, present | prior);
    let mut pending = ballot.pending;
    let first = block - lane;
    while pending != 0 {
        let next = pending.trailing_zeros();
        let copy = (ballot.populated & (1u32 << next)) != 0;
        let base = (first + next) * comptime!(SNAPSHOT_PARTS as u32 * SNAPSHOT_LANES) + lane;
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

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;

    #[test]
    fn sparse_gpu_snapshot_preserves_transitions_and_restore() -> Result<()> {
        let small = crate::testing::device(32)?;
        let large = crate::testing::device(256)?;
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
    fn marked_empty_blocks_preserve_snapshot_transitions_and_boundaries_on_gpu() -> Result<()> {
        let device = crate::testing::device(64)?;
        for count in [1024, 2052, 65_540] {
            let snapshot = SnapshotCopy::new(&device, count);
            let audited = device.tensor(&vec![u32::MAX; count]);
            let mask = snapshot.marks().expect("sparse snapshot mask");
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
                device.fill(mask, 1);
                snapshot.save_range(&device, &source, &audited, start, end, 0);
                assert_eq!(device.read(&audited)?, values);
            }
        }
        Ok(())
    }

    #[test]
    fn nearby_blocks_are_bridged_and_distant_ones_kept_apart() {
        let gap = SNAPSHOT_GAP_WORDS;
        let words = 4 * gap;
        let spans = [0..10, gap..gap + 1, 3 * gap..3 * gap + 1];
        let blocks = Blocks::covering(spans, words).bridged();
        let block = SNAPSHOT_BLOCK_WORDS;
        assert_eq!(blocks.spans, [0..gap + block, 3 * gap..3 * gap + block]);
    }

    #[test]
    fn saving_and_restoring_spans_leaves_other_blocks_alone_on_gpu() -> Result<()> {
        let device = crate::testing::device(64)?;
        let words = 40 * SNAPSHOT_BLOCK_WORDS + 12;
        let audited = AuditedBuffer::default()
            .extended(&device, 7 * SNAPSHOT_BLOCK_WORDS)
            .extended(&device, words);
        let opening = (0..words as u32)
            .map(|word| match word / 900 % 3 {
                0 => word + 1,
                _ => 0,
            })
            .collect::<Vec<_>>();
        let changed = opening.iter().map(|word| word ^ 0x55).collect::<Vec<_>>();
        let spans = [
            30 * SNAPSHOT_BLOCK_WORDS + 4..words,
            3000..4200,
            100..100,
            4096..4097,
            700..900,
        ];
        let blocks = Blocks::covering(spans, words);
        assert_eq!(
            blocks.spans,
            [512..1024, 2560..4608, 30 * SNAPSHOT_BLOCK_WORDS..words]
        );
        let inside = |word: usize| blocks.spans.iter().any(|span| span.contains(&word));
        let chosen = |within: &[u32], beyond: &[u32]| {
            (0..words)
                .map(|word| match inside(word) {
                    true => within[word],
                    false => beyond[word],
                })
                .collect::<Vec<_>>()
        };
        let snapshot = SnapshotCopy::new(&device, words);
        let live = device.tensor(&opening);
        snapshot.save_blocks(&device, &live, &audited, &Blocks::all(&live), 0..0);
        device.write(&live, &changed);
        audited.restore_blocks(&device, &live, &blocks);
        assert_eq!(device.read(&live)?, chosen(&opening, &changed));
        device.write(&live, &changed);
        snapshot.save_blocks(&device, &live, &audited, &blocks, 0..0);
        audited.restore(&device, &live);
        assert_eq!(device.read(&live)?, chosen(&changed, &opening));
        let held = device.read_batch(audited.pieces(3000..words - 1))?.concat();
        assert_eq!(held, chosen(&changed, &opening)[3000..words - 1]);
        Ok(())
    }

    #[test]
    fn sparse_gpu_snapshot_ignores_dispatch_groups_past_the_logical_extent() -> Result<()> {
        let device = crate::testing::device(64)?;
        let group_words = SNAPSHOT_PARTS * 32 * 4;
        let source = device.tensor(&vec![17; group_words * 2]);
        let sentinel = 0xdead_beef;
        let target = device.tensor(&vec![sentinel; group_words * 2]);
        let metadata = device.tensor(&[1, sentinel]);
        let current = device.tensor(&[1, 1]);
        SparseSave {
            source: &source,
            target: &target,
            nonzero: &metadata,
            current: &current,
            marked_start: 0,
            marked_end: 0,
            group_offset: 0,
        }
        .launch(&device, 32, 64, 1);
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
