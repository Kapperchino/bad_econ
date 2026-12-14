use super::prefix::{prefix_words, tick_prefix};
use crate::{
    Ticks,
    stream::{Counts, FieldSpan, StreamStore},
};
use bad_econ_compute::{
    Device,
    parallel::{
        ScanHierarchy, scan,
        search::{SortedProbe, SortedProbeExpand, partition_point},
    },
    storage::{
        layout::TICK_WORDS,
        tiles::Words,
        words::{minus, zero},
    },
    system::{AsBufferArg, ITEMS, Kernel, Members, Partitioning, System, Tiling},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[derive(CubeType)]
struct GroupProbe {
    side: Segments,
    group: u32,
}

#[cube]
impl SortedProbe for GroupProbe {
    fn precedes(&self, index: u32) -> bool {
        self.side.target(index) <= self.group
    }
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub(super) struct Segments {
    source: Words,
    prefix: Words,
    heads: Words,
    bases: Words,
    counts: Words,
    capacity: u32,
    count_word: u32,
    #[cube(comptime)]
    target: FieldSpan,
    #[cube(comptime)]
    quantity: FieldSpan,
}

#[cube]
impl Segments {
    pub fn count(&self) -> u32 {
        self.counts.get(self.count_word)
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    pub fn target(&self, row: u32) -> u32 {
        self.source
            .get(comptime!(self.target.start) * self.capacity + row)
    }

    pub fn quantity(&self, row: u32) -> Ticks {
        self.source.amount(
            comptime!(self.quantity.start) * self.capacity + row * comptime!(TICK_WORDS as u32),
        )
    }

    pub fn word(&self, row: u32, #[comptime] field: FieldSpan) -> u32 {
        self.source
            .get(comptime!(field.start) * self.capacity + row * comptime!(field.words))
    }

    pub fn amount(&self, row: u32, #[comptime] field: FieldSpan) -> Ticks {
        self.source
            .amount(comptime!(field.start) * self.capacity + row * comptime!(TICK_WORDS as u32))
    }

    pub fn past(&self, group: u32) -> u32 {
        let probe = GroupProbe {
            side: self.clone(),
            group,
        };
        partition_point::<GroupProbe>(&probe, 0u32, self.count())
    }

    pub fn start(&self, row: u32) -> Ticks {
        let mut start = zero();
        if !self.head(row) {
            start = self.through(row - 1);
        }
        start
    }

    pub fn ration(&mut self, row: u32, quantity: Ticks) {
        self.source.set_amount(
            comptime!(self.quantity.start) * self.capacity + row * comptime!(TICK_WORDS as u32),
            quantity,
        );
    }

    pub fn before(&self, row: u32) -> Ticks {
        minus(self.through(row), self.quantity(row))
    }

    fn head(&self, row: u32) -> bool {
        row == 0 || self.target(max(row, 1) - 1) != self.target(row)
    }

    pub fn tail(&self, row: u32) -> bool {
        let last = max(self.count(), 1) - 1;
        row == last || self.target(min(row + 1, last)) != self.target(row)
    }

    fn mark(&mut self, row: u32) {
        let mut head = 0u32;
        let mut quantity = zero();
        if row < self.count() {
            head = u32::cast_from(self.head(row));
            quantity = self.quantity(row);
        }
        self.heads.set(row, head);
        self.prefix
            .set_amount(row * comptime!(TICK_WORDS as u32), quantity);
    }

    fn through_all(&self, row: u32) -> Ticks {
        self.prefix.amount(row * comptime!(TICK_WORDS as u32))
    }

    fn base_at(&self, row: u32) -> u32 {
        (max(self.heads.get(row), 1) - 1) * comptime!(TICK_WORDS as u32)
    }

    fn store_base(&mut self, row: u32) {
        if row < self.count() && self.head(row) {
            let before = minus(self.through_all(row), self.quantity(row));
            let at = self.base_at(row);
            self.bases.set_amount(at, before);
        }
    }

    pub fn through(&self, row: u32) -> Ticks {
        minus(self.through_all(row), self.bases.amount(self.base_at(row)))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SegmentPass {
    Mark,
    Bases,
}

#[derive(CubeType, CubeLaunch)]
struct SegmentInput {
    segments: Segments,
    #[cube(comptime)]
    pass: SegmentPass,
}

struct SegmentKernel;

#[cube]
impl Kernel for SegmentKernel {
    type Input = SegmentInput;

    fn execute(mut input: SegmentInput, space: &Partitioning) {
        for group in space {
            for unit in &group {
                let row = Members::of(space, &unit).item;
                if row < input.segments.capacity() {
                    match comptime!(input.pass) {
                        SegmentPass::Mark => input.segments.mark(row),
                        SegmentPass::Bases => input.segments.store_base(row),
                    }
                }
            }
        }
    }
}

pub(super) struct SegmentBuffers {
    source: CubeTensor,
    prefix: CubeTensor,
    heads: CubeTensor,
    bases: CubeTensor,
    counts: CubeTensor,
    capacity: usize,
    count_word: usize,
    target: FieldSpan,
    quantity: FieldSpan,
}

impl SegmentBuffers {
    pub fn new(
        device: &Device,
        counts: &Counts,
        sorted: &StreamStore,
        target: FieldSpan,
        quantity: FieldSpan,
    ) -> Self {
        let capacity = sorted.capacity;
        let buffers = Self {
            source: sorted.records(),
            prefix: device.empty(prefix_words(device, capacity)),
            heads: device.empty(
                ScanHierarchy::new(0, capacity, device.workgroup(), 1)
                    .end
                    .max(1),
            ),
            bases: device.empty(capacity * TICK_WORDS),
            counts: counts.words.clone(),
            capacity,
            count_word: Counts::count_word(sorted.slot),
            target,
            quantity,
        };
        buffers.run(device, SegmentPass::Mark);
        scan(device, &buffers.heads, 0, capacity);
        tick_prefix(device, &buffers.prefix, capacity);
        buffers.run(device, SegmentPass::Bases);
        buffers
    }

    fn run(&self, device: &Device, pass: SegmentPass) {
        SegmentKernel::launch_tiled(
            device,
            Tiling::whole(ITEMS, self.capacity, device.workgroup()),
            |_| SegmentInputLaunch {
                segments: self.launch(),
                pass,
            },
        );
    }

    pub fn launch(&self) -> SegmentsLaunch {
        SegmentsLaunch {
            source: self.source.buffer_arg(),
            prefix: self.prefix.buffer_arg(),
            heads: self.heads.buffer_arg(),
            bases: self.bases.buffer_arg(),
            counts: self.counts.buffer_arg(),
            capacity: self.capacity as u32,
            count_word: self.count_word as u32,
            target: self.target,
            quantity: self.quantity,
        }
    }
}
