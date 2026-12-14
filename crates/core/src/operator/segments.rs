use super::{
    clearing::{Side, Sorted},
    prefix::{prefix_words, tick_prefix},
    rows::{Records, RecordsLaunch, RowCount, RowCountLaunch},
};
use crate::{
    Ticks,
    stream::{Counts, FieldSpan, StreamStore},
    system,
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
    system::{AsBufferArg, Config, ITEMS, Members, Tiling, dispatch},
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
    rows: Records,
    count: RowCount,
    prefix: Words,
    heads: Words,
    bases: Words,
    #[cube(comptime)]
    side: Side,
}

#[cube]
impl Segments {
    pub fn count(&self) -> u32 {
        self.count.get()
    }

    pub fn target(&self, row: u32) -> u32 {
        self.rows.word(row, comptime!(self.side.group))
    }

    pub fn quantity(&self, row: u32) -> Ticks {
        self.rows.amount(row, comptime!(self.side.quantity))
    }

    pub fn word(&self, row: u32, #[comptime] field: FieldSpan) -> u32 {
        self.rows.word(row, field)
    }

    pub fn amount(&self, row: u32, #[comptime] field: FieldSpan) -> Ticks {
        self.rows.amount(row, field)
    }

    pub fn covers(&self, row: u32, group: u32) -> bool {
        row < self.count() && self.target(min(row, max(self.count(), 1) - 1)) == group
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
        self.rows
            .set_amount(row, comptime!(self.side.quantity), quantity);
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

#[system(threads)]
fn mark_segments(input: Config<SegmentInput>, members: Members) {
    let mut input = input.value;
    let row = members.item;
    if row < input.segments.rows.capacity() {
        match comptime!(input.pass) {
            SegmentPass::Mark => input.segments.mark(row),
            SegmentPass::Bases => input.segments.store_base(row),
        }
    }
}

pub(super) struct SegmentBuffers {
    rows: StreamStore,
    counts: Counts,
    prefix: CubeTensor,
    heads: CubeTensor,
    bases: CubeTensor,
    side: Side,
}

impl SegmentBuffers {
    pub fn new(device: &Device, sorted: Sorted<'_>, side: Side) -> Self {
        let capacity = sorted.rows.capacity;
        let buffers = Self {
            rows: sorted.rows.clone(),
            counts: sorted.counts.clone(),
            prefix: device.empty(prefix_words(device, capacity)),
            heads: device.empty(
                ScanHierarchy::new(0, capacity, device.workgroup(), 1)
                    .end
                    .max(1),
            ),
            bases: device.empty(capacity * TICK_WORDS),
            side,
        };
        buffers.run(device, SegmentPass::Mark);
        scan(device, &buffers.heads, 0, capacity);
        tick_prefix(device, &buffers.prefix, capacity);
        buffers.run(device, SegmentPass::Bases);
        buffers
    }

    fn run(&self, device: &Device, pass: SegmentPass) {
        dispatch::<_, SegmentInput>(
            device,
            mark_segments,
            Tiling::whole(ITEMS, self.rows.capacity, device.workgroup()),
            |_| SegmentInputLaunch {
                segments: self.launch(),
                pass,
            },
        );
    }

    pub fn launch(&self) -> SegmentsLaunch {
        SegmentsLaunch {
            rows: RecordsLaunch::of(&self.rows),
            count: RowCountLaunch::of(&self.counts, &self.rows),
            prefix: self.prefix.buffer_arg(),
            heads: self.heads.buffer_arg(),
            bases: self.bases.buffer_arg(),
            side: self.side,
        }
    }
}
