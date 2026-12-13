use super::segments::{SegmentBuffers, Segments};
use crate::{
    stream::{Counts, DISPATCH_GROUPS, FieldSpan, Record, StreamStore},
    table::{ColumnId, ColumnSpan},
    world::TableStore,
};
use bad_econ_compute::{
    Device,
    storage::{
        layout::TICK_WORDS,
        tiles::Words,
        words::{ceildiv, lt, minimum, minus, positive, zero},
    },
    system::{AsBufferArg, ITEMS, Kernel, Members, Partitioning, System, Tiling},
};
use cubecl::prelude::*;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FillMode {
    Partial,
    Whole,
}

#[derive(Clone, Copy, Debug)]
pub struct Allocation {
    pub target: FieldSpan,
    pub quantity: FieldSpan,
    pub capacity: ColumnId,
    pub mode: FillMode,
}

#[derive(CubeType, CubeLaunch)]
struct GrantInput {
    segments: Segments,
    source: Words,
    granted: Words,
    table: Words,
    counts: Words,
    stride: u32,
    count_word: u32,
    #[cube(comptime)]
    column: ColumnSpan,
    #[cube(comptime)]
    fields: Arc<[FieldSpan]>,
    #[cube(comptime)]
    record_words: u32,
    #[cube(comptime)]
    mode: FillMode,
}

#[cube]
impl GrantInput {
    fn grant(&mut self, row: u32) {
        let length = self.segments.capacity();
        let quantity = self.segments.quantity(row);
        let before = minus(self.segments.through(row), quantity);
        let cell = comptime!(self.column.start) * self.stride
            + self.segments.target(row) * comptime!(TICK_WORDS as u32);
        let available = positive(self.table.amount(cell), before);
        let granted = match comptime!(self.mode) {
            FillMode::Partial => minimum(quantity, available),
            FillMode::Whole => select(lt(available, quantity), zero(), quantity),
        };
        #[unroll]
        for at in 0..comptime!(self.fields.len()) {
            let field = comptime!(self.fields[at]);
            #[unroll]
            for word in 0..comptime!(field.words) {
                let at = comptime!(field.start) * length + row * comptime!(field.words) + word;
                self.granted.set(at, self.source.get(at));
            }
        }
        self.granted.set_amount(
            comptime!(self.record_words) * length + row * comptime!(TICK_WORDS as u32),
            granted,
        );
    }

    fn publish(&mut self, count: u32, span: u32) {
        let groups = ceildiv(count, span);
        self.counts.set(self.count_word, count);
        self.counts
            .set(self.count_word + 1, min(groups, comptime!(DISPATCH_GROUPS)));
        self.counts.set(
            self.count_word + 2,
            ceildiv(groups, comptime!(DISPATCH_GROUPS)),
        );
        self.counts
            .set(self.count_word + 3, u32::cast_from(count > 0));
    }
}

struct Grant;

#[cube]
impl Kernel for Grant {
    type Input = GrantInput;

    fn execute(mut input: GrantInput, space: &Partitioning) {
        let count = input.segments.count();
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                if members.item < count {
                    input.grant(members.item);
                }
                if members.item == 0 {
                    input.publish(count, members.width);
                }
            }
        }
    }
}

impl Allocation {
    pub fn run<R: Record>(
        &self,
        device: &Device,
        counts: &Counts,
        table: &TableStore,
        sorted: &StreamStore,
        granted: &StreamStore,
    ) {
        let segments = SegmentBuffers::new(device, counts, sorted, self.target, self.quantity);
        Grant::launch_tiled(
            device,
            Tiling::whole(ITEMS, sorted.capacity, device.workgroup()),
            |_| GrantInputLaunch {
                segments: segments.launch(),
                source: sorted.records().buffer_arg(),
                granted: granted.records().buffer_arg(),
                table: table.owned().buffer_arg(),
                counts: counts.words.buffer_arg(),
                stride: table.stride as u32,
                count_word: Counts::count_word(granted.slot) as u32,
                column: table.layout.span(self.capacity),
                fields: R::fields().into(),
                record_words: R::WORDS as u32,
                mode: self.mode,
            },
        );
    }
}
