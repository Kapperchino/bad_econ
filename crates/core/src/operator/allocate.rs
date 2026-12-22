use super::{
    clearing::{Side, Sorted},
    order::sort_whole,
    rows::{Records, RecordsLaunch, RowCount, RowCountLaunch},
    segments::{SegmentBuffers, Segments},
};
use crate::{
    stream::{Counts, FieldSpan, Granted, Record, StreamStore},
    system,
    table::{ColumnId, ColumnSpan, amount_at},
    world::TableStore,
};
use bad_econ_compute::{
    Device,
    parallel::group::key_bits,
    storage::{
        tiles::Words,
        words::{lt, minimum, positive, zero},
    },
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use cubecl::prelude::*;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FillMode {
    Partial,
    Whole,
}

#[derive(Clone, Copy, Debug)]
pub struct Precedence {
    pub field: FieldSpan,
    pub bits: u32,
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
    source: Records,
    granted: Records,
    count: RowCount,
    table: Words,
    base: u32,
    stride: u32,
    #[cube(comptime)]
    column: ColumnSpan,
    #[cube(comptime)]
    fields: Arc<[FieldSpan]>,
    #[cube(comptime)]
    grant: FieldSpan,
    #[cube(comptime)]
    mode: FillMode,
}

#[cube]
impl GrantInput {
    fn grant(&mut self, row: u32) {
        let quantity = self.segments.quantity(row);
        let before = self.segments.before(row);
        let cell = self.base
            + comptime!(self.column.start) * self.stride
            + self.segments.target(row) * comptime!(self.column.words);
        let held = amount_at(&self.table, cell, comptime!(self.column));
        let available = positive(held, before);
        let granted = match comptime!(self.mode) {
            FillMode::Partial => minimum(quantity, available),
            FillMode::Whole => select(lt(available, quantity), zero(), quantity),
        };
        self.granted
            .copy(row, &self.source, row, comptime!(self.fields.clone()));
        self.granted.set_amount(row, self.grant, granted);
    }
}

#[system(threads)]
fn grant_requests(input: Config<GrantInput>, members: Members) {
    let mut input = input.value;
    let count = input.segments.count();
    if members.item < count {
        input.grant(members.item);
    }
    if members.item == 0 {
        input.count.publish(count, members.width);
    }
}

impl Allocation {
    pub fn in_turn<R: Record>(
        &self,
        device: &Device,
        table: &TableStore,
        requests: &StreamStore,
        turns: &[Precedence],
    ) -> StreamStore {
        let target = Precedence {
            field: self.target,
            bits: key_bits(table.rows),
        };
        let sorted = std::iter::once(&target)
            .chain(turns)
            .rev()
            .fold(requests.clone(), |rows, turn| {
                sort_whole::<R>(device, &rows, turn.field, turn.bits)
            });
        let granted = StreamStore::new::<Granted<R>>(device, "granted", requests.capacity, 1);
        let counts = Counts::full(device, &granted);
        self.run::<R>(device, &counts, table, &sorted, &granted);
        granted
    }

    pub fn run<R: Record>(
        &self,
        device: &Device,
        counts: &Counts,
        table: &TableStore,
        sorted: &StreamStore,
        granted: &StreamStore,
    ) {
        let segments = SegmentBuffers::new(
            device,
            Sorted {
                counts,
                rows: sorted,
            },
            Side {
                group: self.target,
                quantity: self.quantity,
            },
        );
        dispatch(
            device,
            grant_requests,
            Tiling::items(sorted.capacity),
            GrantInputLaunch {
                segments: segments.launch(),
                source: RecordsLaunch::of(sorted),
                granted: RecordsLaunch::of(granted),
                count: RowCountLaunch::of(counts, granted),
                table: table.buffer.buffer_arg(),
                base: table.base as u32,
                stride: table.stride as u32,
                column: table.layout.span(self.capacity),
                fields: R::fields().into(),
                grant: Granted::<R>::GRANT,
                mode: self.mode,
            },
        );
    }
}
