use super::{
    clearing::{Side, Sorted},
    extreme::{Extreme, Reaching},
    segments::{SegmentBuffers, Segments},
};
use crate::{
    fault::{ArithmeticOverflow, ArithmeticUnderflow, FaultId, FaultKinds, Faults, FaultsLaunch},
    stream::{Counts, FieldSpan, StreamStore},
    system,
    table::{ColumnId, ColumnSpan},
    world::TableStore,
};
use bad_econ_compute::{
    Device,
    storage::{
        layout::TICK_WORDS,
        tiles::Words,
        words::{lt, minus, plus},
    },
    system::{AsBufferArg, Config, ITEMS, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Posting {
    Credit,
    Debit,
    Lowest,
    Highest,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Entry {
    Credit,
    Debit,
}

#[derive(Clone, Copy, Debug)]
pub struct Scatter {
    pub target: FieldSpan,
    pub value: FieldSpan,
    pub column: ColumnId,
    pub posting: Posting,
}

#[derive(CubeType, CubeLaunch)]
struct ScatterInput {
    segments: Segments,
    table: Words,
    faults: Faults,
    base: u32,
    stride: u32,
    #[cube(comptime)]
    column: ColumnSpan,
    #[cube(comptime)]
    entry: Entry,
}

#[system(threads)]
fn scatter_amounts(input: Config<ScatterInput>, members: Members) {
    let mut input = input.value;
    let count = input.segments.count();
    let row = members.item;
    if row < count && input.segments.tail(row) {
        let total = input.segments.through(row);
        let cell = input.base
            + comptime!(input.column.start) * input.stride
            + input.segments.target(row) * comptime!(TICK_WORDS as u32);
        let held = input.table.amount(cell);
        let posted = match comptime!(input.entry) {
            Entry::Credit => {
                let sum = plus(held, total);
                input.faults.raise(
                    comptime!(FaultId::of::<ArithmeticOverflow>()),
                    !sum.faults.is_empty(),
                );
                sum.value
            }
            Entry::Debit => {
                input.faults.raise(
                    comptime!(FaultId::of::<ArithmeticUnderflow>()),
                    lt(held, total),
                );
                minus(held, total)
            }
        };
        input.table.set_amount(cell, posted);
    }
}

pub struct Posted<'a> {
    pub counts: &'a Counts,
    pub table: &'a TableStore,
    pub stream: &'a StreamStore,
    pub faults: &'a CubeTensor,
    pub kinds: &'a FaultKinds,
}

impl Scatter {
    pub fn run(&self, device: &Device, posted: &Posted<'_>) {
        match self.posting {
            Posting::Credit => self.settle(device, posted, Entry::Credit),
            Posting::Debit => self.settle(device, posted, Entry::Debit),
            Posting::Lowest => self.reaching(posted).run(device, Extreme::Lowest),
            Posting::Highest => self.reaching(posted).run(device, Extreme::Highest),
        }
    }

    fn reaching<'a>(&self, posted: &Posted<'a>) -> Reaching<'a> {
        Reaching {
            counts: posted.counts,
            table: posted.table,
            stream: posted.stream,
            target: self.target,
            value: self.value,
            column: posted.table.layout.span(self.column),
        }
    }

    fn settle(&self, device: &Device, posted: &Posted<'_>, entry: Entry) {
        let table = posted.table;
        let segments = SegmentBuffers::new(
            device,
            Sorted {
                counts: posted.counts,
                rows: posted.stream,
            },
            Side {
                group: self.target,
                quantity: self.value,
            },
        );
        dispatch::<_, ScatterInput>(
            device,
            scatter_amounts,
            Tiling::whole(ITEMS, posted.stream.capacity, device.workgroup()),
            |_| ScatterInputLaunch {
                segments: segments.launch(),
                table: table.buffer.buffer_arg(),
                faults: FaultsLaunch::bound(posted.faults.buffer_arg(), posted.kinds.clone()),
                base: table.base as u32,
                stride: table.stride as u32,
                column: table.layout.span(self.column),
                entry,
            },
        );
    }
}
