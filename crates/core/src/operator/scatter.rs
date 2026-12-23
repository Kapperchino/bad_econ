use super::{
    clearing::{Side, Sorted},
    extreme::Extreme,
    segments::{SegmentBuffers, Segments},
};
use crate::{
    fault::{ArithmeticOverflow, ArithmeticUnderflow, FaultId, FaultKinds, Faults, FaultsLaunch},
    stream::{Counts, FieldSpan, StreamStore},
    system,
    table::{ColumnId, ColumnSpan, amount_at, cell_word, set_amount_at},
    world::TableStore,
};
use bad_econ_compute::{
    Device,
    storage::{
        tiles::Words,
        words::{lt, minus, plus},
    },
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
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
        let target = input.segments.target(row);
        let cell = cell_word(input.column, input.base, input.stride, target, 0u32);
        let held = amount_at(&input.table, cell, comptime!(input.column));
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
        set_amount_at(
            &mut input.table,
            &mut input.faults,
            cell,
            comptime!(input.column),
            posted,
        );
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
            Posting::Lowest => Extreme::Lowest.post(device, self, posted),
            Posting::Highest => Extreme::Highest.post(device, self, posted),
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
        dispatch(
            device,
            scatter_amounts,
            Tiling::items(posted.stream.capacity),
            ScatterInputLaunch {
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
