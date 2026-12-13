use super::segments::{SegmentBuffers, Segments};
use crate::{
    fault::{ArithmeticOverflow, ArithmeticUnderflow, FaultId, FaultKinds, Faults, FaultsLaunch},
    stream::{Counts, FieldSpan, StreamStore},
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
    system::{AsBufferArg, ITEMS, Kernel, Members, Partitioning, System, Tiling},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Posting {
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
    stride: u32,
    #[cube(comptime)]
    column: ColumnSpan,
    #[cube(comptime)]
    posting: Posting,
}

struct ScatterKernel;

#[cube]
impl Kernel for ScatterKernel {
    type Input = ScatterInput;

    fn execute(mut input: ScatterInput, space: &Partitioning) {
        let count = input.segments.count();
        for group in space {
            for unit in &group {
                let row = Members::of(space, &unit).item;
                if row < count && input.segments.tail(row) {
                    let total = input.segments.through(row);
                    let cell = comptime!(input.column.start) * input.stride
                        + input.segments.target(row) * comptime!(TICK_WORDS as u32);
                    let held = input.table.amount(cell);
                    let posted = match comptime!(input.posting) {
                        Posting::Credit => {
                            let sum = plus(held, total);
                            input.faults.raise(
                                comptime!(FaultId::of::<ArithmeticOverflow>()),
                                !sum.faults.is_empty(),
                            );
                            sum.value
                        }
                        Posting::Debit => {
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
        }
    }
}

impl Scatter {
    pub fn run(
        &self,
        device: &Device,
        counts: &Counts,
        table: &TableStore,
        sorted: &StreamStore,
        faults: &CubeTensor,
        kinds: &FaultKinds,
    ) {
        let segments = SegmentBuffers::new(device, counts, sorted, self.target, self.value);
        ScatterKernel::launch_tiled(
            device,
            Tiling::whole(ITEMS, sorted.capacity, device.workgroup()),
            |_| ScatterInputLaunch {
                segments: segments.launch(),
                table: table.owned().buffer_arg(),
                faults: FaultsLaunch::bound(faults.buffer_arg(), kinds.clone()),
                stride: table.stride as u32,
                column: table.layout.span(self.column),
                posting: self.posting,
            },
        );
    }
}
