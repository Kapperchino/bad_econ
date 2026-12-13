use super::{TableStore, World};
use crate::table::{ColumnId, ColumnSpan};
use bad_econ_compute::{
    Device,
    parallel::workgroup::{TickTree, WorkgroupTree},
    storage::{
        layout::TICK_WORDS,
        tiles::Words,
        words::{plus, ticks, zero},
    },
    system::{AsBufferArg, ITEMS, Kernel, Members, Partitioning, System, Tiling},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[derive(CubeType, CubeLaunch)]
struct ColumnSumInput {
    table: Words,
    partial: Words,
    stride: u32,
    rows: u32,
    groups: u32,
    target: u32,
    #[cube(comptime)]
    span: ColumnSpan,
}

struct ColumnSum;

#[cube]
impl Kernel for ColumnSum {
    type Input = ColumnSumInput;

    fn execute(input: ColumnSumInput, space: &Partitioning) {
        let mut partial = input.partial;
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let outer = members.group / input.groups;
                let block = members.group % input.groups;
                let row = block * members.width + members.unit;
                let mut tree = TickTree::new(zero(), &members);
                let mut total = zero();
                if outer < comptime!(input.span.outer) && row < input.rows {
                    for inner in 0..comptime!(input.span.inner) {
                        let key = outer * comptime!(input.span.inner) + inner;
                        let at = (comptime!(input.span.start) + key * comptime!(input.span.words))
                            * input.stride
                            + row * comptime!(input.span.words);
                        let value = match comptime!(input.span.words) {
                            1 => ticks(input.table.get(at), 0),
                            _ => input.table.amount(at),
                        };
                        let sum = plus(total, value);
                        tree.faults.insert(sum.faults);
                        total = sum.value;
                    }
                }
                tree.values[members.unit as usize] = total;
                WorkgroupTree::reduce::<TickTree>(&mut tree, &members);
                if members.unit == 0 && outer < comptime!(input.span.outer) {
                    partial.set_amount(
                        input.target + members.group * comptime!(TICK_WORDS as u32),
                        tree.values[0],
                    );
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct PartialSumInput {
    partial: Words,
    source: u32,
    target: u32,
    channels: u32,
    blocks: u32,
    groups: u32,
}

struct PartialSum;

#[cube]
impl Kernel for PartialSum {
    type Input = PartialSumInput;

    fn execute(input: PartialSumInput, space: &Partitioning) {
        let mut partial = input.partial;
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                let channel = members.group / input.groups;
                let at = (members.group % input.groups) * members.width + members.unit;
                let mut value = zero();
                if channel < input.channels && at < input.blocks {
                    value = partial.amount(
                        input.source + (channel * input.blocks + at) * comptime!(TICK_WORDS as u32),
                    );
                }
                let mut tree = TickTree::new(value, &members);
                WorkgroupTree::reduce::<TickTree>(&mut tree, &members);
                if members.unit == 0 && channel < input.channels {
                    partial.set_amount(
                        input.target + members.group * comptime!(TICK_WORDS as u32),
                        tree.values[0],
                    );
                }
            }
        }
    }
}

pub(super) struct ColumnTotals {
    pub words: CubeTensor,
    pub start: usize,
    pub channels: usize,
}

impl ColumnTotals {
    fn over(device: &Device, table: &TableStore, span: ColumnSpan) -> Self {
        let width = device.workgroup() as usize;
        let channels = span.outer as usize;
        let mut blocks = table.rows.max(1).div_ceil(width);
        let levels = std::iter::successors(Some(blocks), |&blocks| {
            (blocks > 1).then(|| blocks.div_ceil(width))
        })
        .collect::<Vec<_>>();
        let words = device.empty(levels.iter().sum::<usize>() * channels * TICK_WORDS);
        ColumnSum::launch_tiled(
            device,
            Tiling::whole(ITEMS, channels * blocks * width, width as u32),
            |_| ColumnSumInputLaunch {
                table: table.owned().buffer_arg(),
                partial: words.buffer_arg(),
                stride: table.stride as u32,
                rows: table.rows as u32,
                groups: blocks as u32,
                target: 0,
                span,
            },
        );
        let start = levels.iter().skip(1).fold(0, |source, &groups| {
            let target = source + blocks * channels * TICK_WORDS;
            PartialSum::launch_tiled(
                device,
                Tiling::whole(ITEMS, channels * groups * width, width as u32),
                |_| PartialSumInputLaunch {
                    partial: words.buffer_arg(),
                    source: source as u32,
                    target: target as u32,
                    channels: channels as u32,
                    blocks: blocks as u32,
                    groups: groups as u32,
                },
            );
            blocks = groups;
            target
        });
        Self {
            words,
            start,
            channels,
        }
    }
}

impl World {
    pub(super) fn column_totals(&self, column: ColumnId) -> ColumnTotals {
        let table = self.table(column.table);
        ColumnTotals::over(&self.device, table, table.layout.span(column))
    }
}
