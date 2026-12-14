use super::{TableStore, World};
use crate::{
    fault::{ArithmeticOverflow, FaultId, Faults, FaultsLaunch},
    system,
    table::{Column, ColumnId, ColumnMarker, ColumnSpan},
};
use anyhow::{Context, Result};
use bad_econ_compute::{
    gpu::device::WordRange,
    parallel::workgroup::{TickTree, WorkgroupTree},
    storage::{
        layout::TICK_WORDS,
        tiles::Words,
        words::{Ticks, plus, ticks, zero},
    },
    system::{AsBufferArg, Config, ITEMS, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[derive(CubeType, CubeLaunch)]
struct ColumnSumInput {
    table: Words,
    partial: Words,
    faults: Faults,
    base: u32,
    stride: u32,
    rows: u32,
    groups: u32,
    target: u32,
    #[cube(comptime)]
    span: ColumnSpan,
}

#[system(threads)]
fn sum_column(input: Config<ColumnSumInput>, members: Members) {
    let input = input.value;
    let mut partial = input.partial;
    let outer = members.group / input.groups;
    let block = members.group % input.groups;
    let row = block * members.width + members.unit;
    let mut tree = TickTree::new(zero(), &members);
    let mut total = zero();
    if outer < comptime!(input.span.outer) && row < input.rows {
        for inner in 0..comptime!(input.span.inner) {
            let key = outer * comptime!(input.span.inner) + inner;
            let at = input.base
                + (comptime!(input.span.start) + key * comptime!(input.span.words)) * input.stride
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
        let mut faults = input.faults;
        faults.raise(
            comptime!(FaultId::of::<ArithmeticOverflow>()),
            !tree.faults.is_empty(),
        );
        partial.set_amount(
            input.target + members.group * comptime!(TICK_WORDS as u32),
            tree.values[0],
        );
    }
}

#[derive(CubeType, CubeLaunch)]
struct PartialSumInput {
    partial: Words,
    faults: Faults,
    source: u32,
    target: u32,
    channels: u32,
    blocks: u32,
    groups: u32,
}

#[system(threads)]
fn sum_partials(input: Config<PartialSumInput>, members: Members) {
    let input = input.value;
    let mut partial = input.partial;
    let channel = members.group / input.groups;
    let at = (members.group % input.groups) * members.width + members.unit;
    let mut value = zero();
    if channel < input.channels && at < input.blocks {
        value = partial
            .amount(input.source + (channel * input.blocks + at) * comptime!(TICK_WORDS as u32));
    }
    let mut tree = TickTree::new(value, &members);
    WorkgroupTree::reduce::<TickTree>(&mut tree, &members);
    if members.unit == 0 && channel < input.channels {
        let mut faults = input.faults;
        faults.raise(
            comptime!(FaultId::of::<ArithmeticOverflow>()),
            !tree.faults.is_empty(),
        );
        partial.set_amount(
            input.target + members.group * comptime!(TICK_WORDS as u32),
            tree.values[0],
        );
    }
}

pub(super) struct ColumnTotals {
    pub words: CubeTensor,
    pub start: usize,
    pub channels: usize,
}

impl ColumnTotals {
    fn over(world: &World, table: &TableStore, span: ColumnSpan) -> Self {
        let device = &world.device;
        let faults = || FaultsLaunch::bound(world.faults.buffer_arg(), world.fault_kinds.clone());
        let width = device.workgroup() as usize;
        let channels = span.outer as usize;
        let mut blocks = table.rows.max(1).div_ceil(width);
        let levels = std::iter::successors(Some(blocks), |&blocks| {
            (blocks > 1).then(|| blocks.div_ceil(width))
        })
        .collect::<Vec<_>>();
        let words = device.empty(levels.iter().sum::<usize>() * channels * TICK_WORDS);
        dispatch::<_, ColumnSumInput>(
            device,
            sum_column,
            Tiling::whole(ITEMS, channels * blocks * width, width as u32),
            |_| ColumnSumInputLaunch {
                table: table.buffer.buffer_arg(),
                partial: words.buffer_arg(),
                faults: faults(),
                base: table.base as u32,
                stride: table.stride as u32,
                rows: table.rows as u32,
                groups: blocks as u32,
                target: 0,
                span,
            },
        );
        let start = levels.iter().skip(1).fold(0, |source, &groups| {
            let target = source + blocks * channels * TICK_WORDS;
            dispatch::<_, PartialSumInput>(
                device,
                sum_partials,
                Tiling::whole(ITEMS, channels * groups * width, width as u32),
                |_| PartialSumInputLaunch {
                    partial: words.buffer_arg(),
                    faults: faults(),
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

struct ColumnSum {
    column: ColumnId,
    keys: Vec<u64>,
}

pub struct ColumnSums {
    sums: Vec<ColumnSum>,
}

impl ColumnSums {
    pub fn keys<C: ColumnMarker>(&self) -> &[u64] {
        self.sums
            .iter()
            .find(|sum| sum.column == C::ID)
            .map(|sum| sum.keys.as_slice())
            .unwrap_or_else(|| panic!("{}::{} was not summed", C::ID.table, C::ID.name))
    }

    pub fn total<C: ColumnMarker>(&self) -> Result<u64> {
        self.keys::<C>()
            .iter()
            .try_fold(0u64, |total, &sum| total.checked_add(sum))
            .with_context(|| format!("the total of {}::{} overflows", C::ID.table, C::ID.name))
    }
}

impl World {
    pub fn sum_columns(&self, columns: &[ColumnId]) -> Result<ColumnSums> {
        let totals = columns
            .iter()
            .map(|&column| self.column_totals(column))
            .collect::<Vec<_>>();
        let words = self
            .device
            .read_batch(totals.iter().map(|total| WordRange {
                tensor: &total.words,
                start: total.start,
                words: total.channels * TICK_WORDS,
            }))?;
        Ok(ColumnSums {
            sums: columns
                .iter()
                .zip(words)
                .map(|(&column, words)| ColumnSum {
                    column,
                    keys: words.chunks_exact(TICK_WORDS).map(Ticks::decode).collect(),
                })
                .collect(),
        })
    }

    pub(super) fn column_totals(&self, column: ColumnId) -> ColumnTotals {
        let table = self.table(column.table);
        ColumnTotals::over(self, table, table.layout.span(column))
    }
}
