use super::{Revisions, TableStore, World};
use crate::{
    fault::{ArithmeticOverflow, FaultId, Faults, FaultsLaunch},
    system,
    table::{ColumnId, ColumnMarker, ColumnSpan, cell_word},
};
use anyhow::{Context, Result};
use bad_econ_compute::{
    gpu::device::WordRange,
    parallel::workgroup::{TickTree, WorkgroupTree},
    storage::{
        layout::{TICK_WORDS, decode},
        tiles::Words,
        words::{plus, ticks, zero},
    },
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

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
    let mut row = block * members.width + members.unit;
    let mut tree = TickTree::new(zero(), &members);
    let mut total = zero();
    while outer < comptime!(input.span.outer) && row < input.rows {
        for inner in 0..comptime!(input.span.inner) {
            let key = outer * comptime!(input.span.inner) + inner;
            let at = cell_word(input.span, input.base, input.stride, row, key);
            let value = match comptime!(input.span.words) {
                1 => ticks(input.table.get(at), 0),
                _ => input.table.amount(at),
            };
            let sum = plus(total, value);
            tree.faults.insert(sum.faults);
            total = sum.value;
        }
        let stride = input.groups * members.width;
        row += min(stride, input.rows - row);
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

struct ColumnTotals {
    version: Revisions,
    words: CubeTensor,
    start: usize,
    channels: usize,
}

impl ColumnTotals {
    fn range(&self) -> WordRange<'_> {
        WordRange {
            tensor: &self.words,
            start: self.start,
            words: self.channels * TICK_WORDS,
        }
    }

    fn over(world: &World, table: &TableStore, span: ColumnSpan) -> Self {
        let device = &world.device;
        let faults = || FaultsLaunch::bound(world.faults.buffer_arg(), world.fault_kinds.clone());
        let width = device.workgroup() as usize;
        let channels = span.outer as usize;
        let workers = (device.cores() * 16 / channels.max(1)).max(1);
        let mut blocks = table.rows.max(1).div_ceil(width).min(workers);
        let levels = std::iter::successors(Some(blocks), |&blocks| {
            (blocks > 1).then(|| blocks.div_ceil(width))
        })
        .collect::<Vec<_>>();
        let words = device.empty(levels.iter().sum::<usize>() * channels * TICK_WORDS);
        dispatch(
            device,
            sum_column,
            Tiling::whole(channels * blocks * width, width as u32),
            ColumnSumInputLaunch {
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
            dispatch(
                device,
                sum_partials,
                Tiling::whole(channels * groups * width, width as u32),
                PartialSumInputLaunch {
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
            version: Revisions::of(world, &[span.column]),
            words,
            start,
            channels,
        }
    }
}

pub(super) struct Tally {
    day: u32,
    totals: BTreeMap<ColumnId, Arc<ColumnTotals>>,
}

pub struct ColumnSums {
    pub(super) day: u32,
    sums: BTreeMap<ColumnId, Vec<u64>>,
}

impl ColumnSums {
    pub fn keys<C: ColumnMarker>(&self) -> &[u64] {
        self.sums
            .get(&C::ID)
            .unwrap_or_else(|| panic!("{}::{} was not summed", C::ID.table, C::ID.name))
    }

    pub fn total<C: ColumnMarker>(&self) -> Result<u64> {
        self.keys::<C>()
            .iter()
            .try_fold(0u64, |total, &sum| total.checked_add(sum))
            .with_context(|| format!("the total of {}::{} overflows", C::ID.table, C::ID.name))
    }

    pub(super) fn summed(&self, columns: &[ColumnId]) -> Result<Vec<u64>> {
        columns.iter().try_fold(Vec::new(), |mut sums, column| {
            let keys = &self.sums[column];
            sums.resize(sums.len().max(keys.len()), 0u64);
            keys.iter()
                .zip(sums.iter_mut())
                .try_for_each(|(&value, sum)| {
                    *sum = sum
                        .checked_add(value)
                        .context("an audited total overflows")?;
                    Ok::<_, anyhow::Error>(())
                })?;
            Ok(sums)
        })
    }
}

impl World {
    pub(super) fn tally(&self, columns: impl IntoIterator<Item = ColumnId>) -> Tally {
        self.tally_after(columns, None)
    }

    pub(super) fn tally_after(
        &self,
        columns: impl IntoIterator<Item = ColumnId>,
        previous: Option<&Tally>,
    ) -> Tally {
        let columns = columns.into_iter().collect::<BTreeSet<_>>();
        let current = |column| {
            let known = previous
                .and_then(|tally| tally.totals.get(&column))
                .filter(|total| {
                    self.tables.partition(column).is_none()
                        && total.version.matches(self, &[column])
                });
            known
                .cloned()
                .unwrap_or_else(|| Arc::new(self.column_totals(column)))
        };
        Tally {
            day: self.moment.day,
            totals: columns
                .into_iter()
                .map(|column| (column, current(column)))
                .collect(),
        }
    }

    pub(super) fn read_tallies(&self, tallies: &[Tally]) -> Result<Vec<ColumnSums>> {
        let mut slots = BTreeMap::new();
        let mut ranges = Vec::new();
        for total in tallies.iter().flat_map(|tally| tally.totals.values()) {
            slots.entry(Arc::as_ptr(total)).or_insert_with(|| {
                ranges.push(total.range());
                ranges.len() - 1
            });
        }
        let read = self
            .device
            .read_batch(ranges)?
            .into_iter()
            .map(|words| decode(&words))
            .collect::<Vec<_>>();
        Ok(tallies
            .iter()
            .map(|tally| ColumnSums {
                day: tally.day,
                sums: tally
                    .totals
                    .iter()
                    .map(|(&id, total)| (id, read[slots[&Arc::as_ptr(total)]].clone()))
                    .collect(),
            })
            .collect())
    }

    pub fn sum_columns(&self, columns: &[ColumnId]) -> Result<ColumnSums> {
        let mut sums = self.read_tallies(&[self.tally(columns.iter().copied())])?;
        Ok(sums.remove(0))
    }

    fn column_totals(&self, column: ColumnId) -> ColumnTotals {
        let table = self.home(column);
        ColumnTotals::over(self, table, table.layout.span(column))
    }
}
