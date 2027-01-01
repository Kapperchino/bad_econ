use super::{
    Revisions, TableStore, World,
    incremental::{Action, Subject, Work, record},
};
use crate::{
    fault::{ArithmeticOverflow, FaultId, Faults, FaultsLaunch},
    filter::Log,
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
    system::{AsBufferArg, Config, Journal, Members, Tiling, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

#[derive(CubeType, CubeLaunch)]
struct Previous {
    dirty: Words,
    partial: Words,
}

#[derive(CubeType, CubeLaunch)]
struct ColumnSumInput {
    previous: ComptimeOption<Previous>,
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
    #[comptime]
    let refresh = match &input.previous {
        ComptimeOption::Some(previous) => {
            let dirty = previous.dirty.get(block) != 0;
            if !dirty && members.unit == 0 && outer < comptime!(input.span.outer) {
                let at = members.group * comptime!(TICK_WORDS as u32);
                partial.set_amount(input.target + at, previous.partial.amount(at));
            }
            dirty
        }
        ComptimeOption::None => true.runtime(),
    };
    if refresh {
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

enum Tracking<'a> {
    Snapshot,
    Batch(Option<&'a ColumnTotals>),
}

fn audit(column: ColumnId) -> Journal {
    Journal {
        column,
        watcher: "audit/blocks",
    }
}

struct ColumnTotals {
    blocks: usize,
    log: Option<Arc<Log>>,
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

    fn over(world: &World, table: &TableStore, span: ColumnSpan, tracking: Tracking<'_>) -> Self {
        let device = &world.device;
        let faults = || FaultsLaunch::bound(world.faults.buffer_arg(), world.fault_kinds.clone());
        let width = device.workgroup() as usize;
        let channels = span.outer as usize;
        let workers = (device.cores() * 16 / channels.max(1)).max(1);
        let mut blocks = table.rows.max(1).div_ceil(width).min(workers);
        let (log, previous) = match tracking {
            Tracking::Batch(last)
                if blocks >= 4 && world.tables.partition(span.column).is_none() =>
            {
                let id = audit(span.column);
                let previous = last.and_then(|total| {
                    let log = total.log.as_ref()?;
                    (log.rows == table.rows && table.derived.retained(id, log)).then_some(())?;
                    let dirty = log.dirty(blocks as u32)?;
                    record(
                        world,
                        Subject::Audit(span.column),
                        Action::Audit,
                        || "dirty blocks".into(),
                        blocks,
                        Work::Blocks(dirty),
                    );
                    Some(PreviousLaunch {
                        dirty: dirty.buffer_arg(),
                        partial: total.words.buffer_arg(),
                    })
                });
                let log = Arc::new(Log::blocks(world, table.rows, blocks as u32));
                table.derived.written_log(id, log.clone());
                (Some(log), previous)
            }
            _ => (None, None),
        };
        if previous.is_none() {
            record(
                world,
                Subject::Audit(span.column),
                Action::Audit,
                || "full reduction".into(),
                blocks,
                Work::All,
            );
        }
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
                previous: match previous {
                    Some(previous) => ComptimeOptionArgs::Some(previous),
                    None => ComptimeOptionArgs::None,
                },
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
            blocks: levels[0],
            log,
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
        let columns = columns.into_iter().collect::<BTreeSet<_>>();
        Tally {
            day: self.moment.day,
            totals: columns
                .into_iter()
                .map(|column| {
                    (
                        column,
                        Arc::new(self.column_totals(column, Tracking::Snapshot)),
                    )
                })
                .collect(),
        }
    }

    pub(super) fn tally_after(
        &self,
        columns: impl IntoIterator<Item = ColumnId>,
        previous: Option<&Tally>,
    ) -> Tally {
        let columns = columns.into_iter().collect::<BTreeSet<_>>();
        let current = |column| {
            let last = previous.and_then(|tally| tally.totals.get(&column));
            let known = last.filter(|total| {
                self.tables.partition(column).is_none() && total.version.matches(self, &[column])
            });
            if let Some(total) = known {
                record(
                    self,
                    Subject::Audit(column),
                    Action::Hit,
                    || "audit column".into(),
                    total.blocks,
                    Work::None,
                );
            }
            known.cloned().unwrap_or_else(|| {
                Arc::new(self.column_totals(column, Tracking::Batch(last.map(Arc::as_ref))))
            })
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
        if let Some(last) = tallies.last() {
            for (&column, total) in &last.totals {
                if let Some(log) = &total.log {
                    self.table(column.table)
                        .derived
                        .forget_log(audit(column), log);
                }
            }
        }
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

    fn column_totals(&self, column: ColumnId, tracking: Tracking<'_>) -> ColumnTotals {
        let table = self.home(column);
        ColumnTotals::over(self, table, table.layout.span(column), tracking)
    }
}

#[cfg(test)]
mod tests {
    use crate::table::ColumnMarker;
    use crate::{model, prelude::*};
    use anyhow::Result;

    #[table]
    pub struct Tank {
        water: u64,
    }

    #[model]
    fn fill(tank: &mut Tank) {
        if tank.id().row() == 3 || tank.id().row() == 2050 {
            tank.water += 11u64;
        }
    }

    #[test]
    fn batched_totals_reuse_untouched_blocks_and_reconcile_untracked_writes_on_gpu() -> Result<()> {
        let mut builder = WorldBuilder::default();
        builder.populate::<Tank>(2051, |tanks, row| {
            tanks.set_water(row, (1u64 << 32) + row as u64)
        });
        let world = builder.open(54)?;
        let column = tank::water::ID;
        let opening = world.tally_after([column], None);
        world.play().run(fill);
        let log = opening.totals[&column]
            .log
            .as_ref()
            .expect("watched blocks");
        assert!(
            world
                .table(column.table)
                .derived
                .retained(super::audit(column), log)
        );
        let changed = world.tally_after([column], Some(&opening));
        let expected = world.sum_columns(&[column])?.total::<tank::water>()?;
        world.clear::<Tank>();
        let cleared = world.tally_after([column], Some(&changed));
        let reports = world.read_tallies(&[opening, changed, cleared])?;
        assert_eq!(reports[0].total::<tank::water>()?, expected - 22);
        assert_eq!(reports[1].total::<tank::water>()?, expected);
        assert_eq!(reports[2].total::<tank::water>()?, 0);
        world.check()
    }
}
