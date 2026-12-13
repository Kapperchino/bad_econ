use super::{World, totals::ColumnTotals};
use crate::{
    policy::QuantityColumns,
    table::{ColumnId, ColumnSpan},
};
use anyhow::{Context, Result, anyhow};
use bad_econ_compute::{
    storage::{layout::TICK_WORDS, tiles::Words},
    system::{AsBufferArg, ITEMS, Kernel, Members, Partitioning, System, Tiling},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantityTotal {
    pub quantity: &'static str,
    pub held: Vec<u64>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DayReport {
    pub day: u32,
    pub totals: Vec<QuantityTotal>,
    pub metrics: BTreeMap<&'static str, u64>,
}

#[derive(CubeType, CubeLaunch)]
struct TransferInput {
    source: Words,
    target: Words,
    start: u32,
    words: u32,
}

struct TransferWords;

#[cube]
impl Kernel for TransferWords {
    type Input = TransferInput;

    fn execute(input: TransferInput, space: &Partitioning) {
        let mut target = input.target;
        for group in space {
            for unit in &group {
                let item = Members::of(space, &unit).item;
                if item < input.words {
                    target.set(input.start + item, input.source.get(input.start + item));
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Direction {
    Save,
    Restore,
}

impl World {
    fn transfer(&self, source: &CubeTensor, target: &CubeTensor, span: ColumnSpan, stride: usize) {
        let words = span.row_words() as usize * stride;
        TransferWords::launch_tiled(
            &self.device,
            Tiling::whole(ITEMS, words, self.device.workgroup()),
            |_| TransferInputLaunch {
                source: source.buffer_arg(),
                target: target.buffer_arg(),
                start: (span.start as usize * stride) as u32,
                words: words as u32,
            },
        );
    }

    pub(super) fn copy_audited(&self, direction: Direction) {
        self.audited.iter().for_each(|(&name, audited)| {
            let table = self.table(name);
            let (source, target) = match direction {
                Direction::Save => (table.owned(), audited),
                Direction::Restore => (audited, table.owned()),
            };
            table
                .layout
                .spans()
                .iter()
                .filter(|span| self.changed.contains(&span.column))
                .for_each(|&span| self.transfer(source, target, span, table.stride));
        });
    }

    fn summed(&self, columns: &[ColumnId]) -> Vec<ColumnTotals> {
        columns
            .iter()
            .map(|&column| self.column_totals(column))
            .collect()
    }

    fn read_totals(&self, totals: &[ColumnTotals]) -> Result<Vec<u64>> {
        totals.iter().try_fold(Vec::new(), |mut sums, total| {
            let words =
                self.device
                    .read_range(&total.words, total.start, total.channels * TICK_WORDS)?;
            sums.resize(sums.len().max(total.channels), 0u64);
            words
                .chunks_exact(TICK_WORDS)
                .zip(sums.iter_mut())
                .try_for_each(|(words, sum)| {
                    let value = u64::from(words[0]) | u64::from(words[1]) << u32::BITS;
                    *sum = sum
                        .checked_add(value)
                        .context("an audited total overflows")?;
                    Ok::<_, anyhow::Error>(())
                })?;
            Ok(sums)
        })
    }

    pub fn totals(&self) -> Result<Vec<QuantityTotal>> {
        self.policies
            .conserved
            .iter()
            .map(|(&quantity, columns)| {
                Ok(QuantityTotal {
                    quantity,
                    held: self.read_totals(&self.summed(&columns.held))?,
                })
            })
            .collect()
    }

    fn balanced(
        &self,
        quantity: &'static str,
        columns: &QuantityColumns,
        opening: &[u64],
    ) -> Result<QuantityTotal> {
        let held = self.read_totals(&self.summed(&columns.held))?;
        let produced = self.read_totals(&self.summed(&columns.produced))?;
        let consumed = self.read_totals(&self.summed(&columns.consumed))?;
        let at = |values: &[u64], key: usize| u128::from(values.get(key).copied().unwrap_or(0));
        (0..held.len())
            .find(|&key| {
                at(opening, key) + at(&produced, key) != at(&held, key) + at(&consumed, key)
            })
            .map_or(Ok(()), |key| {
                Err(anyhow!(
                    "day {}: {quantity}[{key}] opened at {}, produced {}, consumed {} but holds {}",
                    self.moment.day,
                    at(opening, key),
                    at(&produced, key),
                    at(&consumed, key),
                    held[key]
                ))
            })?;
        Ok(QuantityTotal { quantity, held })
    }

    pub(super) fn audit(&self) -> Result<DayReport> {
        self.check()?;
        let totals = self
            .policies
            .conserved
            .iter()
            .map(|(&quantity, columns)| {
                let opening = self
                    .report
                    .totals
                    .iter()
                    .find(|total| total.quantity == quantity)
                    .map(|total| total.held.as_slice())
                    .unwrap_or_default();
                self.balanced(quantity, columns, opening)
            })
            .collect::<Result<Vec<_>>>()?;
        let metrics = self
            .policies
            .observed
            .iter()
            .map(|(&metric, &column)| {
                let sums = self.read_totals(&self.summed(&[column]))?;
                Ok((metric, sums.iter().sum()))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        Ok(DayReport {
            day: self.moment.day + 1,
            totals,
            metrics,
        })
    }

    pub fn open(&mut self) -> Result<()> {
        let everything = self
            .tables
            .values()
            .flat_map(|table| table.layout.spans())
            .map(|span| span.column)
            .collect::<BTreeSet<_>>();
        let changed = std::mem::replace(&mut self.changed, everything);
        self.audited = self
            .tables
            .iter()
            .map(|(&name, table)| (name, self.device.empty(table.words())))
            .collect();
        self.copy_audited(Direction::Save);
        self.changed = changed;
        self.report = DayReport {
            day: self.moment.day,
            totals: self.totals()?,
            metrics: BTreeMap::new(),
        };
        Ok(())
    }

    pub fn advance(&mut self) -> Result<&DayReport> {
        let schedule = self
            .schedule
            .take()
            .context("open the world before advancing it")?;
        self.reset();
        let outcome = schedule
            .run(self)
            .and_then(|()| self.commit())
            .and_then(|lifecycle| self.audit().map(|report| (lifecycle, report)));
        self.schedule = Some(schedule);
        match outcome {
            Ok((lifecycle, report)) => {
                self.retired.clear();
                self.report = report;
                self.moment.day += 1;
                match lifecycle {
                    super::lifecycle::Population::Unchanged => self.copy_audited(Direction::Save),
                    super::lifecycle::Population::Changed => {
                        let report = std::mem::take(&mut self.report);
                        self.open()?;
                        self.report = report;
                    }
                }
                Ok(&self.report)
            }
            Err(error) => {
                self.rewind();
                Err(error)
            }
        }
    }
}
