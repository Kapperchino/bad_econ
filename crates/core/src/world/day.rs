use super::{World, lifecycle::Population, totals::ColumnTotals};
use crate::{
    policy::QuantityColumns,
    schedule::{CompiledSchedule, Pace},
    system,
    table::{ColumnId, ColumnSpan},
};
use anyhow::{Context, Result, anyhow};
use bad_econ_compute::{
    gpu::device::WordRange,
    storage::{
        layout::{TICK_WORDS, decode},
        tiles::Words,
    },
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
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

const LONGEST_STRIDE: u32 = 64;

struct Tally {
    day: u32,
    totals: BTreeMap<ColumnId, ColumnTotals>,
}

struct DaySums {
    day: u32,
    sums: BTreeMap<ColumnId, Vec<u64>>,
}

impl DaySums {
    fn summed(&self, columns: &[ColumnId]) -> Result<Vec<u64>> {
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

    fn balanced(
        &self,
        quantity: &'static str,
        columns: &QuantityColumns,
        opening: &[u64],
    ) -> Result<QuantityTotal> {
        let held = self.summed(&columns.held)?;
        let produced = self.summed(&columns.produced)?;
        let consumed = self.summed(&columns.consumed)?;
        let at = |values: &[u64], key: usize| u128::from(values.get(key).copied().unwrap_or(0));
        (0..held.len())
            .find(|&key| {
                at(opening, key) + at(&produced, key) != at(&held, key) + at(&consumed, key)
            })
            .map_or(Ok(()), |key| {
                Err(anyhow!(
                    "day {}: {quantity}[{key}] opened at {}, produced {}, consumed {} but holds {}",
                    self.day,
                    at(opening, key),
                    at(&produced, key),
                    at(&consumed, key),
                    held[key]
                ))
            })?;
        Ok(QuantityTotal { quantity, held })
    }
}

#[derive(CubeType, CubeLaunch)]
struct TransferInput {
    source: Words,
    target: Words,
    start: u32,
    words: u32,
}

#[system(threads)]
fn transfer_words(input: Config<TransferInput>, members: Members) {
    let input = input.value;
    let mut target = input.target;
    let item = members.item;
    if item < input.words {
        target.set(input.start + item, input.source.get(input.start + item));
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
        dispatch(&self.device, transfer_words, Tiling::items(words), {
            TransferInputLaunch {
                source: source.buffer_arg(),
                target: target.buffer_arg(),
                start: (span.start as usize * stride) as u32,
                words: words as u32,
            }
        });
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

    fn tally(&self, columns: impl IntoIterator<Item = ColumnId>) -> Tally {
        Tally {
            day: self.moment.day,
            totals: columns
                .into_iter()
                .map(|column| (column, self.column_totals(column)))
                .collect(),
        }
    }

    fn read_tallies(&self, tallies: &[Tally]) -> Result<Vec<DaySums>> {
        let ranges = tallies.iter().flat_map(|tally| {
            tally.totals.values().map(|total| WordRange {
                tensor: &total.words,
                start: total.start,
                words: total.channels * TICK_WORDS,
            })
        });
        let mut read = self.device.read_batch(ranges)?.into_iter();
        Ok(tallies
            .iter()
            .map(|tally| DaySums {
                day: tally.day,
                sums: tally
                    .totals
                    .keys()
                    .copied()
                    .zip(read.by_ref().map(|words| decode(&words)))
                    .collect(),
            })
            .collect())
    }

    pub fn totals(&self) -> Result<Vec<QuantityTotal>> {
        let held = self.policies.conserved.values();
        let columns = held
            .flat_map(|quantity| quantity.held.iter().copied())
            .collect::<BTreeSet<_>>();
        let sums = self.read_tallies(&[self.tally(columns)])?;
        self.policies
            .conserved
            .iter()
            .flat_map(|(&quantity, columns)| {
                sums.iter().map(move |day| {
                    Ok(QuantityTotal {
                        quantity,
                        held: day.summed(&columns.held)?,
                    })
                })
            })
            .collect()
    }

    fn audit(&self, opening: &[QuantityTotal], sums: &DaySums) -> Result<DayReport> {
        let totals = self
            .policies
            .conserved
            .iter()
            .map(|(&quantity, columns)| {
                let opening = opening
                    .iter()
                    .find(|total| total.quantity == quantity)
                    .map(|total| total.held.as_slice())
                    .unwrap_or_default();
                sums.balanced(quantity, columns, opening)
            })
            .collect::<Result<Vec<_>>>()?;
        let metrics = self
            .policies
            .observed
            .iter()
            .map(|(&metric, &column)| Ok((metric, sums.summed(&[column])?.iter().sum())))
            .collect::<Result<BTreeMap<_, _>>>()?;
        Ok(DayReport {
            day: sums.day + 1,
            totals,
            metrics,
        })
    }

    fn settle(&self, tallies: &[Tally]) -> Result<DayReport> {
        self.read_tallies(tallies)?
            .iter()
            .try_fold(self.report.clone(), |report, sums| {
                self.audit(&report.totals, sums)
            })
    }

    fn rebase(&mut self, renewed: &BTreeSet<&'static str>) {
        let changed = std::mem::take(&mut self.changed);
        self.changed = self
            .tables
            .iter()
            .flat_map(|(name, table)| {
                let spans = table.layout.spans().iter().map(|span| span.column);
                spans.filter(|column| renewed.contains(name) || changed.contains(column))
            })
            .collect();
        let mut audited = std::mem::take(&mut self.audited);
        self.audited = self
            .tables
            .iter()
            .map(|(&name, table)| {
                let kept = audited
                    .remove(name)
                    .filter(|buffer| buffer.meta.num_elements() == table.words());
                (
                    name,
                    kept.unwrap_or_else(|| self.device.empty(table.words())),
                )
            })
            .collect();
        self.copy_audited(Direction::Save);
        self.changed = changed;
        self.audited_identities = self.identities.clone();
    }

    pub fn open(&mut self) -> Result<()> {
        self.stamp_unidentified();
        self.rebase(&self.tables.keys().copied().collect());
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
            .and_then(|lifecycle| {
                self.check()?;
                let tally = self.tally(self.policies.tallied());
                self.settle(&[tally]).map(|report| (lifecycle, report))
            });
        self.schedule = Some(schedule);
        match outcome {
            Ok((lifecycle, report)) => {
                let renewed = std::mem::take(&mut self.retired).into_keys().collect();
                self.report = report;
                self.moment.day += 1;
                match lifecycle {
                    Population::Unchanged => self.copy_audited(Direction::Save),
                    Population::Changed => self.rebase(&renewed),
                }
                Ok(&self.report)
            }
            Err(error) => {
                self.rewind();
                Err(error)
            }
        }
    }

    fn pace(&self) -> Pace {
        let schedule = self.schedule.as_ref();
        match (
            self.lifecycle.as_slice(),
            schedule.map(CompiledSchedule::pace),
        ) {
            ([], Some(pace)) => pace,
            _ => Pace::Stepwise,
        }
    }

    fn each_day(&mut self, days: u32) -> Result<()> {
        (0..days).try_for_each(|_| self.advance().map(|_| ()))
    }

    fn unchecked_days(&mut self, schedule: &CompiledSchedule, days: u32) -> Result<DayReport> {
        let tallies = (0..days)
            .map(|_| {
                self.reset();
                schedule.run(self)?;
                let tally = self.tally(self.policies.tallied());
                self.moment.day += 1;
                Ok(tally)
            })
            .collect::<Result<Vec<_>>>()?;
        self.check()?;
        self.settle(&tallies)
    }

    fn stride(&mut self, days: u32) -> Result<()> {
        let opening = self.moment;
        let schedule = self
            .schedule
            .take()
            .context("open the world before advancing it")?;
        let outcome = self.unchecked_days(&schedule, days);
        self.schedule = Some(schedule);
        match outcome {
            Ok(report) => {
                self.report = report;
                self.copy_audited(Direction::Save);
                Ok(())
            }
            Err(_) => {
                self.rewind();
                self.moment = opening;
                self.each_day(days)
            }
        }
    }

    pub fn run(&mut self, days: u32) -> Result<&DayReport> {
        match self.pace() {
            Pace::Stepwise => self.each_day(days),
            Pace::Strides => (0..days)
                .step_by(LONGEST_STRIDE as usize)
                .try_for_each(|day| self.stride(LONGEST_STRIDE.min(days - day))),
        }?;
        Ok(&self.report)
    }
}
