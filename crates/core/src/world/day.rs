use super::{Rewound, World, totals::ColumnTotals};
use crate::{
    policy::QuantityColumns,
    schedule::{CompiledSchedule, Pace},
    table::ColumnId,
};
use anyhow::{Context, Result, anyhow};
use bad_econ_compute::{
    gpu::device::WordRange,
    storage::layout::{TICK_WORDS, decode},
};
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

impl World {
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

    pub fn open(&mut self) -> Result<()> {
        self.save()?;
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
            .and_then(|()| {
                self.check()?;
                let tally = self.tally(self.policies.tallied());
                self.settle(&[tally])
            });
        self.schedule = Some(schedule);
        match outcome {
            Ok(report) => {
                self.report = report;
                self.moment.day += 1;
                self.save()?;
                Ok(&self.report)
            }
            Err(error) => match self.rewind()? {
                Rewound::Roomier => self.advance(),
                Rewound::Alike => Err(error),
            },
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
        let schedule = self
            .schedule
            .take()
            .context("open the world before advancing it")?;
        let outcome = self.unchecked_days(&schedule, days);
        self.schedule = Some(schedule);
        match outcome {
            Ok(report) => {
                self.report = report;
                self.save()
            }
            Err(_) => {
                self.rewind()?;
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
