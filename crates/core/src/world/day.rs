use super::{ColumnSums, Recorder, Rewound, Scope, World, recorded, totals::Tally};
use crate::{
    policy::QuantityColumns,
    schedule::{CompiledSchedule, Pace},
};
use anyhow::{Context, Result, anyhow};
use bad_econ_compute::gpu::ledger;
use std::collections::BTreeMap;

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

enum Attempt {
    Finished,
    Outgrown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Balance {
    pub quantity: &'static str,
    pub key: usize,
}

struct Books<'a> {
    opening: &'a [u64],
    held: Vec<u64>,
    produced: Vec<u64>,
    consumed: Vec<u64>,
}

fn booked(values: &[u64], key: usize) -> i128 {
    i128::from(values.get(key).copied().unwrap_or(0))
}

impl<'a> Books<'a> {
    fn of(sums: &ColumnSums, columns: &QuantityColumns, opening: &'a [u64]) -> Result<Self> {
        Ok(Self {
            opening,
            held: sums.summed(&columns.held)?,
            produced: sums.summed(&columns.produced)?,
            consumed: sums.summed(&columns.consumed)?,
        })
    }

    fn surplus(&self, key: usize) -> i128 {
        booked(&self.held, key) + booked(&self.consumed, key)
            - booked(self.opening, key)
            - booked(&self.produced, key)
    }
}

fn balanced(
    sums: &ColumnSums,
    quantity: &'static str,
    columns: &QuantityColumns,
    opening: &[u64],
) -> Result<QuantityTotal> {
    let books = Books::of(sums, columns, opening)?;
    (0..books.held.len())
        .find(|&key| books.surplus(key) != 0)
        .map_or(Ok(()), |key| {
            Err(anyhow!(
                "day {}: {quantity}[{key}] opened at {}, produced {}, consumed {} but holds {}",
                sums.day,
                booked(opening, key),
                booked(&books.produced, key),
                booked(&books.consumed, key),
                books.held[key]
            ))
        })?;
    Ok(QuantityTotal {
        quantity,
        held: books.held,
    })
}

fn opened<'a>(totals: &'a [QuantityTotal], quantity: &str) -> &'a [u64] {
    let total = totals.iter().find(|total| total.quantity == quantity);
    total.map_or(&[], |total| total.held.as_slice())
}

impl World {
    pub fn totals(&self) -> Result<Vec<QuantityTotal>> {
        let conserved = &self.policies.conserved;
        let held = conserved.values().flat_map(|quantity| &quantity.held);
        let sums = self.sum_columns(&held.copied().collect::<Vec<_>>())?;
        conserved
            .iter()
            .map(|(&quantity, columns)| {
                Ok(QuantityTotal {
                    quantity,
                    held: sums.summed(&columns.held)?,
                })
            })
            .collect()
    }

    pub(super) fn balances(&self) -> Result<BTreeMap<Balance, i128>> {
        let opening = &self.report.totals;
        let columns = self.policies.tallied().into_iter().collect::<Vec<_>>();
        let sums = self.sum_columns(&columns)?;
        let conserved = self.policies.conserved.iter();
        conserved.filter(|_| !opening.is_empty()).try_fold(
            BTreeMap::new(),
            |mut balances, (&quantity, columns)| {
                let books = Books::of(&sums, columns, opened(opening, quantity))?;
                balances.extend(
                    (0..books.held.len())
                        .map(|key| (Balance { quantity, key }, books.surplus(key))),
                );
                Ok(balances)
            },
        )
    }

    fn audit(&self, opening: &[QuantityTotal], sums: &ColumnSums) -> Result<DayReport> {
        let totals = self
            .policies
            .conserved
            .iter()
            .map(|(&quantity, columns)| {
                balanced(sums, quantity, columns, opened(opening, quantity))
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

    pub fn inspect_turn(&mut self) -> Result<super::Recording> {
        super::Recording::of(self, super::Lens::default().faults().timed(), |world| {
            world.advance().map(drop)
        })
    }

    pub(crate) fn evaluate(&mut self, columns: &[crate::table::ColumnId]) -> Result<()> {
        let schedule = self
            .schedule
            .take()
            .context("open the world before evaluating a projection")?;
        let outcome = schedule.evaluate(self, columns).and_then(|()| self.check());
        self.schedule = Some(schedule);
        match outcome {
            Ok(()) => Ok(()),
            Err(error) => match self.rewind()? {
                Rewound::Roomier => self.evaluate(columns),
                Rewound::Alike => Err(error),
            },
        }
    }

    pub fn execution_plan(&self) -> Result<String> {
        self.schedule()
            .map(|schedule| schedule.explain_execution(self))
            .context("open the world before inspecting it")
    }

    pub fn advance(&mut self) -> Result<&DayReport> {
        let meter = self.device.meter.clone();
        let day = self.moment.day + 1;
        let attempt = || self.attempt_day();
        match meter.within(ledger::Scope::Day, || format!("day {day}"), attempt)? {
            Attempt::Finished => Ok(&self.report),
            Attempt::Outgrown => self.advance(),
        }
    }

    fn attempt_day(&mut self) -> Result<Attempt> {
        let schedule = self
            .schedule
            .take()
            .context("open the world before advancing it")?;
        let resets = || "daily resets".to_string();
        let reset = |world: &mut Self| {
            world.reset();
            Ok(())
        };
        let outcome = recorded(self, Scope::Stage, resets, reset)
            .and_then(|()| schedule.run(self))
            .and_then(|()| {
                let name = || "births and deaths".to_string();
                recorded(self, Scope::Stage, name, Self::commit)
            })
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
                Ok(Attempt::Finished)
            }
            Err(error) => match self.rewind()? {
                Rewound::Roomier => Ok(Attempt::Outgrown),
                Rewound::Alike => Err(error),
            },
        }
    }

    fn pace(&self) -> Pace {
        match (
            self.lifecycle.as_slice(),
            self.schedule().map(CompiledSchedule::pace),
            Recorder::on(&self.device),
        ) {
            ([], Some(pace), None) => pace,
            _ => Pace::Stepwise,
        }
    }

    fn each_day(&mut self, days: u32) -> Result<()> {
        (0..days).try_for_each(|_| self.advance().map(|_| ()))
    }

    fn unchecked_days(&mut self, schedule: &CompiledSchedule, days: u32) -> Result<DayReport> {
        let meter = self.device.meter.clone();
        let tallies = (0..days).try_fold(Vec::with_capacity(days as usize), |mut tallies, _| {
            let day = self.moment.day + 1;
            let ran = meter.within(
                ledger::Scope::Day,
                || format!("day {day}"),
                || {
                    self.reset();
                    schedule.run(self)
                },
            );
            ran?;
            let tally = self.tally_after(self.policies.tallied(), tallies.last());
            self.moment.day += 1;
            tallies.push(tally);
            Ok::<_, anyhow::Error>(tallies)
        })?;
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
