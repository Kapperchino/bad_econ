use crate::{
    table::{ColumnId, ColumnMarker, ColumnSpan, TableName},
    world::{CellRun, World},
};
use anyhow::{Context, Error, Result};
use std::{fmt, ops::Range, str::FromStr};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Looking {
    #[default]
    Away,
    Closely,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Watch {
    table: String,
    column: Option<String>,
    key: Option<u32>,
    row: usize,
}

impl Watch {
    pub fn row<T: TableName>(row: usize) -> Self {
        Self {
            table: T::NAME.to_string(),
            column: None,
            key: None,
            row,
        }
    }

    pub fn cell<C: ColumnMarker>(row: usize) -> Self {
        Self {
            table: C::ID.table.to_string(),
            column: Some(C::ID.name.to_string()),
            key: None,
            row,
        }
    }

    pub fn key(self, key: u32) -> Self {
        Self {
            key: Some(key),
            ..self
        }
    }

    fn cells(&self, world: &World) -> Result<Vec<Cell>> {
        let Self {
            table: name, row, ..
        } = self;
        let table = world.tables.get(name).with_context(|| {
            let names = world.tables.values().map(|table| table.schema.name);
            let names = names.collect::<Vec<_>>().join(", ");
            format!("no table is named {name}; there are {names}")
        })?;
        (*row < table.rows)
            .then_some(())
            .with_context(|| format!("{name} has {} rows, so none is {row}", table.rows))?;
        let layout = table.schema.logical(&world.extents);
        let wanted = |column: ColumnId| {
            let name = self.column.as_deref();
            name.is_none_or(|name| name == column.name)
        };
        let cells = layout
            .strips()
            .filter(|(span, key)| wanted(span.column) && self.key.is_none_or(|held| held == *key))
            .map(|(span, key)| Cell {
                column: span.column,
                key,
                keys: Keys::of(span),
                row: *row,
            })
            .collect::<Vec<_>>();
        (!cells.is_empty()).then_some(cells).with_context(|| {
            let names = layout.spans().iter().map(|span| span.column.name);
            let names = names.collect::<Vec<_>>().join(", ");
            format!("{self} names no cell; {name} has the columns {names}")
        })
    }
}

impl fmt::Display for Watch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.table)?;
        self.column
            .iter()
            .try_for_each(|column| write!(formatter, "::{column}"))?;
        self.key
            .iter()
            .try_for_each(|key| write!(formatter, "[{key}]"))?;
        write!(formatter, "@{}", self.row)
    }
}

impl FromStr for Watch {
    type Err = Error;

    fn from_str(text: &str) -> Result<Self> {
        let (place, row) = text
            .rsplit_once('@')
            .context("write a watch as Table::column@row, Table::column[key]@row or Table@row")?;
        let keyed = place
            .strip_suffix(']')
            .and_then(|place| place.rsplit_once('['));
        let (place, key) = match keyed {
            Some((place, key)) => (place, Some(key.parse().context("a key is a number")?)),
            None => (place, None),
        };
        let (table, column) = match place.split_once("::") {
            Some((table, column)) => (table, Some(column.to_string())),
            None => (place, None),
        };
        Ok(Self {
            table: table.to_string(),
            column,
            key,
            row: row.parse().context("a row is a number")?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Keys {
    One,
    Several,
}

impl Keys {
    pub fn of(span: &ColumnSpan) -> Self {
        match span.keys() {
            1 => Self::One,
            _ => Self::Several,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Cell {
    pub column: ColumnId,
    pub key: u32,
    pub keys: Keys,
    pub row: usize,
}

impl Cell {
    pub fn words(&self, world: &World) -> Result<Option<Vec<u32>>> {
        let Self {
            column, key, row, ..
        } = *self;
        let table = world.tables.get(column.table);
        let present = table.is_some_and(|table| row < table.rows)
            && world
                .tables
                .homes(column)
                .any(|home| home.layout.holds(column, key));
        let rows = row..row + 1;
        let read = present
            .then(|| world.read_cells(&[CellRun { column, key, rows }]))
            .transpose()?;
        Ok(read.and_then(|runs| runs.into_iter().next()))
    }

    pub fn shown(&self, world: &World, words: &[u32]) -> Option<String> {
        let table = world.tables.get(self.column.table)?;
        let column = table.schema.column(self.column)?;
        Some((column.show)(words))
    }

    pub fn name(&self) -> String {
        match self.keys {
            Keys::One => self.column.name.to_string(),
            Keys::Several => format!("{}[{}]", self.column.name, self.key),
        }
    }
}

impl fmt::Display for Cell {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}::{}@{}",
            self.column.table,
            self.name(),
            self.row
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tally {
    pub column: ColumnId,
    pub key: u32,
    pub rows: Vec<Range<usize>>,
}

impl Tally {
    pub(super) fn totals(tallies: &[&Self], world: &World) -> Result<Vec<u64>> {
        let runs = tallies
            .iter()
            .flat_map(|tally| {
                tally.rows.iter().map(|rows| CellRun {
                    column: tally.column,
                    key: tally.key,
                    rows: rows.clone(),
                })
            })
            .collect::<Vec<_>>();
        let cells = match runs.is_empty() {
            true => Vec::new(),
            false => world.read_cells(&runs)?,
        };
        let mut totals = runs
            .iter()
            .zip(&cells)
            .map(|(run, words)| added_up(words, run.rows.len()));
        Ok(tallies
            .iter()
            .map(|tally| totals.by_ref().take(tally.rows.len()).sum())
            .collect())
    }
}

fn added_up(words: &[u32], rows: usize) -> u64 {
    words
        .chunks_exact((words.len() / rows.max(1)).max(1))
        .map(|cell| {
            cell.iter()
                .rev()
                .fold(0, |value, &word| value << u32::BITS | u64::from(word))
        })
        .sum()
}

impl fmt::Display for Tally {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}[{}]", self.column, self.key)
    }
}

#[derive(Clone, Debug, Default)]
pub struct Lens {
    pub(super) faults: Looking,
    pub(super) contents: Looking,
    pub(super) balances: Looking,
    pub(super) timing: Looking,
    watches: Vec<Watch>,
    pub(super) tallies: Vec<Tally>,
}

impl Lens {
    pub fn faults(self) -> Self {
        Self {
            faults: Looking::Closely,
            ..self
        }
    }

    pub fn contents(self) -> Self {
        Self {
            contents: Looking::Closely,
            ..self
        }
    }

    pub fn balances(self) -> Self {
        Self {
            balances: Looking::Closely,
            ..self
        }
    }

    pub fn timed(self) -> Self {
        Self {
            timing: Looking::Closely,
            ..self
        }
    }

    pub fn watching(mut self, watch: Watch) -> Self {
        self.watches.push(watch);
        self
    }

    pub fn tallying(mut self, tallies: impl IntoIterator<Item = Tally>) -> Self {
        self.tallies.extend(tallies);
        self
    }

    pub(super) fn cells(&self, world: &World) -> Result<Vec<Cell>> {
        let cells = self.watches.iter().map(|watch| watch.cells(world));
        Ok(cells.collect::<Result<Vec<_>>>()?.concat())
    }
}
