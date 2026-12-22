use crate::tables::{Actor, Firm, LedgerCell, extents, logical_cells};
use anyhow::{Result, anyhow};
use bad_econ_compute::storage::layout::{TICK_WORDS, decode};
use bad_econ_core::{
    table::TableName,
    world::{Plot, TableStore, Version, World},
};
use bad_econ_domain::{ColumnIndex, Scenario};
use std::ops::Range;

pub const FIRM_ALIGNMENT: usize = 256;

pub fn state_capacity(count: usize) -> usize {
    let growth = (count / 64).next_power_of_two().clamp(64, 16_384);
    (count + growth).next_multiple_of(growth)
}

pub fn ledger_plots(scenario: &Scenario, actors: usize, capacity: usize) -> [Plot; 2] {
    let extents = extents(scenario.layout());
    let origin = scenario.population_rows() / FIRM_ALIGNMENT * FIRM_ALIGNMENT;
    [
        Plot::of::<Actor>(&extents, actors).holding(capacity),
        Plot::of::<Firm>(&extents, actors - origin)
            .holding(capacity - origin)
            .from_row(origin),
    ]
}

pub fn ledger_ticks(scenario: &Scenario, actors: usize) -> usize {
    let plots = ledger_plots(scenario, actors, actors);
    plots.iter().map(Plot::words).sum::<usize>() / TICK_WORDS
}

pub struct StoredColumn {
    origin: usize,
    words: Range<usize>,
}

impl StoredColumn {
    pub fn held(&self, rows: &Range<usize>) -> Range<usize> {
        let word = |row: usize| self.words.start + row.saturating_sub(self.origin) * TICK_WORDS;
        word(rows.start)..word(rows.end)
    }
}

pub struct LedgerMap<'a> {
    actors: &'a TableStore,
    firms: &'a TableStore,
}

impl<'a> LedgerMap<'a> {
    pub fn of(world: &'a World, version: Version) -> Result<Self> {
        Ok(Self {
            actors: world.located(version, Actor::NAME)?,
            firms: world.located(version, Firm::NAME)?,
        })
    }

    fn cells(&self) -> Vec<LedgerCell> {
        logical_cells(&self.actors.layout, &self.firms.layout)
    }

    fn stored(&self, cell: LedgerCell) -> StoredColumn {
        let table = match cell.column.table {
            Firm::NAME => self.firms,
            _ => self.actors,
        };
        StoredColumn {
            origin: table.origin,
            words: table.strip(cell.column, cell.key),
        }
    }

    pub fn column(&self, column: ColumnIndex) -> StoredColumn {
        self.stored(self.cells()[column.get()])
    }

    pub fn store(&self, values: &[u64]) -> Result<Vec<u32>> {
        let rows = self.actors.rows;
        let end = self.firms.region().end;
        let cells = self.cells();
        let (columns, balances) = values.split_at(cells.len() * rows);
        let stored = || {
            cells
                .iter()
                .map(|&cell| self.stored(cell))
                .zip(columns.chunks_exact(rows))
        };
        stored()
            .position(|(column, values)| values[..column.origin].iter().any(|&value| value != 0))
            .map_or(Ok(()), |field| {
                Err(anyhow!("a household holds firm-only column {field}"))
            })?;
        let mut words = vec![0; end];
        stored().for_each(|(column, values)| {
            words[column.words].copy_from_slice(bytemuck::cast_slice(&values[column.origin..]));
        });
        words.extend_from_slice(bytemuck::cast_slice(balances));
        Ok(words)
    }

    pub fn load(&self, words: &[u32]) -> Vec<u64> {
        let mut values = Vec::with_capacity(words.len() / TICK_WORDS);
        self.cells().into_iter().for_each(|cell| {
            let StoredColumn {
                origin,
                words: held,
            } = self.stored(cell);
            values.resize(values.len() + origin, 0);
            values.extend(decode(&words[held]));
        });
        values.extend(decode(&words[self.firms.region().end..]));
        values
    }
}
