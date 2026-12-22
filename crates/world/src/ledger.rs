use crate::tables::{Actor, Firm, LedgerCell, extents, logical_cells};
use anyhow::{Result, anyhow};
use bad_econ_compute::storage::layout::{TICK_WORDS, decode};
use bad_econ_core::{
    table::{ColumnId, ColumnSpan, Table, TableName},
    world::{Plot, TableStore, Version, World},
};
use bad_econ_domain::{ColumnIndex, Scenario};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

pub const FIRM_ALIGNMENT: usize = 256;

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
    let [ledger, firms] = ledger_plots(scenario, actors, actors);
    let parts = ledger.part_words(&extents(scenario.layout()), firms.origin);
    (ledger.words() + firms.words() + parts).div_ceil(TICK_WORDS)
}

pub fn ledger_row_words(scenario: &Scenario) -> usize {
    let extents = extents(scenario.layout());
    let schemas = [Actor::schema(), Firm::schema()];
    let words = schemas.map(|schema| schema.layout(&extents).row_words());
    words.iter().sum()
}

pub struct LedgerImage<'a> {
    words: Vec<u32>,
    parted: BTreeMap<(ColumnId, u32), &'a [u32]>,
}

impl LedgerImage<'_> {
    fn write(&self, world: &mut World) {
        world.overwrite::<Actor>(&self.words);
        world.furnish::<Actor>(|column, key| self.parted[&(column, key)]);
    }
}

struct StoredColumn {
    origin: usize,
    span: ColumnSpan,
    words: Range<usize>,
}

pub struct LedgerMap<'a> {
    actors: &'a TableStore,
    firms: &'a TableStore,
    cells: Vec<LedgerCell>,
}

impl<'a> LedgerMap<'a> {
    pub fn of(world: &'a World, version: Version) -> Result<Self> {
        let actors = world.located(version, Actor::NAME)?;
        let firms = world.located(version, Firm::NAME)?;
        Ok(Self {
            actors,
            firms,
            cells: logical_cells(&world.logical::<Actor>(), &firms.layout),
        })
    }

    pub fn cell(&self, column: ColumnIndex) -> LedgerCell {
        self.cells[column.get()]
    }

    fn stored(&self, cell: LedgerCell) -> Option<StoredColumn> {
        [self.actors, self.firms]
            .into_iter()
            .find(|table| table.layout.lists(cell.column))
            .map(|table| StoredColumn {
                origin: table.origin,
                span: table.layout.span(cell.column),
                words: table.strip(cell.column, cell.key),
            })
    }

    pub fn record(world: &mut World, values: &[u64]) -> Result<()> {
        let outgrown = LedgerMap::of(world, Version::Live)?.outgrown(values);
        world.hold_whole(&outgrown);
        let image = LedgerMap::of(world, Version::Live)?.store(values)?;
        image.write(world);
        Ok(())
    }

    fn outgrown(&self, values: &[u64]) -> BTreeSet<ColumnId> {
        let columns = values.chunks_exact(self.actors.rows);
        self.cells
            .iter()
            .zip(columns)
            .filter(|(_, values)| values.iter().fold(0, |all, value| all | value) >> u32::BITS != 0)
            .map(|(cell, _)| cell.column)
            .collect()
    }

    fn store<'v>(&self, values: &'v [u64]) -> Result<LedgerImage<'v>> {
        let rows = self.actors.rows;
        let (columns, balances) = values.split_at(self.cells.len() * rows);
        let cells = || self.cells.iter().zip(columns.chunks_exact(rows));
        let stored = || {
            cells().filter_map(|(&cell, values)| self.stored(cell).map(|column| (column, values)))
        };
        stored()
            .position(|(column, values)| values[..column.origin].iter().any(|&value| value != 0))
            .map_or(Ok(()), |field| {
                Err(anyhow!("a household holds firm-only column {field}"))
            })?;
        let mut words = vec![0; self.firms.region().end];
        stored().for_each(|(column, values)| {
            let values = bytemuck::cast_slice(&values[column.origin..]);
            words[column.words].copy_from_slice(&column.span.packed(values));
        });
        words.extend_from_slice(bytemuck::cast_slice(balances));
        Ok(LedgerImage {
            words,
            parted: cells()
                .filter(|(cell, _)| self.stored(**cell).is_none())
                .map(|(cell, values)| ((cell.column, cell.key), bytemuck::cast_slice(values)))
                .collect(),
        })
    }

    pub fn load(&self, world: &World, version: Version) -> Result<Vec<u64>> {
        let words = world.read_store::<Actor>(version)?;
        let parted = self
            .cells
            .iter()
            .filter(|&&cell| self.stored(cell).is_none())
            .map(|cell| cell.column)
            .collect::<BTreeSet<_>>();
        let parted = parted.into_iter().collect::<Vec<_>>();
        let parted = world.read_columns(version, &parted)?.table::<Actor>();
        let balances = decode(&words[self.firms.region().end..]);
        Ok(self
            .cells
            .iter()
            .flat_map(|&cell| match self.stored(cell) {
                Some(StoredColumn {
                    origin,
                    span,
                    words: held,
                }) => [vec![0; origin], span.amounts(&words[held])].concat(),
                None => decode(parted.cells.strip(cell.column, cell.key)),
            })
            .chain(balances)
            .collect())
    }
}
