use crate::tables::{Actor, Firm, LedgerCell, extents, logical_cells};
use anyhow::{Result, anyhow};
use bad_econ_compute::storage::layout::{TICK_WORDS, decode};
use bad_econ_core::{
    operator::{Excerpt, TickPatch},
    table::{ColumnId, Table, TableName},
    world::{Plot, Strip, TableStore, Version, World},
};
use bad_econ_domain::{ColumnIndex, Scenario, StateValues};
use std::{borrow::Cow, collections::BTreeMap, ops::Range};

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

pub fn ledger_row_limit(scenario: &Scenario) -> usize {
    let [_, firms] = ledger_plots(scenario, scenario.actors(), scenario.actors());
    let unheld = firms.origin
        * Firm::schema()
            .layout(&extents(scenario.layout()))
            .row_words();
    (u32::MAX as usize + unheld) / ledger_row_words(scenario)
}

struct LedgerPlaces {
    rows: usize,
    first_firm: usize,
    starts: BTreeMap<(ColumnId, u32), usize>,
}

impl LedgerPlaces {
    fn of(map: &LedgerMap<'_>) -> Self {
        let cells = map.cells.iter().enumerate();
        Self {
            rows: map.actors.rows,
            first_firm: map.firms.origin,
            starts: cells
                .map(|(field, cell)| ((cell.column, cell.key), field * map.actors.rows))
                .collect(),
        }
    }

    fn end(&self) -> usize {
        self.starts.len() * self.rows
    }

    fn households(&self, column: ColumnId, key: u32) -> Range<usize> {
        let start = self.starts[&(column, key)];
        start..start + self.first_firm
    }

    fn actors(&self, column: ColumnId, key: u32) -> Range<usize> {
        let start = self.starts[&(column, key)];
        start..start + self.rows
    }

    fn firms(&self, column: ColumnId, key: u32) -> Range<usize> {
        self.households(column, key).end..self.actors(column, key).end
    }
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

    pub fn firm_values(&self, world: &World, first: usize) -> Result<StateValues> {
        const BATCH: usize = 1 << 16;
        let places = LedgerPlaces::of(self);
        let mut values = StateValues::zeroed(places.end());
        for table in [self.actors, self.firms] {
            for start in (first..self.actors.rows).step_by(BATCH) {
                let count = BATCH.min(self.actors.rows - start);
                let rows = (start..start + count)
                    .map(|row| (row - table.origin) as u32)
                    .collect();
                let excerpt = world.excerpt(table.schema.name, rows, |_| true);
                let held = Excerpt::read(&world.device, [&excerpt])?.values();
                let strips = excerpt.written(&held).step_by(count);
                strips
                    .zip(held.chunks_exact(count))
                    .for_each(|(strip, amounts)| {
                        let offset = places.starts[&(strip.column, strip.key)] + start;
                        values.write(offset, amounts);
                    });
            }
        }
        Ok(values)
    }

    pub fn firm_changes(
        &self,
        rows: &[usize],
        before: &StateValues,
        after: &StateValues,
    ) -> Vec<TickPatch> {
        self.cells
            .iter()
            .enumerate()
            .flat_map(|(index, &LedgerCell { column, key })| {
                let origin = match column.table {
                    Firm::NAME => self.firms.origin,
                    _ => self.actors.origin,
                };
                let start = index * self.actors.rows;
                rows.iter().filter_map(move |&row| {
                    let value = after.at(start + row);
                    (value != before.at(start + row)).then_some(TickPatch {
                        column,
                        key,
                        row: (row - origin) as u32,
                        value,
                    })
                })
            })
            .collect()
    }

    pub fn record(world: &mut World, values: &StateValues) -> Result<()> {
        let map = LedgerMap::of(world, Version::Live)?;
        let places = LedgerPlaces::of(&map);
        map.cells
            .iter()
            .filter(|cell| map.firms.layout.lists(cell.column))
            .find(|cell| {
                let held = values.read(places.households(cell.column, cell.key));
                held.iter().any(|&value| value != 0)
            })
            .map_or(Ok(()), |cell| {
                Err(anyhow!("a household holds firm-only column {cell:?}"))
            })?;
        let words = |positions| Cow::from(bytemuck::cast_slice(&values.read(positions)).to_vec());
        world.pour::<Actor>(|column, key| words(places.actors(column, key)));
        world.pour::<Firm>(|column, key| words(places.firms(column, key)));
        let balances = words(places.end()..values.len());
        let start = world.table(Firm::NAME).region().end;
        world.overwrite_after::<Actor>(start, &balances);
        Ok(())
    }

    pub fn load(world: &World, version: Version) -> Result<StateValues> {
        let map = LedgerMap::of(world, version)?;
        let places = LedgerPlaces::of(&map);
        let mut values = StateValues::zeroed(places.end());
        world.each_strip::<Actor>(version, |Strip { span, key, words }| {
            let start = places.actors(span.column, key).start;
            values.write(start, &span.amounts(words));
        })?;
        world.each_strip::<Firm>(version, |Strip { span, key, words }| {
            let start = places.firms(span.column, key).start;
            values.write(start, &span.amounts(words));
        })?;
        let balances = world.read_store_after::<Actor>(version, map.firms.region().end)?;
        values.append(&decode(&balances));
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bad_econ_domain::{Economy, Experiment, GroupTarget};

    #[test]
    fn the_row_limit_fills_the_words_one_store_can_address() -> Result<()> {
        let people = 2_000;
        let scenario = Scenario::for_people(
            people,
            GroupTarget::at_least_one(people),
            Economy::Industrial,
            42,
            Experiment::Baseline,
        )?;
        let words = |rows: usize| {
            let plots = ledger_plots(&scenario, scenario.actors(), rows);
            plots.iter().map(Plot::words).sum::<usize>()
        };
        let limit = ledger_row_limit(&scenario);
        assert!(words(limit) <= u32::MAX as usize);
        assert!(words(limit + 1) > u32::MAX as usize);
        Ok(())
    }
}
