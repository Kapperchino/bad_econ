use crate::{
    system,
    table::{ColumnId, ColumnSpan, cell_word},
    world::TableStore,
};
use bad_econ_compute::{
    Device,
    gpu::tensor::word_slice,
    parallel::{
        columns::{ColumnCopy, ColumnRun, Columns, Places},
        group::{KeyGroups, key_bits, store_key},
    },
    storage::tiles::Words,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use cubecl::prelude::*;
use std::sync::Arc;

pub struct RowCopy<'a> {
    pub source: &'a TableStore,
    pub target: &'a TableStore,
    pub rows: usize,
    pub places: Places<'a>,
}

fn follows(previous: &ColumnRun, next: &ColumnRun) -> bool {
    (previous.held, previous.width) == (next.held, next.width)
        && previous.source + previous.held * previous.columns == next.source
        && previous.target + previous.width * previous.columns == next.target
}

fn joined(mut runs: Vec<ColumnRun>, next: ColumnRun) -> Vec<ColumnRun> {
    match runs.last_mut() {
        Some(previous) if follows(previous, &next) => previous.columns += next.columns,
        _ => runs.push(next),
    }
    runs
}

fn columns(table: &TableStore) -> Columns<'_> {
    Columns {
        words: &table.buffer,
        base: table.base,
        stride: table.stride,
    }
}

impl RowCopy<'_> {
    fn runs(&self) -> Arc<[ColumnRun]> {
        self.target
            .layout
            .strips()
            .filter(|(span, key)| self.source.layout.holds(span.column, *key))
            .map(|(span, key)| {
                let held = self.source.layout.span(span.column);
                assert!(
                    held.words <= span.words,
                    "{}::{} would lose the high words of its values",
                    span.column.table,
                    span.column.name
                );
                ColumnRun {
                    source: held.start + held.slot(key) * held.words,
                    target: span.start + span.slot(key) * span.words,
                    held: held.words,
                    width: span.words,
                    columns: 1,
                }
            })
            .fold(Vec::new(), joined)
            .into()
    }

    pub fn run(self, device: &Device) {
        ColumnCopy {
            source: columns(self.source),
            target: columns(self.target),
            runs: self.runs(),
            rows: self.rows,
            places: self.places,
        }
        .run(device);
    }
}

#[derive(CubeType, CubeLaunch)]
struct RowKeyInput {
    table: Words,
    keys: Words,
    base: u32,
    stride: u32,
    rows: u32,
    #[cube(comptime)]
    column: ColumnSpan,
}

#[system(threads)]
fn key_rows(input: Config<RowKeyInput>, members: Members) {
    let mut input = input.value;
    let row = members.item;
    if row < input.rows {
        let key = input
            .table
            .get(cell_word(input.column, input.base, input.stride, row, 0u32));
        store_key(&mut input.keys, row, key);
    }
}

pub fn resize_rows(device: &Device, table: &TableStore, rows: usize) -> TableStore {
    let resized = table.reallocated(device, rows);
    RowCopy {
        source: table,
        target: &resized,
        rows: resized.stride,
        places: Places::Padded {
            held: table.rows.min(rows),
        },
    }
    .run(device);
    resized
}

pub fn append_rows(device: &Device, table: &TableStore, more: &TableStore) -> TableStore {
    let appended = resize_rows(device, table, table.rows + more.rows);
    RowCopy {
        source: more,
        target: &appended,
        rows: more.rows,
        places: Places::After(table.rows),
    }
    .run(device);
    appended
}

pub fn sort_rows(device: &Device, table: &TableStore, column: ColumnId, keys: usize) -> TableStore {
    let span = table.layout.span(column);
    assert!(
        span.row_words() == 1,
        "{}::{} cannot order rows",
        column.table,
        column.name
    );
    let groups = KeyGroups::new(device, table.rows);
    dispatch(
        device,
        key_rows,
        Tiling::items(table.rows),
        RowKeyInputLaunch {
            table: table.buffer.buffer_arg(),
            keys: groups.keys.buffer_arg(),
            base: table.base as u32,
            stride: table.stride as u32,
            rows: table.rows as u32,
            column: span,
        },
    );
    let order = groups.sort(device, key_bits(keys));
    let sorted = table.sized(device, table.rows);
    RowCopy {
        source: table,
        target: &sorted,
        rows: table.rows,
        places: Places::From(&word_slice(&groups.buffer, order.start(), table.rows)),
    }
    .run(device);
    sorted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Ticks, table,
        table::{ColumnMarker, Key, KeyCount, Ref},
    };
    use anyhow::Result;
    use bad_econ_compute::testing::device;

    const HOUSES: u32 = 41;

    pub struct Season;

    impl Key for Season {
        const COUNT: KeyCount = KeyCount::Fixed(4);
    }

    #[table]
    pub struct House {
        size: u32,
    }

    #[table]
    pub struct Guest {
        purse: Ticks,
        house: Ref<House>,
        age: u32,
        spent: Indexed<Season, Ticks>,
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Visit {
        purse: u64,
        house: u32,
        age: u32,
        spent: [u64; 4],
    }

    fn visit(row: usize) -> Visit {
        let seed = row as u64 + 1;
        Visit {
            purse: seed << (row % 40),
            house: (row as u32).wrapping_mul(2_654_435_761) % HOUSES,
            age: row as u32,
            spent: [1, 2, 3, 4].map(|season| seed * season),
        }
    }

    fn guests(device: &Device, visits: &[Visit]) -> TableStore {
        TableStore::filled::<Guest, GuestMirror, _>(device, visits, |guests, row, visit| {
            guests.set_purse(row, visit.purse);
            guests.set_house(row, visit.house);
            guests.set_age(row, visit.age);
            (0..4).for_each(|season| guests.set_spent(row, season, visit.spent[season]));
        })
    }

    fn visits(device: &Device, table: &TableStore) -> Result<Vec<Visit>> {
        let guests = GuestMirror::from(table.download(device)?);
        Ok((0..table.rows)
            .map(|row| Visit {
                purse: guests.purse(row),
                house: guests.house(row),
                age: guests.age(row),
                spent: [0, 1, 2, 3].map(|season| guests.spent(row, season)),
            })
            .collect())
    }

    #[test]
    fn rows_are_appended_resized_and_sorted_with_every_column_on_gpu() -> Result<()> {
        let device = device(64)?;
        for [held, added] in [[1, 0], [70, 3], [500, 700], [9000, 1]] {
            let before = (0..held).map(visit).collect::<Vec<_>>();
            let after = (held..held + added).map(visit).collect::<Vec<_>>();
            let table = guests(&device, &before);
            let appended = append_rows(&device, &table, &guests(&device, &after));
            let mut expected = [before.clone(), after].concat();
            assert_eq!(visits(&device, &appended)?, expected);
            let sorted = sort_rows(&device, &appended, guest::house::ID, HOUSES as usize);
            expected.sort_by_key(|visit| visit.house);
            assert_eq!(visits(&device, &sorted)?, expected);
            assert_eq!(visits(&device, &table)?, before);
            let resized = resize_rows(&device, &table, held / 2);
            assert_eq!(visits(&device, &resized)?, before[..held / 2]);
        }
        Ok(())
    }
}
