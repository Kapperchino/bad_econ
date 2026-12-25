use super::arrange::{RowCopy, resize_rows};
use crate::{
    index::IndexId,
    rekey::{KeyMoves, Rekey},
    table::{ColumnId, Mirror, Storage, TableLayout},
    world::{TableShape, TableStore},
};
use bad_econ_compute::{Device, parallel::columns::Places};
use std::sync::Arc;

pub struct RowChanges<'a> {
    pub table: &'a TableStore,
    pub rows: usize,
    pub changed: Vec<usize>,
}

impl<'a> RowChanges<'a> {
    pub fn revision<M: From<Mirror> + Into<Mirror>>(
        self,
        keys_before: impl FnOnce(&mut M, &[u32]),
        after: impl FnOnce(&mut M, &[u32]),
    ) -> RowRevision<'a> {
        let Self {
            table,
            rows,
            changed,
        } = self;
        let mut places = distinct(changed);
        let before = Rewrite::new(&table.layout, places.clone(), keys_before);
        places.extend(table.rows as u32..rows as u32);
        RowRevision {
            before: before.values,
            after: Rewrite::new(&table.layout, places, after),
            adjusted: Rewrite::none(),
            table,
            rows,
        }
    }
}

fn distinct(rows: Vec<usize>) -> Vec<u32> {
    let mut places = rows.into_iter().map(|row| row as u32).collect::<Vec<_>>();
    places.sort_unstable();
    places.dedup();
    places
}

struct Rewrite {
    places: Vec<u32>,
    values: Mirror,
}

impl Rewrite {
    fn new<M: From<Mirror> + Into<Mirror>>(
        layout: &TableLayout,
        places: Vec<u32>,
        fill: impl FnOnce(&mut M, &[u32]),
    ) -> Self {
        let rows = places.len();
        let mut mirror = M::from(Mirror::empty(layout.clone(), rows, rows));
        fill(&mut mirror, &places);
        Self {
            values: mirror.into(),
            places,
        }
    }

    fn none() -> Self {
        Self {
            places: Vec::new(),
            values: Mirror::empty(TableLayout::new([]), 0, 0),
        }
    }

    fn store(&self, device: &Device, target: &TableStore) {
        let schema = target.schema.clone();
        RowCopy {
            source: &TableStore::within(
                &TableShape {
                    layout: self.values.layout.clone(),
                    schema: schema.clone(),
                },
                device.tensor(&self.values.words),
                Storage { owner: schema.name },
                0,
                self.values.rows,
            ),
            target,
            rows: self.values.rows,
            places: Places::To(&device.tensor(&self.places)),
        }
        .run(device);
    }
}

pub struct RowRevision<'a> {
    table: &'a TableStore,
    rows: usize,
    before: Mirror,
    after: Rewrite,
    adjusted: Rewrite,
}

impl RowRevision<'_> {
    pub fn adjusting<M: From<Mirror> + Into<Mirror>>(
        self,
        columns: &[ColumnId],
        rows: Vec<usize>,
        fill: impl FnOnce(&mut M, &[u32]),
    ) -> Self {
        let layout = self
            .table
            .layout
            .retain(|column| columns.contains(&column))
            .packed();
        Self {
            adjusted: Rewrite::new(&layout, distinct(rows), fill),
            ..self
        }
    }

    fn rewrites(&self) -> impl Iterator<Item = &Rewrite> {
        [&self.after, &self.adjusted]
            .into_iter()
            .filter(|rewrite| !rewrite.places.is_empty())
    }

    fn moves(&self, id: IndexId) -> KeyMoves {
        assert!(
            !self.adjusted.values.layout.lists(id.column),
            "{}::{} orders an index, so it cannot be adjusted alone",
            id.column.table,
            id.column.name
        );
        KeyMoves::between(id, &self.after.places, &self.before, &self.after.values)
    }

    fn revised(&self, device: &Device) -> TableStore {
        let revised = resize_rows(device, self.table, self.rows);
        self.rewrites()
            .for_each(|rewrite| rewrite.store(device, &revised));
        revised.derived.rekey(&self.table.derived, |id, held| {
            let moves = self.moves(id);
            match moves.is_empty() && self.rows == self.table.rows {
                true => held.clone(),
                false => Arc::new(
                    Rekey {
                        held,
                        before: self.table,
                        rows: self.rows,
                        id,
                        moves: &moves,
                    }
                    .run(device),
                ),
            }
        });
        revised
    }

    pub fn run(&self, device: &Device) -> TableStore {
        match self.rewrites().next() {
            None => self.table.clone(),
            Some(_) => self.revised(device),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        index::{Index, Partition, SortedBy},
        system, table,
        table::{ColumnMarker, Ref},
        world::World,
    };
    use anyhow::Result;
    use bad_econ_compute::testing::device;

    const FLOORS: usize = 23;
    const ROOMS: usize = 300;

    #[table]
    pub struct Storey {
        lodgers: u32,
    }

    #[table]
    pub struct Room {
        lodgers: u32,
    }

    #[table]
    pub struct Lodger {
        floor: Ref<Storey>,
        room: Option<Ref<Room>>,
        rent: u32,
        place: u32,
    }

    #[derive(Clone, Copy)]
    struct Stay {
        floor: usize,
        room: Option<usize>,
        rent: usize,
    }

    impl Stay {
        fn of(lodger: usize, season: usize) -> Self {
            let mixed = (lodger * 7919 + season * 104_729) ^ (lodger >> 3);
            Self {
                floor: match season % 3 {
                    2 => 5,
                    _ => mixed % FLOORS,
                },
                room: (!mixed.is_multiple_of(4)).then_some(mixed / 7 % ROOMS),
                rent: mixed % 1000,
            }
        }

        fn write(self, lodgers: &mut LodgerMirror, at: usize) {
            lodgers.set_floor(at, self.floor as u32);
            lodgers.set_room(at, self.room.map(|room| room as u32));
            lodgers.set_rent(at, self.rent as u32);
        }
    }

    fn write(stays: &[Stay], lodgers: &mut LodgerMirror, rows: &[u32]) {
        rows.iter()
            .enumerate()
            .for_each(|(at, &row)| stays[row as usize].write(lodgers, at));
    }

    #[system(over = Lodger)]
    fn rank_rents(
        mut lodger: LodgerRow,
        rented: SortedBy<lodger::rent>,
        lodged: Partition<lodger::floor>,
    ) {
        let row = lodger.id();
        let floor = lodger.floor().row();
        let earlier = lodged.before(floor, row);
        let found = u32::cast_from(lodged.nth(floor, earlier).row() == row.row());
        let counted = u32::cast_from(rented.count() == lodged.total());
        lodger.set_place(rented.nth(row.row()).row() * 4 + found * 2 + counted);
    }

    fn world(device: &Device, lodgers: &TableStore) -> World {
        World::holding(
            device,
            [
                TableStore::cleared::<Storey>(device, FLOORS),
                TableStore::cleared::<Room>(device, ROOMS),
                lodgers.clone(),
            ],
        )
    }

    fn filled(device: &Device, stays: &[Stay]) -> TableStore {
        TableStore::filled::<Lodger, LodgerMirror, _>(
            device,
            stays.iter().copied(),
            |lodgers, row, stay| stay.write(lodgers, row),
        )
    }

    #[test]
    fn revised_rows_keep_their_indexes_current_on_gpu() -> Result<()> {
        let device = device(64)?;
        for [held, added, changed] in [
            [1usize, 0usize, 1usize],
            [1, 70, 1],
            [500, 0, 3],
            [500, 40, 0],
            [500, 1, 500],
            [20_000, 900, 350],
        ] {
            let mut stays = (0..held).map(|row| Stay::of(row, 0)).collect::<Vec<_>>();
            let mut lodgers = filled(&device, &stays);
            let opening = world(&device, &lodgers);
            opening.grouped::<Partition<lodger::floor>>()?;
            opening.grouped::<Partition<lodger::room>>()?;
            opening.launch(&[opening.instance(rank_rents)]);
            for season in 1..5 {
                let moving = (0..changed)
                    .map(|at| at * held / changed)
                    .collect::<Vec<_>>();
                let previous = stays.clone();
                moving
                    .iter()
                    .for_each(|&row| stays[row] = Stay::of(row, season));
                stays.extend((0..added).map(|at| Stay::of(previous.len() + at, season)));
                lodgers = RowChanges {
                    table: &lodgers,
                    rows: stays.len(),
                    changed: moving,
                }
                .revision::<LodgerMirror>(
                    |lodgers, rows| write(&previous, lodgers, rows),
                    |lodgers, rows| write(&stays, lodgers, rows),
                )
                .run(&device);
                let [revised, rebuilt] =
                    [lodgers.clone(), filled(&device, &stays)].map(|table| world(&device, &table));
                assert_eq!(
                    revised.grouped::<Partition<lodger::floor>>()?,
                    rebuilt.grouped::<Partition<lodger::floor>>()?
                );
                assert_eq!(
                    revised.grouped::<Partition<lodger::room>>()?,
                    rebuilt.grouped::<Partition<lodger::room>>()?
                );
                let [revised, rebuilt] = [revised, rebuilt].map(|world| {
                    world.launch(&[world.instance(rank_rents)]);
                    world.read::<Lodger>()
                });
                let [revised, rebuilt] = [revised?, rebuilt?];
                (0..stays.len()).for_each(|row| {
                    assert_eq!(revised.floor(row), rebuilt.floor(row));
                    assert_eq!(revised.room(row), rebuilt.room(row));
                    assert_eq!(revised.rent(row), rebuilt.rent(row));
                    assert_eq!(
                        revised.place(row),
                        rebuilt.place(row),
                        "row {row} of {held}"
                    );
                    assert_eq!(revised.place(row) % 4, 3);
                });
            }
        }
        Ok(())
    }

    #[test]
    fn adjusted_rows_change_only_the_named_columns_on_gpu() -> Result<()> {
        let device = device(64)?;
        let mut stays = (0..500).map(|row| Stay::of(row, 0)).collect::<Vec<_>>();
        let lodgers = filled(&device, &stays);
        let id = Partition::<lodger::floor>::id();
        let held = world(&device, &lodgers).index(id);
        let raised = (0..500).step_by(3).collect::<Vec<_>>();
        let revised = RowChanges {
            table: &lodgers,
            rows: stays.len(),
            changed: Vec::new(),
        }
        .revision::<LodgerMirror>(
            |lodgers, rows| write(&stays, lodgers, rows),
            |lodgers, rows| write(&stays, lodgers, rows),
        )
        .adjusting::<LodgerMirror>(&[lodger::rent::ID], raised.clone(), |lodgers, rows| {
            (0..rows.len()).for_each(|at| lodgers.set_rent(at, rows[at] + 5000));
        })
        .run(&device);
        raised.iter().for_each(|&row| stays[row].rent = row + 5000);
        let revised = world(&device, &revised);
        assert!(Arc::ptr_eq(&held, &revised.index(id)));
        let (revised, expected) = (
            revised.read::<Lodger>()?,
            world(&device, &filled(&device, &stays)).read::<Lodger>()?,
        );
        (0..stays.len()).for_each(|row| {
            assert_eq!(revised.floor(row), expected.floor(row));
            assert_eq!(revised.room(row), expected.room(row));
            assert_eq!(revised.rent(row), expected.rent(row));
        });
        Ok(())
    }

    #[test]
    fn rows_that_keep_their_keys_keep_the_index_itself_on_gpu() -> Result<()> {
        let device = device(64)?;
        let stays = (0..200).map(|row| Stay::of(row, 0)).collect::<Vec<_>>();
        let lodgers = filled(&device, &stays);
        let id = Partition::<lodger::floor>::id();
        let held = world(&device, &lodgers).index(id);
        let revise = |rent: u32| {
            RowChanges {
                table: &lodgers,
                rows: stays.len(),
                changed: vec![7],
            }
            .revision::<LodgerMirror>(
                |lodgers, rows| write(&stays, lodgers, rows),
                |lodgers, rows| {
                    write(&stays, lodgers, rows);
                    lodgers.set_rent(0, rent);
                },
            )
            .run(&device)
        };
        let revised = world(&device, &revise(5000));
        assert!(Arc::ptr_eq(&held, &revised.index(id)));
        assert_eq!(revised.read::<Lodger>()?.rent(7), 5000);
        Ok(())
    }
}
