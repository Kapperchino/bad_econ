use super::arrange::{RowCopy, resize_rows};
use crate::{
    rekey::{KeyMoves, Rekey},
    table::{Mirror, Storage},
    world::{TableShape, TableStore},
};
use bad_econ_compute::{Device, parallel::columns::Places};
use std::{collections::BTreeSet, sync::Arc};

pub struct RowChanges<'a> {
    pub table: &'a TableStore,
    pub rows: usize,
    pub changed: Vec<usize>,
}

impl<'a> RowChanges<'a> {
    fn described<M: From<Mirror> + Into<Mirror>>(
        &self,
        places: &[u32],
        fill: impl FnOnce(&mut M, &[u32]),
    ) -> Mirror {
        let rows = places.len();
        let mut mirror = M::from(Mirror::empty(self.table.layout.clone(), rows, rows));
        fill(&mut mirror, places);
        mirror.into()
    }

    pub fn revision<M: From<Mirror> + Into<Mirror>>(
        self,
        keys_before: impl FnOnce(&mut M, &[u32]),
        after: impl FnOnce(&mut M, &[u32]),
    ) -> RowRevision<'a> {
        let added = self.table.rows..self.rows;
        let changed = self.changed.iter().copied().collect::<BTreeSet<_>>();
        let places = changed
            .iter()
            .copied()
            .chain(added)
            .map(|row| row as u32)
            .collect::<Vec<_>>();
        RowRevision {
            before: self.described(&places[..changed.len()], keys_before),
            after: self.described(&places, after),
            table: self.table,
            rows: self.rows,
            places,
        }
    }
}

pub struct RowRevision<'a> {
    table: &'a TableStore,
    rows: usize,
    places: Vec<u32>,
    before: Mirror,
    after: Mirror,
}

impl RowRevision<'_> {
    fn copied(&self, device: &Device) -> TableStore {
        let revised = resize_rows(device, self.table, self.rows);
        let schema = self.table.schema.clone();
        RowCopy {
            source: &TableStore::within(
                &TableShape {
                    layout: self.after.layout.clone(),
                    schema: schema.clone(),
                },
                device.tensor(&self.after.words),
                Storage { owner: schema.name },
                0,
                self.after.rows,
            ),
            target: &revised,
            rows: self.after.rows,
            places: Places::To(&device.tensor(&self.places)),
        }
        .run(device);
        revised
    }

    fn rekeyed(&self, device: &Device) -> TableStore {
        let revised = self.copied(device);
        revised.derived.rekey(&self.table.derived, |id, held| {
            let moves = KeyMoves::between(id, &self.places, &self.before, &self.after);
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
        match self.places.is_empty() {
            true => self.table.clone(),
            false => self.rekeyed(device),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        index::{Index, Partition, SortedBy},
        system, table,
        table::Ref,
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
