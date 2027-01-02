use super::{
    TableShape, TableStore,
    partition::{Seating, expected_rows, room_for},
};
use crate::{
    operator::RowCopy,
    table::{ColumnId, ColumnMarker, Extents, LatticeShape, Storage, Table},
};
use bad_econ_compute::GpuBuffer;
use bad_econ_compute::{Device, gpu::tensor::same_buffer, parallel::columns::Places};
use std::collections::BTreeSet;

pub struct Plot {
    pub shape: TableShape,
    pub rows: usize,
    pub capacity: usize,
    pub origin: usize,
    pub lattice: Option<LatticeShape>,
}

impl Plot {
    pub fn new(shape: TableShape, rows: usize) -> Self {
        Self {
            capacity: shape.schema.capacity(rows),
            shape,
            rows,
            origin: 0,
            lattice: None,
        }
    }

    pub fn of<T: Table>(extents: &Extents, rows: usize) -> Self {
        Self::new(TableShape::of::<T>(extents), rows)
    }

    pub fn holding(self, capacity: usize) -> Self {
        assert!(
            self.rows <= capacity,
            "{} rows of {} do not fit {capacity}",
            self.rows,
            self.shape.schema.name
        );
        Self { capacity, ..self }
    }

    pub fn from_row(self, origin: usize) -> Self {
        Self { origin, ..self }
    }

    pub fn words(&self) -> usize {
        self.shape.layout.row_words() * self.capacity
    }

    pub fn part_words(&self, extents: &Extents, first: usize) -> usize {
        self.occupied_part_words(extents, first, 0)
    }

    pub fn growth_words<C: ColumnMarker>(&self, extents: &Extents, daily: usize) -> usize {
        let schema = &self.shape.schema;
        let share = schema.column(C::ID).and_then(|column| column.share);
        let rows = expected_rows(daily).min(self.rows);
        let extra = room_for(rows, self.rows) - room_for(0, self.rows);
        share
            .and_then(|share| schema.parts.iter().find(|part| part.name == share.part))
            .map_or(0, |part| {
                extra * schema.part(part).layout(extents).row_words()
            })
    }

    pub fn occupied_part_words(&self, extents: &Extents, first: usize, occupied: usize) -> usize {
        let schema = &self.shape.schema;
        let parts = schema.parts.iter();
        parts
            .map(|part| {
                let first = part.standing.map_or(self.rows, |_| first.min(self.rows));
                Seating {
                    rows: self.rows,
                    capacity: self.capacity,
                    first,
                    room: room_for(occupied, first),
                }
                .words(schema.part(part).layout(extents).row_words())
            })
            .sum()
    }
}

impl From<&TableStore> for Plot {
    fn from(table: &TableStore) -> Self {
        Self {
            shape: TableShape {
                schema: table.schema.clone(),
                layout: table.layout.clone(),
            },
            rows: table.rows,
            capacity: table.stride,
            origin: table.origin,
            lattice: table.lattice,
        }
    }
}

fn allocated(device: &Device, words: usize) -> GpuBuffer {
    assert!(
        u32::try_from(words).is_ok(),
        "{words} words lie past what one store can address"
    );
    device.empty(words.max(1))
}

#[derive(Clone)]
pub struct Store {
    owner: &'static str,
    tables: Vec<TableStore>,
}

impl Store {
    pub fn laid(
        device: &Device,
        owner: &'static str,
        plots: impl IntoIterator<Item = Plot>,
    ) -> Self {
        let laid = Self::unwritten(device, owner, plots);
        laid.buffer().iter().for_each(|buffer| device.clear(buffer));
        laid
    }

    fn unwritten(
        device: &Device,
        owner: &'static str,
        plots: impl IntoIterator<Item = Plot>,
    ) -> Self {
        let plots = plots.into_iter().collect::<Vec<_>>();
        let buffer = allocated(device, plots.iter().map(Plot::words).sum());
        Self::over(buffer, owner, plots)
    }

    pub fn over(
        buffer: GpuBuffer,
        owner: &'static str,
        plots: impl IntoIterator<Item = Plot>,
    ) -> Self {
        let tables = plots.into_iter().scan(0, |next, plot| {
            let base = *next;
            *next += plot.words();
            Some(TableStore {
                stride: plot.capacity,
                origin: plot.origin,
                lattice: plot.lattice,
                ..TableStore::within(
                    &plot.shape,
                    buffer.clone(),
                    Storage { owner },
                    base,
                    plot.rows,
                )
            })
        });
        Self::of(owner, tables.collect())
    }

    pub fn gathered(
        device: &Device,
        owner: &'static str,
        tables: impl IntoIterator<Item = TableStore>,
    ) -> Self {
        let tables = tables.into_iter().collect::<Vec<_>>();
        let gathered = Self::laid(device, owner, tables.iter().map(Plot::from));
        Self { owner, tables }.copied_to(device, &gathered);
        gathered
    }

    pub fn of(owner: &'static str, mut tables: Vec<TableStore>) -> Self {
        tables.sort_by_key(|table| (table.region().start, table.region().end));
        let together = tables.windows(2).all(|pair| {
            same_buffer(&pair[0].buffer, &pair[1].buffer) && pair[0].region().end <= pair[1].base
        });
        let inside = tables.iter().all(|table| {
            table.storage.owner == owner && table.region().end <= table.buffer.meta.num_elements()
        });
        assert!(
            together && inside,
            "the tables of {owner} do not lie beside one another in one buffer"
        );
        Self { owner, tables }
    }

    pub fn owner(&self) -> &'static str {
        self.owner
    }

    pub fn tables(&self) -> &[TableStore] {
        &self.tables
    }

    pub(super) fn into_tables(self) -> Vec<TableStore> {
        self.tables
    }

    pub(super) fn words(&self) -> usize {
        self.tables.last().map_or(0, |table| table.region().end)
    }

    pub(super) fn live(&self) -> &GpuBuffer {
        self.buffer().expect("a store holds a table")
    }

    pub(super) fn buffer(&self) -> Option<&GpuBuffer> {
        self.tables.first().map(|table| &table.buffer)
    }

    pub(super) fn moved(&self, buffer: &GpuBuffer) -> Self {
        let tables = self.tables.iter().map(|table| TableStore {
            buffer: buffer.clone(),
            ..table.fresh()
        });
        Self::of(self.owner, tables.collect())
    }

    pub(super) fn relaid(&self, device: &Device, capacity: impl Fn(&TableStore) -> usize) -> Self {
        let plots = self.tables.iter().map(|table| Plot {
            capacity: capacity(table),
            ..Plot::from(table)
        });
        Self::unwritten(device, self.owner, plots)
    }

    pub(super) fn holding_whole(&self, device: &Device, columns: &BTreeSet<ColumnId>) -> Self {
        let plots = self.tables.iter().map(|table| Plot {
            shape: TableShape {
                schema: table.schema.clone(),
                layout: table.schema.holding_whole(&table.layout, columns),
            },
            ..Plot::from(table)
        });
        let whole = Self::unwritten(device, self.owner, plots);
        self.copied_to(device, &whole);
        whole
    }

    fn copied_to(&self, device: &Device, target: &Self) {
        self.tables
            .iter()
            .zip(&target.tables)
            .filter(|(source, _)| !source.region().is_empty())
            .for_each(|(source, target)| {
                RowCopy {
                    source,
                    target,
                    rows: source.stride,
                    places: Places::After(0),
                }
                .run(device);
            });
    }

    pub(super) fn widened(&self, device: &Device, capacity: impl Fn(&TableStore) -> usize) -> Self {
        let wider = self.relaid(device, capacity);
        self.tables
            .iter()
            .zip(&wider.tables)
            .filter(|(table, _)| !table.region().is_empty())
            .for_each(|(source, target)| {
                RowCopy {
                    source,
                    target,
                    rows: target.stride,
                    places: Places::Padded { held: source.rows },
                }
                .run(device);
            });
        wider
    }
}

impl From<TableStore> for Store {
    fn from(table: TableStore) -> Self {
        Self::of(table.storage.owner, vec![table])
    }
}
