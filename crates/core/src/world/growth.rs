use super::{Store, TableStore, Tables};
use crate::table::TableName;
use std::collections::{BTreeMap, BTreeSet};

const SPARE_PART: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Room {
    Spare,
    Holding(usize),
}

#[derive(Clone, Copy, Debug)]
pub struct Growth {
    pub(super) table: &'static str,
    pub rows: usize,
    room: Room,
}

impl Growth {
    pub fn to<T: TableName>(rows: usize) -> Self {
        Self::named(T::NAME, rows)
    }

    pub(super) fn named(table: &'static str, rows: usize) -> Self {
        Self {
            table,
            rows,
            room: Room::Spare,
        }
    }

    pub fn holding(self, capacity: usize) -> Self {
        Self {
            room: Room::Holding(capacity),
            ..self
        }
    }

    pub fn capacity(&self, table: &TableStore) -> usize {
        match (self.room, self.rows <= table.stride) {
            (Room::Holding(capacity), _) => capacity,
            (Room::Spare, true) => table.stride,
            (Room::Spare, false) => {
                let spare = self.rows + self.rows / SPARE_PART;
                table.schema.capacity(spare)
            }
        }
    }
}

pub(super) struct Capacities {
    wanted: BTreeMap<&'static str, usize>,
}

impl Capacities {
    pub fn of<'a>(growths: &[Growth], table: impl Fn(&str) -> &'a TableStore) -> Self {
        Self {
            wanted: growths
                .iter()
                .map(|growth| (growth.table, growth.capacity(table(growth.table))))
                .collect(),
        }
    }

    pub fn of_table(&self, table: &TableStore) -> usize {
        let wanted = self.wanted.get(table.schema.name).copied();
        wanted.unwrap_or(table.stride)
    }

    pub fn words(&self, store: &Store) -> usize {
        let tables = store.tables().iter();
        tables
            .map(|table| table.layout.row_words() * self.of_table(table))
            .sum()
    }

    pub fn moving(&self, tables: &Tables) -> BTreeSet<&'static str> {
        self.wanted
            .keys()
            .filter_map(|name| tables.get(name))
            .filter(|table| self.of_table(table) != table.stride)
            .map(|table| table.storage.owner)
            .collect()
    }
}
