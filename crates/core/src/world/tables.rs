use super::{TableStore, partition::Partition};
use crate::table::{ColumnId, ColumnSpan, KeySet, TableLayout};
use std::{
    collections::{BTreeMap, BTreeSet},
    hash::{DefaultHasher, Hash, Hasher},
    sync::Arc,
};

#[derive(Clone, Default)]
pub struct Tables {
    held: Arc<BTreeMap<&'static str, Arc<TableStore>>>,
    digest: u64,
}

fn signature(table: &TableStore) -> u64 {
    let mut hasher = DefaultHasher::new();
    (
        table.schema.name,
        table.storage.owner,
        table.layout.digest(),
    )
        .hash(&mut hasher);
    hasher.finish()
}

impl Tables {
    pub fn get(&self, name: &str) -> Option<&TableStore> {
        self.held.get(name).map(Arc::as_ref)
    }

    pub fn contains_key(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    pub fn values(&self) -> impl Iterator<Item = &TableStore> {
        self.held.values().map(Arc::as_ref)
    }

    pub(super) fn homes(&self, column: ColumnId) -> impl Iterator<Item = &TableStore> {
        let table = self.get(column.table);
        let part = table
            .and_then(|table| table.schema.column(column)?.share)
            .and_then(|share| self.get(share.part));
        let homes = table.into_iter().chain(part);
        homes.filter(move |home| home.layout.lists(column))
    }

    pub(super) fn partitions(&self, name: &str) -> impl Iterator<Item = Partition> {
        self.get(name).into_iter().flat_map(|table| {
            let parts = table.schema.parts.iter();
            parts.filter_map(|&part| Partition::of(self, table, part))
        })
    }

    pub(crate) fn partition(&self, column: ColumnId) -> Option<Partition> {
        self.partitions(column.table)
            .find(|partition| partition.cells.layout.lists(column))
    }

    pub(super) fn columns(&self, name: &str) -> BTreeSet<ColumnId> {
        let own = self.get(name).into_iter().flat_map(TableStore::columns);
        own.chain(
            self.partitions(name)
                .flat_map(|partition| partition.cells.columns().collect::<Vec<_>>()),
        )
        .collect()
    }

    pub(super) fn logical(&self, table: &TableStore) -> TableLayout {
        let spans = table.schema.columns.iter().filter_map(|column| {
            let home = self.homes(column.id).next()?;
            Some(ColumnSpan {
                kept: KeySet::Every,
                ..home.layout.span(column.id)
            })
        });
        match table.schema.parts.is_empty() {
            true => table.layout.whole(),
            false => TableLayout::new(spans).whole().packed(),
        }
    }

    pub(super) fn seating(&self) -> BTreeSet<&'static str> {
        self.values()
            .flat_map(|table| &table.schema.parts)
            .flat_map(|part| [part.name, part.seats, part.taken])
            .collect()
    }

    pub(super) fn digest(&self) -> u64 {
        self.digest
    }

    pub(super) fn insert(&mut self, table: TableStore) {
        let name = table.schema.name;
        self.digest ^= self.get(name).map_or(0, signature) ^ signature(&table);
        Arc::make_mut(&mut self.held).insert(name, Arc::new(table));
    }

    pub(super) fn remove(&mut self, name: &'static str) {
        self.digest ^= self.get(name).map_or(0, signature);
        Arc::make_mut(&mut self.held).remove(name);
    }

    pub(super) fn stores(&self) -> BTreeMap<&'static str, Vec<&TableStore>> {
        self.values()
            .fold(BTreeMap::<_, Vec<_>>::new(), |mut stores, table| {
                stores.entry(table.storage.owner).or_default().push(table);
                stores
            })
    }
}

impl FromIterator<TableStore> for Tables {
    fn from_iter<I: IntoIterator<Item = TableStore>>(tables: I) -> Self {
        let held = tables
            .into_iter()
            .map(|table| (table.schema.name, Arc::new(table)))
            .collect::<BTreeMap<_, _>>();
        Self {
            digest: held
                .values()
                .fold(0, |digest, table| digest ^ signature(table)),
            held: Arc::new(held),
        }
    }
}
