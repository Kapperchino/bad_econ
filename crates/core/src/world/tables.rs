use super::TableStore;
use std::{
    collections::BTreeMap,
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
        self.values().fold(BTreeMap::new(), |mut stores, table| {
            stores
                .entry(table.storage.owner)
                .or_insert_with(Vec::new)
                .push(table);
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
