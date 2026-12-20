use super::{TableStore, layered::Layered};
use std::{collections::BTreeMap, sync::Arc};

const OWNER_FACTOR: u64 = 0x0100_0000_01b3;

#[derive(Clone, Default)]
pub struct Tables {
    layers: Layered<&'static str, Arc<TableStore>>,
    digest: u64,
}

fn signature(table: &TableStore) -> u64 {
    let digest = table.layout.digest();
    match table.storage.owner == table.schema.name {
        true => digest,
        false => table.storage.owner.bytes().fold(digest, |mixed, byte| {
            (mixed ^ u64::from(byte)).wrapping_mul(OWNER_FACTOR)
        }),
    }
}

impl Tables {
    pub fn get(&self, name: &str) -> Option<&TableStore> {
        self.layers.get(name).map(Arc::as_ref)
    }

    pub fn contains_key(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    pub fn values(&self) -> impl Iterator<Item = &TableStore> {
        self.layers.values().map(Arc::as_ref)
    }

    pub(super) fn digest(&self) -> u64 {
        self.digest
    }

    pub(super) fn insert(&mut self, table: TableStore) {
        let name = table.schema.name;
        self.digest ^= self.get(name).map_or(0, signature) ^ signature(&table);
        self.layers.insert(name, Arc::new(table));
    }

    pub(super) fn remove(&mut self, name: &'static str) {
        self.digest ^= self.get(name).map_or(0, signature);
        self.layers.remove(&name);
    }

    pub(super) fn merge(&mut self) {
        self.layers.merge();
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
            layers: held.into(),
        }
    }
}
