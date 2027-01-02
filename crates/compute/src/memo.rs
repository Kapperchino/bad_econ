use std::{
    collections::BTreeMap,
    sync::{Arc, RwLock},
};

pub struct Memo<K, V> {
    known: RwLock<BTreeMap<K, Arc<V>>>,
}

impl<K: Ord, V> Memo<K, V> {
    pub const fn new() -> Self {
        Self {
            known: RwLock::new(BTreeMap::new()),
        }
    }

    pub fn values(&self) -> Vec<Arc<V>> {
        self.known.read().expect("memo").values().cloned().collect()
    }

    pub fn get(&self, key: K, make: impl FnOnce() -> V) -> Arc<V> {
        let known = self.known.read().expect("memo").get(&key).cloned();
        known.unwrap_or_else(|| {
            let value = Arc::new(make());
            self.known
                .write()
                .expect("memo")
                .entry(key)
                .or_insert(value)
                .clone()
        })
    }
}

impl<K: Ord, V> Default for Memo<K, V> {
    fn default() -> Self {
        Self::new()
    }
}
