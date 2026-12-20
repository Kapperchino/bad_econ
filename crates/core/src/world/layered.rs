use std::{borrow::Borrow, collections::BTreeMap, sync::Arc};

#[derive(Clone)]
struct Laid<K, V> {
    key: K,
    value: V,
}

#[derive(Clone)]
pub(super) struct Layered<K, V> {
    held: Arc<BTreeMap<K, V>>,
    over: Vec<Laid<K, V>>,
}

impl<K, V> Default for Layered<K, V> {
    fn default() -> Self {
        Self {
            held: Arc::default(),
            over: Vec::new(),
        }
    }
}

impl<K, V> From<BTreeMap<K, V>> for Layered<K, V> {
    fn from(held: BTreeMap<K, V>) -> Self {
        Self {
            held: Arc::new(held),
            over: Vec::new(),
        }
    }
}

impl<K: Ord + Clone, V: Clone> Layered<K, V> {
    pub fn get<Q: Ord + ?Sized>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
    {
        self.over
            .iter()
            .find(|laid| laid.key.borrow() == key)
            .map(|laid| &laid.value)
            .or_else(|| self.held.get(key))
    }

    pub fn insert(&mut self, key: K, value: V) {
        let laid = self.over.iter_mut().find(|laid| laid.key == key);
        match (laid, Arc::get_mut(&mut self.held)) {
            (Some(laid), _) => laid.value = value,
            (None, Some(held)) => {
                held.insert(key, value);
            }
            (None, None) => self.over.push(Laid { key, value }),
        }
    }

    pub fn remove(&mut self, key: &K) {
        self.over.retain(|laid| laid.key != *key);
        if self.held.contains_key(key) {
            Arc::make_mut(&mut self.held).remove(key);
        }
    }

    pub fn values(&self) -> impl Iterator<Item = &V> {
        let shadowed = |key: &K| self.over.iter().any(|laid| laid.key == *key);
        self.over.iter().map(|laid| &laid.value).chain(
            self.held
                .iter()
                .filter(move |(key, _)| !shadowed(key))
                .map(|(_, value)| value),
        )
    }

    pub fn merge(&mut self) {
        let over = std::mem::take(&mut self.over);
        if !over.is_empty() {
            Arc::make_mut(&mut self.held)
                .extend(over.into_iter().map(|laid| (laid.key, laid.value)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_copy_lays_its_own_values_over_the_shared_ones() {
        let mut held = Layered::default();
        (0..4).for_each(|key| held.insert(key, 10 * key));
        let mut copy = held.clone();
        copy.insert(2, 7);
        copy.insert(9, 90);
        copy.insert(9, 91);
        assert_eq!([copy.get(&2), copy.get(&9)], [Some(&7), Some(&91)]);
        assert_eq!([held.get(&2), held.get(&9)], [Some(&20), None]);
        let sorted = |layered: &Layered<i32, i32>| {
            let mut values = layered.values().copied().collect::<Vec<_>>();
            values.sort_unstable();
            values
        };
        assert_eq!(sorted(&copy), [0, 7, 10, 30, 91]);
        copy.merge();
        copy.remove(&0);
        assert_eq!(sorted(&copy), [7, 10, 30, 91]);
        assert_eq!(sorted(&held), [0, 10, 20, 30]);
    }
}
