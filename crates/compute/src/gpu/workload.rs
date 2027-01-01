use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, PoisonError},
};

#[derive(Clone, Default)]
pub enum RowPacking {
    #[default]
    Ordered,
    Discover(Arc<Mutex<BTreeMap<&'static str, u128>>>),
    ByCount(Arc<[String]>),
}

impl RowPacking {
    pub fn discover() -> Self {
        Self::Discover(Arc::default())
    }

    pub fn by_count(names: &[String]) -> Self {
        match names {
            [] => Self::Ordered,
            _ => Self::ByCount(names.into()),
        }
    }

    pub fn largest(&self) -> Option<&'static str> {
        let Self::Discover(scores) = self else { None? };
        scores
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .max_by_key(|(_, cost)| **cost)
            .map(|(&name, _)| name)
    }

    pub fn groups(&self, rule: &'static str, rows: usize, work: usize) -> bool {
        match self {
            Self::Ordered => false,
            Self::Discover(scores) => {
                let mut scores = scores.lock().unwrap_or_else(PoisonError::into_inner);
                let cost = scores.entry(rule).or_default();
                *cost = cost.saturating_add(rows as u128 * work as u128);
                false
            }
            Self::ByCount(names) => names.iter().any(|name| name == rule),
        }
    }
}
