use std::{
    collections::{BTreeMap, VecDeque},
    panic::Location,
    sync::{Arc, Mutex, PoisonError},
};

const REMEMBERED: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Site {
    place: Location<'static>,
    lists: usize,
}

impl Site {
    #[track_caller]
    pub fn here(lists: usize) -> Self {
        Self {
            place: *Location::caller(),
            lists,
        }
    }
}

#[derive(Clone, Default)]
pub struct Sightings {
    seen: Arc<Mutex<BTreeMap<Site, VecDeque<Vec<usize>>>>>,
}

impl Sightings {
    pub fn recent(&self, site: Site) -> Vec<Vec<usize>> {
        let seen = self.seen.lock().unwrap_or_else(PoisonError::into_inner);
        seen.get(&site).into_iter().flatten().cloned().collect()
    }

    pub fn note(&self, site: Site, counts: Vec<usize>) {
        let mut seen = self.seen.lock().unwrap_or_else(PoisonError::into_inner);
        let recent = seen.entry(site).or_default();
        recent.push_back(counts);
        let surplus = recent.len().saturating_sub(REMEMBERED);
        recent.drain(..surplus);
    }
}
