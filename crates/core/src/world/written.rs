use crate::table::ColumnId;
use std::{
    cmp::Reverse,
    collections::BTreeSet,
    sync::{Arc, Mutex, MutexGuard},
};

pub(super) struct WrittenColumns {
    sets: Vec<Arc<BTreeSet<ColumnId>>>,
}

impl WrittenColumns {
    pub fn contains(&self, column: &ColumnId) -> bool {
        self.sets.iter().any(|set| set.contains(column))
    }
}

#[derive(Default)]
struct Seen {
    launched: Vec<Arc<BTreeSet<ColumnId>>>,
    columns: BTreeSet<ColumnId>,
}

#[derive(Clone, Default)]
pub(super) struct Written {
    seen: Arc<Mutex<Seen>>,
}

impl Written {
    fn seen(&self) -> MutexGuard<'_, Seen> {
        self.seen.lock().expect("written columns")
    }

    pub fn launched(&self, columns: &Arc<BTreeSet<ColumnId>>) {
        let mut seen = self.seen();
        if !seen
            .launched
            .iter()
            .any(|known| Arc::ptr_eq(known, columns))
        {
            seen.launched.push(columns.clone());
        }
    }

    pub fn note(&self, columns: &BTreeSet<ColumnId>) {
        self.seen().columns.extend(columns);
    }

    pub fn take(&self) -> WrittenColumns {
        let Seen { launched, columns } = std::mem::take(&mut *self.seen());
        let mut sets = launched;
        sets.push(Arc::new(columns));
        sets.sort_by_key(|set| Reverse(set.len()));
        WrittenColumns { sets }
    }
}
