use super::World;
use crate::table::ColumnId;
use bad_econ_compute::system::Cast;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::OnceLock,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tracking {
    Off,
    Writes,
}

impl Tracking {
    fn current() -> Self {
        static TRACKING: OnceLock<Tracking> = OnceLock::new();
        *TRACKING.get_or_init(|| match std::env::var_os("BAD_ECON_TRACK_WRITES") {
            Some(_) => Self::Writes,
            None => Self::Off,
        })
    }
}

type Contents = BTreeMap<&'static str, Vec<u32>>;

impl World {
    fn contents(&self) -> Contents {
        self.tables
            .iter()
            .map(|(&name, table)| {
                let words = self
                    .device
                    .read(&table.buffer)
                    .unwrap_or_else(|error| panic!("tracking {name} failed: {error}"));
                (name, words)
            })
            .collect()
    }

    fn changed_columns(&self, before: &Contents, after: &Contents) -> BTreeSet<ColumnId> {
        self.tables
            .iter()
            .flat_map(|(name, table)| {
                table.layout.spans().iter().filter_map(move |span| {
                    let start = table.base + span.start as usize * table.stride;
                    let cells = start..start + span.row_words() as usize * table.stride;
                    (before[name][cells.clone()] != after[name][cells]).then_some(span.column)
                })
            })
            .collect()
    }

    pub(super) fn tracked(&self, casts: &[Cast], launch: impl FnOnce()) {
        match Tracking::current() {
            Tracking::Off => launch(),
            Tracking::Writes => {
                let before = self.contents();
                launch();
                let changed = self.changed_columns(&before, &self.contents());
                let admitted = self.written(casts);
                let undeclared = changed.difference(&admitted).copied().collect::<Vec<_>>();
                assert!(
                    undeclared.is_empty(),
                    "{} changed undeclared columns: {undeclared:?}",
                    casts
                        .iter()
                        .map(|cast| cast.spec.name)
                        .collect::<Vec<_>>()
                        .join(" + ")
                );
            }
        }
    }
}
