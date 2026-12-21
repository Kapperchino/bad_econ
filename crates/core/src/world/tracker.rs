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
            .stores()
            .into_iter()
            .map(|(owner, tables)| {
                let words = self
                    .device
                    .read(&tables[0].buffer)
                    .unwrap_or_else(|error| panic!("tracking {owner} failed: {error}"));
                (owner, words)
            })
            .collect()
    }

    fn changed_columns(&self, before: &Contents, after: &Contents) -> BTreeSet<ColumnId> {
        self.tables
            .values()
            .flat_map(|table| {
                let owner = table.storage.owner;
                table.layout.spans().iter().filter_map(move |span| {
                    let cells = table.cells(span);
                    (before[owner][cells.clone()] != after[owner][cells]).then_some(span.column)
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
                let admitted = self.written(&self.lent_all(casts));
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
