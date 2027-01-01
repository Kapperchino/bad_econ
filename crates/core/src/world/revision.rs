use super::{
    World,
    store::{Source, Supply},
};
use crate::system::ConfigId;
use crate::table::ColumnId;
use std::sync::Arc;

#[derive(Default)]
pub(crate) struct Revisions(Vec<Revision>);

struct Revision {
    stamp: Arc<()>,
    rows: usize,
    origin: usize,
    lattice: Option<crate::table::LatticeShape>,
}

impl Revisions {
    pub fn of(world: &World, columns: &[ColumnId]) -> Self {
        Self(
            columns
                .iter()
                .map(|column| {
                    let table = world.table(column.table);
                    Revision {
                        stamp: table.derived.revision(*column),
                        rows: table.rows,
                        origin: table.origin,
                        lattice: table.lattice,
                    }
                })
                .collect(),
        )
    }

    pub fn matches(&self, world: &World, columns: &[ColumnId]) -> bool {
        self.0.len() == columns.len()
            && self.0.iter().zip(columns).all(|(revision, column)| {
                let table = world.table(column.table);
                revision.rows == table.rows
                    && revision.origin == table.origin
                    && revision.lattice == table.lattice
                    && Arc::ptr_eq(&revision.stamp, &table.derived.revision(*column))
            })
    }
}

#[derive(Default)]
pub(crate) struct RuleSnapshot {
    revisions: Revisions,
    settings: Vec<Supply>,
}

impl RuleSnapshot {
    pub fn available(world: &World, settings: &[ConfigId]) -> bool {
        settings.iter().all(|id| {
            matches!(
                world.supplies.get(id).map(AsRef::as_ref),
                Some(Source::Fixed(_))
            )
        })
    }

    pub fn of(world: &World, columns: &[ColumnId], settings: &[ConfigId]) -> Self {
        Self {
            revisions: Revisions::of(world, columns),
            settings: settings
                .iter()
                .map(|id| world.supplies[id].clone())
                .collect(),
        }
    }

    pub fn matches(&self, world: &World, columns: &[ColumnId], settings: &[ConfigId]) -> bool {
        self.revisions.matches(world, columns) && self.settings_match(world, settings)
    }

    pub fn settings_match(&self, world: &World, settings: &[ConfigId]) -> bool {
        self.settings.len() == settings.len()
            && settings.iter().zip(&self.settings).all(|(id, supply)| {
                world
                    .supplies
                    .get(id)
                    .is_some_and(|active| Arc::ptr_eq(active, supply))
            })
    }
}
