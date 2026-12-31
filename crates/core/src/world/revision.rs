use super::World;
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
