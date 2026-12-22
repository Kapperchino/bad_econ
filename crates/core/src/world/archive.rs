use super::{
    Store, TableStore, Tables,
    footprint::Trail,
    store::Supplies,
    written::{Written, WrittenColumns},
};
use crate::{policy::PolicyPlan, system::Moment, table::ColumnId};
use anyhow::{Context, Result};
use bad_econ_compute::{
    Device,
    gpu::{
        device::WordRange,
        snapshot::{AuditedBuffer, Blocks, SnapshotCopy},
    },
};
use burn_wgpu::CubeTensor;
use std::{collections::BTreeMap, ops::Range, sync::Arc};

#[derive(Clone)]
pub(super) struct Boundary {
    pub tables: Tables,
    pub policies: Arc<PolicyPlan>,
    pub identities: BTreeMap<&'static str, u64>,
    pub moment: Moment,
    pub supplies: Supplies,
}

struct AuditedStore {
    store: Store,
    audited: AuditedBuffer,
    copy: SnapshotCopy,
}

enum Kept {
    Pending,
    Saved(AuditedStore),
}

impl Kept {
    fn saved(&self) -> Option<&AuditedStore> {
        match self {
            Self::Pending => None,
            Self::Saved(saved) => Some(saved),
        }
    }

    fn into_saved(self) -> Option<AuditedStore> {
        match self {
            Self::Pending => None,
            Self::Saved(saved) => Some(saved),
        }
    }
}

fn changed(store: &Store, columns: &WrittenColumns, words: usize) -> Blocks {
    let spans = store
        .tables()
        .iter()
        .flat_map(|table| table.cells_of(|column| columns.contains(&column)));
    Blocks::covering(spans, words).bridged()
}

impl AuditedStore {
    fn words(&self) -> usize {
        self.store
            .buffer()
            .map_or(0, |live| live.meta.num_elements())
    }

    fn sized(held: Option<Self>, device: &Device, store: Store, words: usize) -> Self {
        match held {
            Some(held) if held.words() == words => Self { store, ..held },
            held => Self {
                store,
                audited: held
                    .map(|held| held.audited)
                    .unwrap_or_default()
                    .extended(device, words),
                copy: SnapshotCopy::new(device, words),
            },
        }
    }

    fn saved(
        held: Option<Self>,
        device: &Device,
        live: &CubeTensor,
        store: Store,
        columns: &WrittenColumns,
        marked: Range<usize>,
    ) -> Self {
        let words = live.meta.num_elements();
        let blocks = match &held {
            Some(held) if held.store.lies_like(&store) => changed(&store, columns, words),
            _ => Blocks::covering(store.tables().iter().map(TableStore::region), words),
        };
        let next = Self::sized(held, device, store, words);
        next.copy
            .save_blocks(device, live, &next.audited, &blocks, marked);
        next
    }

    fn restore(&self, device: &Device, columns: &WrittenColumns) {
        self.store.buffer().iter().for_each(|live| {
            let blocks = changed(&self.store, columns, live.meta.num_elements());
            self.audited.restore_blocks(device, live, &blocks);
        });
    }
}

#[derive(Default)]
pub(super) struct Archive {
    kept: BTreeMap<&'static str, Kept>,
    trails: BTreeMap<&'static str, Trail>,
    boundary: Option<Boundary>,
}

impl Archive {
    pub fn keep(&mut self, owner: &'static str) {
        self.kept.entry(owner).or_insert(Kept::Pending);
    }

    pub fn keeps(&self, table: &TableStore) -> bool {
        self.kept.contains_key(table.storage.owner)
    }

    fn saved(&self, owner: &str) -> Option<&AuditedStore> {
        self.kept.get(owner).and_then(Kept::saved)
    }

    fn held(&self, name: &str) -> Result<&AuditedStore> {
        let owner = self.table(name)?.storage.owner;
        self.saved(owner)
            .with_context(|| format!("no audited copy of {name} is kept"))
    }

    pub fn holds(&self, table: &TableStore) -> bool {
        self.saved(table.storage.owner).is_some()
    }

    pub fn holds_a_day(&self) -> bool {
        self.boundary.is_some()
    }

    pub fn follow(&mut self, owner: &'static str) -> Trail {
        self.trails.entry(owner).or_default().clone()
    }

    pub fn lose_trail(&self, owner: &str) {
        self.trails.get(owner).into_iter().for_each(Trail::lose);
    }

    pub fn retrace(
        &self,
        device: &Device,
        table: &TableStore,
        columns: &[ColumnId],
        seats: Option<&'static str>,
    ) {
        let owner = table.storage.owner;
        let marks = self
            .saved(owner)
            .filter(|held| held.store.tables().iter().any(|kept| kept.lies_like(table)))
            .and_then(|held| held.copy.marks());
        let trail = self
            .trails
            .get(owner)
            .unwrap_or_else(|| panic!("nothing follows the footprint of {owner}"));
        match marks {
            Some(marks) => {
                device.clear(marks);
                trail.follow(table, columns, marks.clone(), seats);
            }
            None => trail.lose(),
        }
    }

    pub fn store(&self, name: &str) -> Result<&Store> {
        Ok(&self.held(name)?.store)
    }

    pub fn recall(&self, device: &Device, name: &str) -> Result<Store> {
        let held = self.held(name)?;
        let buffer = device.state_buffer(held.words());
        held.audited.restore(device, &buffer);
        Ok(held.store.moved(&buffer))
    }

    pub fn additional_words(&self, owner: &str, words: usize) -> usize {
        self.saved(owner)
            .map_or(words, |held| held.audited.additional_words(words))
    }

    pub fn save(&mut self, device: &Device, boundary: Boundary, written: &Written) {
        let columns = &written.take();
        let mut held = std::mem::take(&mut self.kept);
        self.kept = boundary
            .tables
            .stores()
            .into_iter()
            .filter_map(|(owner, tables)| Some((owner, held.remove(owner)?, tables)))
            .map(|(owner, kept, tables)| {
                let store = Store::of(owner, tables.into_iter().cloned().collect());
                let live = store.buffer().expect("a store holds a table").clone();
                let marked = self.trails.get(owner).map_or(0..0, Trail::region);
                let saved =
                    AuditedStore::saved(kept.into_saved(), device, &live, store, columns, marked);
                (owner, Kept::Saved(saved))
            })
            .collect();
        self.trails.values().for_each(Trail::lose);
        self.boundary = Some(boundary);
    }

    pub fn rewind(&mut self, device: &Device, written: &Written) -> Option<Boundary> {
        let boundary = self.boundary.clone()?;
        let columns = &written.take();
        self.trails.values().for_each(Trail::lose);
        self.kept.retain(|_, kept| matches!(kept, Kept::Saved(_)));
        self.kept
            .values()
            .filter_map(Kept::saved)
            .for_each(|store| store.restore(device, columns));
        Some(boundary)
    }

    pub fn tables(&self) -> Option<&Tables> {
        self.boundary.as_ref().map(|boundary| &boundary.tables)
    }

    pub fn table(&self, name: &str) -> Result<&TableStore> {
        self.boundary
            .as_ref()
            .and_then(|boundary| boundary.tables.get(name))
            .filter(|table| self.saved(table.storage.owner).is_some())
            .with_context(|| format!("no audited copy of {name} is kept"))
    }

    pub fn pieces(
        &self,
        table: &TableStore,
        words: Range<usize>,
    ) -> impl Iterator<Item = WordRange<'_>> {
        let held = self.saved(table.storage.owner).expect("an audited store");
        held.audited.pieces(words)
    }
}
