use super::{Store, TableStore, Tables, store::Supplies};
use crate::{policy::PolicyPlan, system::Moment};
use anyhow::{Context, Result};
use bad_econ_compute::{
    Device,
    gpu::{
        device::{Piece, WordRange},
        packed::{Measured, PackedBuffer},
    },
};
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
    packed: PackedBuffer,
}

struct MeasuredStore {
    store: Store,
    measured: Measured,
}

impl AuditedStore {
    fn restore(&self, device: &Device) {
        self.packed
            .unpack(device, 0..self.packed.words(), self.store.live());
    }

    fn additional_words(&self, words: usize) -> usize {
        let wider = words.saturating_sub(self.packed.words());
        (self.packed.held_words() * wider).div_ceil(self.packed.words())
    }

    fn piece(&self, device: &Device, words: Range<usize>) -> Option<Piece> {
        (!words.is_empty()).then(|| {
            let piece = device.empty(words.len());
            self.packed.unpack(device, words, &piece);
            Piece::whole(piece)
        })
    }
}

impl MeasuredStore {
    fn of(device: &Device, held: Option<AuditedStore>, store: Store) -> Self {
        let held = held.map(|held| held.packed);
        Self {
            measured: Measured::of(device, store.live(), held),
            store,
        }
    }

    fn total(&self) -> WordRange<'_> {
        self.measured.total()
    }

    fn saved(self, device: &Device, total: usize) -> AuditedStore {
        AuditedStore {
            packed: self.measured.pack(device, self.store.live(), total),
            store: self.store,
        }
    }
}

#[derive(Default)]
pub(super) struct Archive {
    kept: BTreeMap<&'static str, Option<AuditedStore>>,
    boundary: Option<Boundary>,
}

impl Archive {
    pub fn keep(&mut self, owner: &'static str) {
        self.kept.entry(owner).or_default();
    }

    pub fn keeps(&self, table: &TableStore) -> bool {
        self.kept.contains_key(table.storage.owner)
    }

    fn saved(&self, owner: &str) -> Option<&AuditedStore> {
        self.kept.get(owner)?.as_ref()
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

    pub fn store(&self, name: &str) -> Result<&Store> {
        Ok(&self.held(name)?.store)
    }

    pub fn recall(&self, device: &Device, name: &str) -> Result<Store> {
        let held = self.held(name)?;
        let words = held.packed.words();
        let buffer = device.state_buffer(words);
        held.packed.unpack(device, 0..words, &buffer);
        Ok(held.store.moved(&buffer))
    }

    pub fn additional_words(&self, owner: &str, words: usize) -> usize {
        self.saved(owner)
            .map_or(words, |held| held.additional_words(words))
    }

    pub fn save(&mut self, device: &Device, boundary: Boundary) -> Result<()> {
        let mut held = std::mem::take(&mut self.kept);
        let measured = boundary
            .tables
            .stores()
            .into_iter()
            .filter_map(|(owner, tables)| Some((owner, held.remove(owner)?, tables)))
            .map(|(owner, held, tables)| {
                let store = Store::of(owner, tables.into_iter().cloned().collect());
                MeasuredStore::of(device, held, store)
            })
            .collect::<Vec<_>>();
        let totals = device.read_batch(measured.iter().map(MeasuredStore::total))?;
        self.kept = measured
            .into_iter()
            .zip(totals)
            .map(|(measured, total)| {
                let saved = measured.saved(device, total[0] as usize);
                (saved.store.owner(), Some(saved))
            })
            .collect();
        self.boundary = Some(boundary);
        Ok(())
    }

    pub fn rewind(&mut self, device: &Device) -> Option<Boundary> {
        let boundary = self.boundary.clone()?;
        self.kept.retain(|_, saved| saved.is_some());
        let saved = self.kept.values().flatten();
        saved.for_each(|store| store.restore(device));
        Some(boundary)
    }

    pub fn tables(&self) -> Option<&Tables> {
        self.boundary.as_ref().map(|boundary| &boundary.tables)
    }

    pub fn table(&self, name: &str) -> Result<&TableStore> {
        self.tables()
            .and_then(|tables| tables.get(name))
            .filter(|table| self.holds(table))
            .with_context(|| format!("no audited copy of {name} is kept"))
    }

    pub fn piece(&self, device: &Device, table: &TableStore, words: Range<usize>) -> Option<Piece> {
        let held = self.saved(table.storage.owner).expect("an audited store");
        held.piece(device, words)
    }
}
