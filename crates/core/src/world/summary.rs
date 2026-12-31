use super::TableStore;
use crate::table::ColumnId;
use std::{
    collections::BTreeSet,
    sync::{Mutex, Weak},
};

pub enum SummarySource {
    Report,
    Always,
    Columns(Vec<ColumnId>),
}

pub enum SummaryMode {
    Report,
    Incremental,
}

pub struct SummaryPlan {
    total: ColumnId,
    sources: Vec<SummarySource>,
    watched: BTreeSet<ColumnId>,
}

impl SummaryPlan {
    pub fn new(total: ColumnId, sources: impl IntoIterator<Item = SummarySource>) -> Self {
        let sources = sources.into_iter().collect::<Vec<_>>();
        let watched = sources
            .iter()
            .filter_map(|source| match source {
                SummarySource::Columns(columns) => Some(columns.iter().copied()),
                _ => None,
            })
            .flatten()
            .collect();
        Self {
            total,
            sources,
            watched,
        }
    }

    pub fn refresh(
        &'static self,
        input: &TableStore,
        output: &TableStore,
        mode: SummaryMode,
        measure: impl FnOnce(&[u32]),
    ) {
        let previous = input.derived.take_summary(self, output);
        let flags = match mode {
            SummaryMode::Report => vec![1; self.sources.len()],
            SummaryMode::Incremental => self.incremental(&previous),
        };
        measure(&flags);
        input.derived.store_summary(self, output);
    }

    fn incremental(&self, previous: &BTreeSet<ColumnId>) -> Vec<u32> {
        self.sources
            .iter()
            .map(|source| match source {
                SummarySource::Report => 0,
                SummarySource::Always => 1,
                SummarySource::Columns(columns) => u32::from(
                    columns.is_empty() || columns.iter().any(|column| !previous.contains(column)),
                ),
            })
            .collect()
    }
}

#[derive(Default)]
pub(super) struct CachedSums {
    plan: Option<&'static SummaryPlan>,
    output: Weak<Mutex<super::store::DerivedStores>>,
    current: BTreeSet<ColumnId>,
}

impl CachedSums {
    pub fn new(
        plan: &'static SummaryPlan,
        output: Weak<Mutex<super::store::DerivedStores>>,
    ) -> Self {
        Self {
            plan: Some(plan),
            output,
            current: plan.watched.clone(),
        }
    }

    pub fn take(
        &mut self,
        plan: &'static SummaryPlan,
        output: Weak<Mutex<super::store::DerivedStores>>,
    ) -> BTreeSet<ColumnId> {
        let same = self.plan.is_some_and(|active| std::ptr::eq(active, plan))
            && self.output.ptr_eq(&output);
        let previous = std::mem::take(self);
        match same {
            true => previous.current,
            false => BTreeSet::new(),
        }
    }

    pub fn wrote(&mut self, changed: &BTreeSet<ColumnId>) {
        if self.plan.is_some_and(|plan| changed.contains(&plan.total)) {
            self.current.clear();
        } else {
            self.current.retain(|column| !changed.contains(column));
        }
    }
}
