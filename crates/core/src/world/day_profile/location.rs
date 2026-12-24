use bad_econ_compute::gpu::{
    ledger::{Doing, Entry, Scope},
    tracing::Trace,
};
use bad_econ_timing::Tag;
use std::{fmt, iter};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Label {
    pub scope: Scope,
    pub name: String,
}

impl Label {
    fn of(entry: &Entry) -> Option<Self> {
        match &entry.doing {
            Doing::Scope { scope, name } => Some(Self {
                scope: *scope,
                name: name.clone(),
            }),
            Doing::Launch { .. } | Doing::Transfer(_) => None,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Location {
    labels: Vec<Label>,
}

impl Location {
    pub(super) fn of(trace: &Trace, tag: Tag) -> Self {
        let around = |tag: &Tag| trace.entry(*tag).map(|entry| entry.within);
        let mut labels = iter::successors(Some(tag), around)
            .filter_map(|tag| trace.entry(tag).and_then(Label::of))
            .collect::<Vec<_>>();
        labels.reverse();
        Self { labels }
    }

    pub(super) fn any_day(self) -> Self {
        let labels = self.labels.into_iter();
        Self {
            labels: labels.filter(|label| label.scope != Scope::Day).collect(),
        }
    }

    pub(super) fn enclosing(&self) -> impl Iterator<Item = Self> {
        (1..=self.labels.len()).map(|depth| Self {
            labels: self.labels[..depth].to_vec(),
        })
    }

    pub fn labels(&self) -> &[Label] {
        &self.labels
    }

    pub fn named(&self, scope: Scope) -> Option<&str> {
        self.labels
            .iter()
            .rev()
            .find(|label| label.scope == scope)
            .map(|label| label.name.as_str())
    }
}

impl fmt::Display for Location {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names = self.labels.iter().map(|label| label.name.as_str());
        match self.labels.is_empty() {
            true => formatter.write_str("between phases"),
            false => formatter.write_str(&names.collect::<Vec<_>>().join(" > ")),
        }
    }
}
