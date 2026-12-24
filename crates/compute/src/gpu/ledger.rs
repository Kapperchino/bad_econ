use bad_econ_timing::{Moment, Span, Tag};
use std::sync::{Mutex, MutexGuard, PoisonError};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Scope {
    Day,
    Phase,
    Stage,
    Market,
    Round,
    Step,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transfer {
    Read { bytes: u64 },
    Write { bytes: u64 },
    Sync,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Doing {
    Scope { scope: Scope, name: String },
    Launch { system: String, rows: Option<usize> },
    Transfer(Transfer),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub within: Tag,
    pub doing: Doing,
    pub span: Span,
}

#[derive(Default)]
pub struct Ledger {
    entries: Mutex<Vec<Option<Entry>>>,
}

impl Ledger {
    fn entries(&self) -> MutexGuard<'_, Vec<Option<Entry>>> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn reserve(&self) -> Tag {
        let mut entries = self.entries();
        entries.push(None);
        Tag::at(entries.len())
    }

    pub fn enter<T>(&self, work: impl FnOnce() -> T, doing: impl FnOnce(&T) -> Doing) -> T {
        let within = Tag::current();
        let tag = self.reserve();
        let began = Moment::now();
        let outcome = tag.within(work);
        let ended = Moment::now();
        let entry = Entry {
            within,
            doing: doing(&outcome),
            span: Span { began, ended },
        };
        self.entries()[tag.index() - 1] = Some(entry);
        outcome
    }

    pub fn take(&self) -> Vec<Option<Entry>> {
        std::mem::take(&mut *self.entries())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scope(scope: Scope, name: &str) -> Doing {
        let name = name.to_string();
        Doing::Scope { scope, name }
    }

    #[test]
    fn entries_know_what_they_ran_within() {
        let ledger = Ledger::default();
        let reading = |bytes: &u64| Doing::Transfer(Transfer::Read { bytes: *bytes });
        ledger.enter(
            || {
                ledger.enter(|| 8, reading);
                ledger.enter(|| (), |()| scope(Scope::Round, "round 1"));
            },
            |()| scope(Scope::Day, "day 1"),
        );
        let entries = ledger.take().into_iter().flatten().collect::<Vec<_>>();
        let within = entries.iter().map(|entry| entry.within);
        assert_eq!(
            within.collect::<Vec<_>>(),
            [Tag::NONE, Tag::at(1), Tag::at(1)]
        );
        assert_eq!(entries[0].doing, scope(Scope::Day, "day 1"));
        assert_eq!(entries[1].doing, reading(&8));
        assert!(entries[0].span.overlap(entries[2].span) == entries[2].span.nanoseconds());
        assert_eq!(Tag::current(), Tag::NONE);
    }
}
