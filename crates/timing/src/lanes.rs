use crate::Tag;
use std::sync::{Arc, Mutex, PoisonError};

static TARGETS: Mutex<Option<Arc<[String]>>> = Mutex::new(None);

pub struct LaneCapture(());

impl LaneCapture {
    pub fn select(systems: &[String]) -> Option<Self> {
        let mut targets = TARGETS.lock().unwrap_or_else(PoisonError::into_inner);
        (targets.is_none() && !systems.is_empty()).then(|| {
            *targets = Some(systems.into());
            Self(())
        })
    }

    pub fn enabled() -> bool {
        TARGETS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some()
    }

    pub(crate) fn targets() -> Option<Arc<[String]>> {
        TARGETS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl Drop for LaneCapture {
    fn drop(&mut self) {
        *TARGETS.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneCount {
    pub tag: Tag,
    pub shader: Arc<str>,
    pub width: usize,
    pub line: usize,
    pub lines: usize,
    pub kind: &'static str,
    pub logs: usize,
    pub active: u64,
    pub visits: u64,
    pub reached: Option<u64>,
    pub first: Option<u64>,
    pub second: Option<u64>,
    pub divisions: usize,
    pub statements: usize,
}
