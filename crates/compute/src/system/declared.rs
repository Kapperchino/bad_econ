use super::{AccessScope, ColumnId, FaultId, SystemSpec, Touch, trace::Trace};
use std::cell::RefCell;

thread_local! {
    static EXPANDING: RefCell<Expanding> = const { RefCell::new(Expanding::Idle) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Access {
    Read,
    Write,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Standpoint {
    Own,
    Claimed,
    WholeRow,
    Live,
    Viewed,
}

impl Standpoint {
    pub(super) fn holds(self) -> bool {
        matches!(self, Self::Own | Self::Claimed | Self::WholeRow)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Glimpse {
    pub access: Access,
    pub column: ColumnId,
    pub standpoint: Standpoint,
}

enum Expanding {
    Idle,
    Checking(SystemSpec),
    Watching(Trace),
}

struct Expansion {
    outer: Expanding,
}

impl Expansion {
    fn begin(expanding: Expanding) -> Self {
        Self {
            outer: EXPANDING.replace(expanding),
        }
    }
}

impl Drop for Expansion {
    fn drop(&mut self) {
        EXPANDING.set(std::mem::replace(&mut self.outer, Expanding::Idle));
    }
}

pub(super) fn expanding<T>(spec: &SystemSpec, expand: impl FnOnce() -> T) -> T {
    let _expansion = Expansion::begin(Expanding::Checking(spec.clone()));
    expand()
}

pub(super) fn watching(expand: impl FnOnce()) -> Trace {
    let _expansion = Expansion::begin(Expanding::Watching(Trace::new()));
    expand();
    match EXPANDING.replace(Expanding::Idle) {
        Expanding::Watching(trace) => trace,
        Expanding::Idle | Expanding::Checking(_) => Trace::default(),
    }
}

fn admit(spec: &SystemSpec, access: Access, column: ColumnId) {
    let among = |touches: &[Touch]| touches.iter().any(|touch| touch.column == column);
    let admitted = match (access, spec.scope) {
        (_, AccessScope::Everything) | (Access::Read, AccessScope::Reads) => true,
        (Access::Read, AccessScope::Listed) => among(&spec.reads) || among(&spec.writes),
        (Access::Write, AccessScope::Listed | AccessScope::Reads) => among(&spec.writes),
    };
    assert!(
        admitted,
        "{} needs {access:?} access to {column}; list the column, or take its raw view as `mut` to \
         write it",
        spec.name
    );
}

pub(super) fn uses_members() {
    EXPANDING.with_borrow_mut(|expanding| {
        if let Expanding::Watching(trace) = expanding {
            trace.uses_members();
        }
    });
}

pub fn address(column: ColumnId) {
    EXPANDING.with_borrow_mut(|expanding| {
        if let Expanding::Watching(trace) = expanding {
            trace.address(column);
        }
    });
}

pub fn glimpse(glimpse: Glimpse) {
    EXPANDING.with_borrow_mut(|expanding| match expanding {
        Expanding::Idle => {}
        Expanding::Checking(spec) => admit(spec, glimpse.access, glimpse.column),
        Expanding::Watching(trace) => trace.saw(glimpse),
    });
}

pub fn touch(access: Access, column: ColumnId) {
    glimpse(Glimpse {
        access,
        column,
        standpoint: Standpoint::Claimed,
    });
}

pub fn touch_read(column: ColumnId) {
    touch(Access::Read, column);
}

pub fn touch_write(column: ColumnId) {
    touch(Access::Write, column);
}

pub fn touch_fault(fault: FaultId) {
    EXPANDING.with_borrow_mut(|expanding| match expanding {
        Expanding::Watching(trace) => trace.raises(fault),
        Expanding::Idle | Expanding::Checking(_) => {}
    });
}

pub fn delegation(mode: super::Delegation) {
    EXPANDING.with_borrow_mut(|expanding| {
        if let Expanding::Watching(trace) = expanding {
            trace.delegation = trace.delegation.max(mode);
        }
    });
}
