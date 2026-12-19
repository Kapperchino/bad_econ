use super::{AccessScope, ColumnId, SystemSpec, Touch};
use std::cell::RefCell;

thread_local! {
    static EXPANDING: RefCell<Option<SystemSpec>> = const { RefCell::new(None) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
}

struct Expansion {
    outer: Option<SystemSpec>,
}

impl Drop for Expansion {
    fn drop(&mut self) {
        EXPANDING.set(self.outer.take());
    }
}

pub(super) fn expanding<T>(spec: &SystemSpec, expand: impl FnOnce() -> T) -> T {
    let _expansion = Expansion {
        outer: EXPANDING.replace(Some(spec.clone())),
    };
    expand()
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
        "{} needs {access:?} access to {}::{}; list the column, or take its raw view as `mut` to \
         write it",
        spec.name, column.table, column.name
    );
}

pub fn touch(access: Access, column: ColumnId) {
    EXPANDING.with_borrow(|expanding| {
        expanding
            .iter()
            .for_each(|spec| admit(spec, access, column));
    });
}

pub fn touch_read(column: ColumnId) {
    touch(Access::Read, column);
}

pub fn touch_write(column: ColumnId) {
    touch(Access::Write, column);
}
