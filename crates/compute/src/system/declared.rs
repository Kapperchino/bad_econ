use super::{ColumnId, SystemSpec, Touch};
use std::{cell::RefCell, io::Write, sync::OnceLock};

const DISCOVERY: &str = "BAD_ECON_DISCOVER_ACCESS";

pub fn discovery_session() -> Option<u32> {
    static SESSION: OnceLock<Option<u32>> = OnceLock::new();
    *SESSION.get_or_init(|| std::env::var_os(DISCOVERY).map(|_| std::process::id()))
}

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

fn discover(path: &std::ffi::OsStr, system: &str, access: Access, column: ColumnId) {
    let line = format!("{system}\t{access:?}\t{}\t{}\n", column.table, column.name);
    let written = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| file.write_all(line.as_bytes()));
    assert!(written.is_ok(), "access discovery could not write its log");
}

fn admit(spec: &SystemSpec, access: Access, column: ColumnId) {
    let among = |touches: &[Touch]| touches.iter().any(|touch| touch.column == column);
    let declared = match access {
        Access::Read => among(&spec.reads) || among(&spec.writes),
        Access::Write => among(&spec.writes),
    };
    assert!(
        declared,
        "{} needs {access:?} access to {}::{} but does not declare it",
        spec.name, column.table, column.name
    );
}

pub fn discovered(spec: &SystemSpec, column: ColumnId) -> bool {
    let path = std::env::var_os(DISCOVERY);
    path.iter()
        .for_each(|path| discover(path, spec.name, Access::Write, column));
    path.is_some()
}

pub fn touch(access: Access, column: ColumnId) {
    EXPANDING.with_borrow(|expanding| {
        expanding
            .iter()
            .for_each(|spec| match std::env::var_os(DISCOVERY) {
                Some(path) => discover(&path, spec.name, access, column),
                None => admit(spec, access, column),
            })
    });
}

pub fn touch_read(column: ColumnId) {
    touch(Access::Read, column);
}

pub fn touch_write(column: ColumnId) {
    touch(Access::Write, column);
}
