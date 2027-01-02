mod emit;
mod granted;
mod parts;
mod records;
mod store;

pub use bad_econ_compute::storage::{
    strip::{Strip, starts},
    tiles::{Words, WordsExpand},
};
pub use emit::{Emit, StreamInput, StreamInputExpand, StreamInputLaunch};
pub use granted::{Granted, GrantedHost};
pub use parts::{Part, PartInput, PartInputExpand, PartInputLaunch, Parts};
pub use records::Records;
pub(crate) use store::Layout;
pub use store::{Counts, DISPATCH_GROUPS, Placed, StreamStore};

use crate::{system::System, table::Column};
use bad_econ_compute::kernel::prelude::*;
use std::fmt::Debug;

pub trait Record: RecordLoad {
    const NAME: &'static str;
    const WORDS: usize;
    type Host: Copy + Debug + PartialEq;

    fn fields() -> Vec<FieldSpan>;
    fn decode(words: &[u32], capacity: usize, row: usize) -> Self::Host;
    fn encode(hosts: &[Self::Host], capacity: usize) -> Vec<u32>;
}

pub trait Emitting: System {
    type Record: Record;
}

#[device_fn]
pub trait RecordLoad: KernelType + Sized + 'static {
    fn load(words: &Words, capacity: u32, row: u32) -> Self;
    fn store(words: &mut Words, capacity: u32, row: u32, value: Self);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FieldSpan {
    pub start: u32,
    pub words: u32,
}

impl FieldSpan {
    pub const fn of<F: FieldMarker>() -> Self {
        Self {
            start: F::START as u32,
            words: F::Value::WORDS as u32,
        }
    }
}

pub trait FieldMarker: 'static {
    type Record: Record;
    type Value: Column;
    const START: usize;
}

impl bad_econ_compute::kernel::Symbol for FieldSpan {
    fn capture(
        &self,
        _: &bad_econ_compute::kernel::Scope,
        _: bad_econ_compute::kernel::Capture,
    ) -> Self {
        *self
    }
}
