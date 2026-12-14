use crate::{
    schedule::StageAccess,
    stream::{Counts, Record, StreamStore},
    world::World,
};
use anyhow::Result;

pub struct OperatorRun<'a> {
    pub world: &'a World,
    pub counts: &'a Counts,
    pub output: &'a StreamStore,
}

pub trait Operator<R: Record>: Send + Sync + 'static {
    type Output: Record;

    fn access(&self) -> StageAccess {
        StageAccess::default()
    }

    fn run(&self, launch: OperatorRun<'_>, input: &StreamStore) -> Result<()>;
}

pub trait Matching<A: Record, B: Record>: Send + Sync + 'static {
    type Output: Record;

    fn access(&self) -> StageAccess {
        StageAccess::default()
    }

    fn run(&self, launch: OperatorRun<'_>, left: &StreamStore, right: &StreamStore) -> Result<()>;
}
