mod clock;
mod config;
mod declared;
mod draw;
mod group;
mod instance;
mod unit;

pub use clock::{Clock, ClockInput, ClockInputLaunch, Moment};
pub use config::{Config, ConfigId};
pub(crate) use declared::discovered;
pub use declared::{Access, touch, touch_read, touch_write};
pub use draw::{Draw, Purpose, name_seed};
pub use group::{Group, LaneMode, Winner};
pub use instance::{StreamBinding, StreamBindings, SystemInstance, dispatch};
pub use unit::{Place, PlaceExpand, RowId, SystemParam, Unit};

use crate::{
    fault::FaultId,
    index::IndexId,
    table::{ColumnId, KeyCount, Table},
};
use std::{fmt::Debug, hash::Hash};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Form {
    Rows,
    Threads,
    Raw,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Extent {
    Rows { table: &'static str, keys: KeyCount },
    Records { record: &'static str },
    Dispatched,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lanes {
    Single,
    Plane,
    Fixed(u32),
    Workgroup,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reach {
    Own,
    Any,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Touch {
    pub column: ColumnId,
    pub reach: Reach,
}

impl Touch {
    pub fn every<T: Table>() -> Vec<Self> {
        T::schema()
            .columns
            .iter()
            .map(|column| Self {
                column: column.id,
                reach: Reach::Any,
            })
            .collect()
    }
}

#[derive(Clone, Debug)]
pub struct SystemSpec {
    pub name: &'static str,
    pub form: Form,
    pub extent: Extent,
    pub lanes: Lanes,
    pub reads: Vec<Touch>,
    pub writes: Vec<Touch>,
    pub faults: Vec<FaultId>,
    pub indexes: Vec<IndexId>,
    pub emits: Vec<&'static str>,
    pub configs: Vec<ConfigId>,
    pub tables: Vec<&'static str>,
}

impl SystemSpec {
    pub fn observed(&self) -> Vec<Touch> {
        self.reads
            .iter()
            .copied()
            .chain(self.indexes.iter().map(|index| Touch {
                column: index.column,
                reach: Reach::Any,
            }))
            .collect()
    }
}

pub trait System: Clone + Debug + Eq + Hash + Send + Sync + 'static {
    fn spec(&self) -> SystemSpec;
    fn expand(&self, unit: &Unit<'_>);
}
