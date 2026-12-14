mod access;
mod argument;
mod body;
mod config;
mod declared;
mod dispatch;
mod group;
mod stage;
mod streams;
mod tiling;
mod unit;

pub use access::{ColumnId, Domain, Fault, FaultId, IndexId, KeyCount, Reach, Touch};
pub use argument::{ArgumentKey, Arguments, BoundArgument};
pub use body::{SystemBody, SystemHandle};
pub use config::{Config, ConfigId};
pub use declared::{Access, discovered, discovery_session, touch, touch_read, touch_write};
pub use dispatch::dispatch;
pub use group::{Group, LaneMode, Winner};
pub use stage::{Stage, StageInput};
pub use streams::{StreamBinding, StreamBindings};
pub use tiling::*;
pub use unit::{Place, PlaceExpand, RowId, Spread, SystemParam, Unit};

use std::{
    any::TypeId,
    collections::BTreeMap,
    fmt::Debug,
    hash::Hash,
    sync::{Arc, RwLock},
};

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
    pub fn shared<S: System>(system: &S) -> Arc<Self> {
        static SPECS: RwLock<BTreeMap<TypeId, Arc<SystemSpec>>> = RwLock::new(BTreeMap::new());
        const { assert!(size_of::<S>() == 0, "a system carries no state") };
        let kind = TypeId::of::<S>();
        let known = SPECS.read().expect("system specs").get(&kind).cloned();
        known.unwrap_or_else(|| {
            SPECS
                .write()
                .expect("system specs")
                .entry(kind)
                .or_insert_with(|| Arc::new(system.spec()))
                .clone()
        })
    }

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
    const FORM: Form;

    fn spec(&self) -> SystemSpec;
    fn expand(&self, unit: &Unit<'_>);
}
