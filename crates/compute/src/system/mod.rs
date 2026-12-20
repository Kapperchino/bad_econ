mod access;
mod argument;
mod body;
mod config;
mod declared;
mod dispatch;
mod frame;
mod group;
mod instances;
mod program;
mod resource;
mod stage;
mod streams;
mod tiling;
mod unit;

pub use access::{
    AccessScope, ColumnId, Domain, Fault, FaultId, FilterTouch, Gathering, Grasp, IndexId,
    KeyCount, Reach, TallyId, TallyUse, Touch, View,
};
pub use argument::{ArgumentKey, Arguments, BoundArgument};
pub use bad_econ_macros::FrameArg;
pub use body::{SystemBody, SystemHandle};
pub use config::{Config, ConfigId};
pub use declared::{Access, touch, touch_read, touch_write};
pub use dispatch::dispatch;
pub use frame::{FrameArg, FrameContents};
pub use group::{Group, LaneMode, Winner};
pub use instances::{Chain, Instance};
pub use program::{Binding, Program, ProgramBuilder, ProgramHost, Rows};
pub use resource::{
    Constant, Overlap, Res, ResMut, Resource, ResourceId, ResourceTouch, Sharing, Transient,
};
pub use stage::{Stage, StageInput};
pub use streams::{StreamBinding, StreamBindings};
pub use tiling::*;
pub use unit::{Place, PlaceExpand, RowId, SystemParam, Unit};

use crate::{Device, memo::Memo};
use cubecl::prelude::LaunchArg;
use std::{any::TypeId, fmt::Debug, hash::Hash, sync::Arc};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Form {
    Rows,
    Threads,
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
    Search,
}

impl Lanes {
    pub fn mode(self, device: &Device) -> LaneMode {
        match (self, LaneMode::of(device)) {
            (Self::Plane, mode) => mode,
            (Self::Search, LaneMode::Plane) => LaneMode::Plane,
            (Self::Search, _) => LaneMode::Single,
            _ => LaneMode::Shared,
        }
    }

    pub fn under(self, mode: LaneMode) -> Self {
        match (self, mode) {
            (Self::Search, LaneMode::Plane) => Self::Plane,
            (Self::Search, _) => Self::Single,
            (lanes, _) => lanes,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SystemSpec {
    pub name: &'static str,
    pub form: Form,
    pub extent: Extent,
    pub filter: Option<FilterTouch>,
    pub lanes: Lanes,
    pub scope: AccessScope,
    pub reads: Vec<Touch>,
    pub writes: Vec<Touch>,
    pub faults: Vec<FaultId>,
    pub indexes: Vec<IndexId>,
    pub emits: Vec<&'static str>,
    pub looks: Vec<&'static str>,
    pub configs: Vec<ConfigId>,
    pub resources: Vec<ResourceTouch>,
    pub tables: Vec<&'static str>,
    pub tallies: Vec<TallyUse>,
}

impl SystemSpec {
    pub fn shared<S: System>(system: &S) -> Arc<Self> {
        static SPECS: Memo<TypeId, SystemSpec> = Memo::new();
        const { assert!(size_of::<S>() == 0, "a system carries no state") };
        SPECS.get(TypeId::of::<S>(), || system.spec())
    }

    pub fn sources(&self) -> impl Iterator<Item = ConfigId> {
        self.configs
            .iter()
            .copied()
            .chain(self.resources.iter().filter_map(|resource| resource.source))
    }

    pub fn observed(&self) -> Vec<Touch> {
        self.reads
            .iter()
            .copied()
            .chain(self.indexes.iter().map(|index| Touch {
                column: index.column,
                reach: Reach::Any,
            }))
            .chain(
                self.filter
                    .iter()
                    .flat_map(|filter| filter.reads.iter().copied()),
            )
            .collect()
    }
}

#[derive(Clone, Debug)]
pub struct Cast {
    pub kind: TypeId,
    pub spec: Arc<SystemSpec>,
}

impl Cast {
    pub fn of<S: System>(system: &S) -> Self {
        Self {
            kind: TypeId::of::<S>(),
            spec: SystemSpec::shared(system),
        }
    }
}

pub trait System: Clone + Debug + Eq + Hash + Send + Sync + 'static {
    const FORM: Form;

    fn spec(&self) -> SystemSpec;
    fn expand(&self, unit: &Unit<'_>);
}

pub trait Launched: System {
    type Input: LaunchArg<RuntimeArg: 'static>;
}

pub type Input<S> = <<S as Launched>::Input as LaunchArg>::RuntimeArg;
