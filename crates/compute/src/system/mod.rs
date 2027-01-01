mod access;
mod argument;
mod body;
mod config;
mod declared;
mod dispatch;
mod frame;
mod group;
mod instances;
mod optional;
mod program;
mod resource;
mod source;
mod stage;
mod streams;
mod tiling;
mod trace;
mod unit;

pub use access::{
    AccessScope, ColumnId, Domain, Fault, FaultId, FilterTouch, Gathering, Gift, GiftKind, Grasp,
    IndexId, KeyCount, NumericKey, RankOrder, Reach, Settling, Survey, SurveyKind, TallyId,
    TallyUse, TieKey, Touch, View,
};
pub use argument::{ArgumentKey, Arguments, BoundArgument, StandIn};
pub use bad_econ_macros::FrameArg;
pub use body::{SystemBody, SystemHandle};
pub use config::{CONFIG_LABEL, Config, ConfigId};
pub use declared::{
    Access, Glimpse, RowEdit, Standpoint, address, delegation, function_info, glimpse, reference,
    row_access, touch, touch_fault, touch_read, touch_write,
};
pub use dispatch::dispatch;
pub use frame::{FrameArg, FrameContents};
pub use group::{Group, LaneMode, Winner};
pub use instances::{Chain, Instance, InstanceArgument};
pub use program::{
    Binding, CallInput, CallInputLaunch, Calls, Footing, Program, ProgramBuilder, ProgramHost, Rows,
};
pub use resource::{Constant, Overlap, Res, ResMut, Resource, ResourceId, ResourceTouch, Sharing};
pub use source::{FunctionInfo, RuleSource, SourceWork};
pub use stage::{Stage, StageInput};
pub use streams::{StreamBinding, StreamBindings};
pub use tiling::*;
pub use trace::{Delegation, RuleTrace};
pub use trace::{Exposure, StandIns, Standings, Trace, Tracing, traced};
pub use unit::{Place, PlaceExpand, RowId, Spare, SystemParam, Unit};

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
    Listed { list: &'static str },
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
            (Self::Search, LaneMode::Shared) => Self::Workgroup,
            (Self::Search, LaneMode::Single) => Self::Single,
            (lanes, _) => lanes,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Walk {
    InOrder,
    ThroughSpace(Survey),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Echoing {
    Silent,
    EveryRow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyWrites {
    Partitioned,
    Unproven,
}

#[derive(Clone, Debug)]
pub struct DrawAlias {
    pub table: &'static str,
    pub name: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Journal {
    pub column: ColumnId,
    pub watcher: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Cardinality {
    Rows,
    Pairs(&'static str),
    Outer(&'static str),
    Chain(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Temporary {
    pub cardinality: Cardinality,
    pub name: &'static str,
    pub source: &'static str,
    pub owners: Option<&'static str>,
    pub width: usize,
}

#[derive(Clone, Debug)]
pub struct SystemSpec {
    pub functions: Vec<FunctionInfo>,
    pub temporaries: Vec<Temporary>,
    pub journals: Vec<Journal>,
    pub location: &'static str,
    pub draws_with: Option<DrawAlias>,
    pub name: &'static str,
    pub form: Form,
    pub extent: Extent,
    pub filter: Option<FilterTouch>,
    pub lanes: Lanes,
    pub key_writes: KeyWrites,
    pub whole_rows: Vec<&'static str>,
    pub aligned_rows: Vec<&'static str>,
    pub deferred_rows: Vec<&'static str>,
    pub scope: AccessScope,
    pub reads: Vec<Touch>,
    pub writes: Vec<Touch>,
    pub past: Vec<ColumnId>,
    pub faults: Vec<FaultId>,
    pub indexes: Vec<IndexId>,
    pub surveys: Vec<Survey>,
    pub gifts: Vec<Gift>,
    pub emits: Vec<&'static str>,
    pub looks: Vec<&'static str>,
    pub configs: Vec<ConfigId>,
    pub resources: Vec<ResourceTouch>,
    pub tables: Vec<&'static str>,
    pub opened: Vec<&'static str>,
    pub loose: Vec<&'static str>,
    pub spare: Spare,
    pub tallies: Vec<TallyUse>,
    pub tracing: Tracing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpecKey {
    system: TypeId,
    standings: u64,
}

impl SpecKey {
    pub fn of<S: System>(standings: &Standings) -> Self {
        Self::traced::<S>(standings.digest())
    }

    fn traced<S: System>(standings: u64) -> Self {
        Self {
            system: TypeId::of::<S>(),
            standings,
        }
    }
}

impl SystemSpec {
    fn exclusive(&self, touch: &Touch) -> bool {
        match (touch.reach, self.lanes, self.extent) {
            (
                Reach::Own,
                Lanes::Single,
                Extent::Rows {
                    keys: KeyCount::Fixed(1),
                    ..
                }
                | Extent::Records { .. }
                | Extent::Listed { .. },
            ) => true,
            (Reach::Own, Lanes::Single, Extent::Rows { table, .. }) => {
                self.key_writes == KeyWrites::Partitioned
                    && touch.column.table == table
                    && self.tables.iter().filter(|&&name| name == table).count() == 1
            }
            _ => false,
        }
    }

    pub fn claimed_writes(&self) -> impl Iterator<Item = ColumnId> {
        self.writes
            .iter()
            .filter(|touch| {
                !self.exclusive(touch) && !self.gifts.iter().any(|gift| gift.column == touch.column)
            })
            .map(|touch| touch.column)
    }

    pub fn shared<S: System>(system: &S) -> Arc<Self> {
        Self::under(system, &Standings::Withheld)
    }

    pub fn under<S: System>(system: &S, standings: &Standings) -> Arc<Self> {
        static SPECS: Memo<SpecKey, SystemSpec> = Memo::new();
        const { assert!(size_of::<S>() == 0, "a system carries no state") };
        SPECS.get(SpecKey::of::<S>(standings), || system.spec_under(standings))
    }

    pub fn sources(&self) -> impl Iterator<Item = ConfigId> {
        self.configs
            .iter()
            .copied()
            .chain(self.resources.iter().filter_map(|resource| resource.source))
    }

    pub fn walk(&self) -> Walk {
        let settled = |survey: &&Survey| match (survey.kind, self.extent) {
            (SurveyKind::Nearby, Extent::Rows { table, keys }) => {
                survey.column.table == table && keys == KeyCount::Fixed(1)
            }
            _ => false,
        };
        match (&self.filter, self.form, self.lanes) {
            (None, Form::Rows, Lanes::Single) => self
                .surveys
                .iter()
                .find(settled)
                .map_or(Walk::InOrder, |&survey| Walk::ThroughSpace(survey)),
            _ => Walk::InOrder,
        }
    }

    pub fn execution_reason(&self) -> &'static str {
        match () {
            _ if self.functions.iter().any(FunctionInfo::requires_turn) => {
                "repeat to preserve time, draws or actions"
            }
            _ if self.filter.is_some() => "selection determines the active rows",
            _ if !self.faults.is_empty() => "repeat to preserve fault reporting",
            _ if !self.gifts.is_empty() || !self.emits.is_empty() || !self.tallies.is_empty() => {
                "repeat to apply events or transfers"
            }
            _ if !self.resources.is_empty() || !self.configs.is_empty() => {
                "dynamic settings or resource bindings"
            }
            _ if self.writes.is_empty() => "no reusable column outputs",
            _ if self.rule_table().is_none() => "cooperative or specialized traversal",
            _ if self.tracing.rule().is_some_and(|r| r.derived.is_some()) => {
                "output layout or stage composition requires a refresh"
            }
            _ if self.tracing.rule().is_some() => "reads an output or depends on changing inputs",
            _ => "no independent result proven",
        }
    }

    pub fn rule_table(&self) -> Option<&'static str> {
        match (
            self.extent,
            &self.filter,
            self.form,
            self.lanes,
            self.walk(),
        ) {
            (Extent::Rows { table, .. }, None, Form::Rows, Lanes::Single, Walk::InOrder) => {
                Some(table)
            }
            _ => None,
        }
    }

    pub fn visits_all_rows(&self) -> Option<&'static str> {
        match (self.extent, &self.filter, self.form, self.lanes) {
            (
                Extent::Rows {
                    table,
                    keys: KeyCount::Fixed(1),
                },
                None,
                Form::Rows,
                Lanes::Single,
            ) if self.walk() == Walk::InOrder => Some(table),
            _ => None,
        }
    }

    pub fn echoing(&self) -> Echoing {
        let visited = self.visits_all_rows();
        let alone = self.past.iter().all(|column| {
            let own = self
                .writes
                .iter()
                .filter(|touch| touch.column == *column)
                .all(|touch| touch.reach == Reach::Own);
            own && visited == Some(column.table)
        });
        match alone && !self.past.is_empty() {
            true => Echoing::EveryRow,
            false => Echoing::Silent,
        }
    }

    pub fn observed(&self) -> Vec<Touch> {
        self.reads
            .iter()
            .copied()
            .chain(
                self.indexes
                    .iter()
                    .flat_map(IndexId::columns)
                    .map(|column| Touch {
                        column,
                        reach: Reach::Any,
                    }),
            )
            .chain(self.surveys.iter().map(|survey| Touch {
                column: survey.column,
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
    pub key: SpecKey,
    pub spec: Arc<SystemSpec>,
}

impl Cast {
    pub fn of<S: System>(system: &S) -> Self {
        Self::under(system, &Standings::Withheld)
    }

    pub fn under<S: System>(system: &S, standings: &Standings) -> Self {
        Self {
            key: SpecKey::of::<S>(standings),
            spec: SystemSpec::under(system, standings),
        }
    }
}

#[derive(Debug)]
pub struct QueryWork {
    pub source: &'static str,
    pub owners: Option<&'static str>,
    pub serial_through: u32,
    pub workgroup_from: Option<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum QuerySize {
    Small,
    Medium,
    Large,
}

impl QueryWork {
    fn size(&self, rows: impl Fn(&str) -> usize) -> QuerySize {
        match self.per_owner(rows) {
            n if n <= self.serial_through as usize => QuerySize::Small,
            n if self.workgroup_from.is_some_and(|first| n >= first as usize) => QuerySize::Large,
            _ => QuerySize::Medium,
        }
    }

    pub fn per_owner(&self, rows: impl Fn(&str) -> usize) -> usize {
        let count = rows(self.source);
        self.owners
            .map_or(count, |owner| count.div_ceil(rows(owner).max(1)))
    }

    pub fn mode(
        spec: &SystemSpec,
        work: &[Self],
        device: &Device,
        rows: impl Fn(&str) -> usize,
    ) -> LaneMode {
        let size = match spec.lanes {
            Lanes::Search => work.iter().map(|query| query.size(&rows)).max(),
            _ => None,
        };
        match size {
            Some(QuerySize::Small) => LaneMode::Single,
            Some(QuerySize::Large)
                if spec.filter.is_none()
                    && matches!(spec.extent, Extent::Rows { .. })
                    && device.workgroup().is_power_of_two()
                    && work.iter().all(|query| query.workgroup_from.is_some()) =>
            {
                LaneMode::Shared
            }
            _ => spec.lanes.mode(device),
        }
    }
}

pub trait System: Clone + Debug + Eq + Hash + Send + Sync + 'static {
    const FORM: Form;
    const MEASURE_ROW_WORK: bool = false;
    const RULE_INPUT: Option<fn(&StandIn) -> bool> = None;
    const QUERY_WORK: &'static [QueryWork] = &[];

    fn spec_under(&self, standings: &Standings) -> SystemSpec;
    fn expand(&self, unit: &Unit<'_>);

    fn spec(&self) -> SystemSpec {
        self.spec_under(&Standings::Withheld)
    }
}

pub trait Launched: System {
    type Input: LaunchArg<RuntimeArg: 'static>;
}

pub type Input<S> = <<S as Launched>::Input as LaunchArg>::RuntimeArg;
