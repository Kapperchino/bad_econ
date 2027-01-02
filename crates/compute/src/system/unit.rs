use super::{
    AccessScope, Arguments, ConfigId, Gift, IndexId, LaneMode, Lanes, Members, ResourceTouch,
    StandIns, StreamBindings, Survey, System, SystemSpec, TallyUse, View, declared,
};
use crate::capabilities::SIMDGROUP_WIDTH;
use bad_econ_compute::kernel::prelude::*;

#[derive(KernelType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Place {
    pub thread: u32,
    pub item: u32,
    pub row: u32,
    pub key: u32,
    pub lane: u32,
    pub width: u32,
    pub group: u32,
    pub part: u32,
    pub present: bool,
}

#[device_fn]
impl Place {
    pub fn of(members: &Members, #[comptime] lanes: Lanes) -> Place {
        let width = match comptime!(lanes) {
            Lanes::Tile(tile) => u32::new(comptime!(i64::from(tile.width()))),
            Lanes::Plane => u32::new(comptime!(i64::from(SIMDGROUP_WIDTH))),
            _ => members.width,
        };
        let item = match comptime!(lanes) {
            Lanes::Single => members.item,
            _ => members.item / width,
        };
        Place {
            thread: members.item,
            item,
            row: item,
            key: 0u32,
            lane: members.item % width,
            width,
            group: members.item / width,
            part: members.part,
            present: true,
        }
    }
}

pub struct Unit<'a> {
    pub scope: &'a Scope,
    pub arguments: &'a Arguments,
    pub streams: &'a StreamBindings,
    pub place: PlaceExpand,
    pub lane_mode: LaneMode,
    pub spec: &'a SystemSpec,
}

#[derive(Clone, Debug, Default)]
pub struct Spare {
    pub tables: Vec<&'static str>,
    pub configs: Vec<ConfigId>,
}

impl Spare {
    pub fn joined(parts: impl IntoIterator<Item = Self>) -> Self {
        parts.into_iter().fold(Self::default(), |mut all, part| {
            all.tables.extend(part.tables);
            all.configs.extend(part.configs);
            all
        })
    }
}

pub trait SystemParam: KernelType + 'static {
    fn row_source() -> Option<super::row::Source> {
        None
    }

    const VIEW: View = View::Typed;

    fn tables() -> Vec<&'static str> {
        Vec::new()
    }

    fn opened() -> Vec<&'static str> {
        match Self::VIEW {
            View::Typed | View::Own => Self::tables(),
            View::Raw => Vec::new(),
        }
    }

    fn scope(scope: &dyn Fn(View) -> AccessScope) -> AccessScope {
        scope(Self::VIEW)
    }

    fn loose(scope: &dyn Fn(View) -> AccessScope) -> Vec<&'static str> {
        scope(Self::VIEW).loose(Self::tables())
    }

    fn spare() -> Spare {
        Spare::default()
    }

    fn resources() -> Vec<ResourceTouch> {
        Vec::new()
    }

    fn looks() -> Vec<&'static str> {
        Vec::new()
    }

    fn tallies() -> Vec<TallyUse> {
        Vec::new()
    }

    fn configs() -> Vec<ConfigId> {
        Vec::new()
    }

    fn temporaries() -> Vec<super::Temporary> {
        Vec::new()
    }

    fn journals() -> Vec<super::Journal> {
        Vec::new()
    }

    fn indexes() -> Vec<IndexId> {
        Vec::new()
    }

    fn surveys() -> Vec<Survey> {
        Vec::new()
    }

    fn gifts() -> Vec<Gift> {
        Vec::new()
    }

    fn stand_ins() -> StandIns {
        StandIns::Unknown
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType;
}

#[derive(KernelType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct RowId {
    pub row: u32,
}

impl SystemParam for RowId {
    fn stand_ins() -> StandIns {
        StandIns::Known(Vec::new())
    }

    fn fetch(unit: &Unit<'_>) -> RowIdExpand {
        RowIdExpand {
            row: unit.place().row,
        }
    }
}

impl Unit<'_> {
    pub fn expand<S: System>(&self, system: &S) {
        declared::expanding(self.spec, || system.expand(self));
    }

    pub fn delegated(&self) -> Unit<'_> {
        Unit {
            lane_mode: match self.spec.lanes {
                Lanes::Single => LaneMode::Single,
                _ => self.lane_mode,
            },
            ..*self
        }
    }

    pub fn batch_owner(&self) -> Unit<'_> {
        Unit {
            place: PlaceExpand {
                thread: self.place.group,
                ..self.place
            },
            ..*self
        }
    }

    pub fn place(&self) -> PlaceExpand {
        self.place
    }
}
