use super::{ClockInput, LaneMode, StreamBindings, SystemSpec};
use crate::{
    fault::Faults,
    kernel::Arguments,
    stream::{Record, StreamInput, StreamInputExpand},
    table::{At, AtExpand, Cells, CellsExpand, TableInput, TableName},
};
use bad_econ_compute::storage::tiles::Words;
use bad_econ_compute::system::{Members, MembersExpand, PartitioningExpand};
use cubecl::prelude::*;
use std::cell::Ref;

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Place {
    pub thread: u32,
    pub item: u32,
    pub row: u32,
    pub key: u32,
    pub lane: u32,
    pub width: u32,
    pub group: u32,
    pub present: bool,
}

#[derive(Clone, Copy)]
pub(super) enum Spread<'a> {
    Thread(PlaceExpand),
    Whole(&'a PartitioningExpand),
}

pub struct Unit<'a> {
    pub(super) scope: &'a Scope,
    pub(super) arguments: &'a Arguments,
    pub(super) streams: &'a StreamBindings,
    pub(super) spread: Spread<'a>,
    pub(super) lane_mode: LaneMode,
    pub(super) spec: &'a SystemSpec,
}

pub trait SystemParam: CubeType {
    const TABLES: &'static [&'static str] = &[];

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType;
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct RowId {
    pub row: u32,
}

impl SystemParam for Members {
    fn fetch(unit: &Unit<'_>) -> MembersExpand {
        MembersExpand {
            unit: unit.place().lane,
            width: unit.place().width,
            item: unit.place().thread,
            group: unit.place().group,
        }
    }
}

impl SystemParam for RowId {
    fn fetch(unit: &Unit<'_>) -> RowIdExpand {
        RowIdExpand {
            row: unit.place().row,
        }
    }
}

impl SystemParam for Faults {
    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        unit.arguments.read::<Faults>("").clone()
    }
}

impl<K: 'static> SystemParam for At<K> {
    fn fetch(unit: &Unit<'_>) -> AtExpand<K> {
        At::<K>::__expand_new(unit.scope, unit.place().key)
    }
}

impl Unit<'_> {
    pub fn scope(&self) -> &Scope {
        self.scope
    }

    pub fn arguments(&self) -> &Arguments {
        self.arguments
    }

    pub fn system(&self) -> &'static str {
        self.spec.name
    }

    pub fn spec(&self) -> &SystemSpec {
        self.spec
    }

    pub fn place(&self) -> PlaceExpand {
        match self.spread {
            Spread::Thread(place) => place,
            Spread::Whole(_) => panic!("{} runs as a whole kernel", self.spec.name),
        }
    }

    pub fn space(&self) -> &PartitioningExpand {
        match self.spread {
            Spread::Whole(space) => space,
            Spread::Thread(_) => panic!("{} runs one thread at a time", self.spec.name),
        }
    }

    pub fn item(&self) -> NativeExpand<u32> {
        self.place().item
    }

    pub fn lane_mode(&self) -> LaneMode {
        self.lane_mode
    }

    pub fn clock(&self) -> Ref<'_, <ClockInput as CubeType>::ExpandType> {
        self.arguments.read::<ClockInput>("")
    }

    fn cells_at<T: TableName>(&self, row: NativeExpand<u32>) -> CellsExpand {
        let table = self.arguments.read::<TableInput>(T::NAME);
        Cells::__expand_new(
            self.scope,
            &self.arguments.read::<Words>(table.storage.owner),
            &table,
            &self.arguments.read::<Faults>(""),
            row,
        )
    }

    pub fn own_cells<T: TableName>(&self) -> CellsExpand {
        self.cells_at::<T>(self.place().row)
    }

    pub fn cells<T: TableName>(&self) -> CellsExpand {
        self.cells_at::<T>(0u32.into_expand(self.scope))
    }

    pub fn row_count<T: TableName>(&self) -> NativeExpand<u32> {
        self.arguments.read::<TableInput>(T::NAME).rows
    }

    pub fn record<R: Record>(&self) -> R::ExpandType {
        let stream = self.arguments.read::<StreamInput>(self.streams.input());
        R::__expand_load(
            self.scope,
            &stream.words,
            stream.capacity,
            self.place().item,
        )
    }

    pub fn emitted(&self, record: &'static str) -> Ref<'_, StreamInputExpand> {
        self.arguments
            .read::<StreamInput>(self.streams.emitted(record))
    }
}
