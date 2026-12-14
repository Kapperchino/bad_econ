use super::{Column, ColumnId, ColumnSpan, KeyCount, Link, Ref, TableLayout, TableName, Unique};
use crate::fault::{ArithmeticOverflow, FaultId, Faults};
use bad_econ_compute::{
    parallel::search::{SortedProbe, SortedProbeExpand, partition_point},
    storage::{
        tiles::Words,
        words::{Ticks, equal, lt, minus, plus, zero},
    },
    system::{Extent, Unit},
};
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Storage {
    pub owner: &'static str,
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct TableInput {
    pub base: u32,
    pub stride: u32,
    pub rows: u32,
    #[cube(comptime)]
    pub storage: Storage,
    #[cube(comptime)]
    pub layout: TableLayout,
}

impl TableInputExpand {
    pub fn count<T: TableName>(unit: &Unit<'_>) -> NativeExpand<u32> {
        unit.arguments.read::<TableInput>(T::NAME).rows
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Holding {
    Viewed,
    Row,
    Key,
}

impl Holding {
    fn of(extent: Extent) -> Self {
        match extent {
            Extent::Rows {
                keys: KeyCount::Fixed(1),
                ..
            }
            | Extent::Records { .. }
            | Extent::Dispatched => Self::Row,
            Extent::Rows { .. } => Self::Key,
        }
    }

    fn admit(self, span: ColumnSpan) {
        let ColumnId { table, name } = span.column;
        match (self, span.keys()) {
            (Self::Row, _) | (Self::Key, 2..) => {}
            (Self::Key, _) => panic!(
                "{table}::{name} has one cell per row, but every key of the row would write it"
            ),
            (Self::Viewed, _) => panic!("{table}::{name} belongs to a row this thread only views"),
        }
    }

    fn whole(self, table: &str) {
        assert!(
            self == Self::Row,
            "a {table} row is shared by the threads of its keys, so none of them owns it"
        );
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Cells {
    words: Words,
    faults: Faults,
    base: u32,
    stride: u32,
    row: u32,
    #[cube(comptime)]
    layout: TableLayout,
    #[cube(comptime)]
    holding: Holding,
}

#[cube]
impl Cells {
    pub fn new(
        words: &Words,
        table: &TableInput,
        faults: &Faults,
        row: u32,
        #[comptime] holding: Holding,
    ) -> Cells {
        Cells {
            words: words.clone(),
            faults: faults.clone(),
            base: table.base,
            stride: table.stride,
            row,
            layout: comptime!(table.layout.clone()),
            holding,
        }
    }

    pub fn row(&self) -> u32 {
        self.row
    }

    fn held(&self, row: u32, #[comptime] holding: Holding) -> Cells {
        Cells {
            words: self.words.clone(),
            faults: self.faults.clone(),
            base: self.base,
            stride: self.stride,
            row,
            layout: comptime!(self.layout.clone()),
            holding,
        }
    }

    pub fn at_row(&self, row: u32) -> Cells {
        self.held(row, comptime!(Holding::Viewed))
    }

    pub fn claimed(&self, row: u32) -> Cells {
        self.held(row, comptime!(Holding::Row))
    }

    pub fn find<T: TableName>(
        &self,
        #[comptime] column: ColumnId,
        identity: Ticks,
        rows: u32,
    ) -> Link<T> {
        let probe = EarlierRow {
            cells: self.clone(),
            identity,
            column,
        };
        let row = partition_point::<EarlierRow>(&probe, 0u32, rows);
        let held = self.at_row(row).get::<Ticks>(column, 0u32);
        Link::<T>::stored(select(row < rows && equal(held, identity), row + 1, 0u32))
    }

    pub fn own<T: TableName>(&self) -> Unique<T> {
        comptime!(self.holding.whole(T::NAME));
        Unique::<T>::assume(Ref::<T>::new(self.row))
    }

    pub fn pair_key(&self, #[comptime] column: ColumnId, outer: u32, inner: u32) -> u32 {
        outer * comptime!(self.layout.span(column).inner) + inner
    }

    fn at(&self, #[comptime] column: ColumnId, key: u32) -> u32 {
        let span = comptime!(self.layout.span(column));
        self.base
            + (comptime!(span.start) + key * comptime!(span.words)) * self.stride
            + self.row * comptime!(span.words)
    }

    pub fn get<C: Column>(&self, #[comptime] column: ColumnId, key: u32) -> C {
        C::load(&self.words, self.at(column, key))
    }

    pub fn set<C: Column>(&mut self, #[comptime] column: ColumnId, key: u32, value: C) {
        comptime!(self.holding.admit(self.layout.span(column)));
        let at = self.at(column, key);
        C::store(&mut self.words, at, value);
    }

    pub fn add(&mut self, #[comptime] column: ColumnId, key: u32, amount: Ticks) {
        let sum = plus(self.get::<Ticks>(column, key), amount);
        self.faults.raise(
            comptime!(FaultId::of::<ArithmeticOverflow>()),
            !sum.faults.is_empty(),
        );
        self.set::<Ticks>(column, key, sum.value);
    }

    pub fn subtract(
        &mut self,
        #[comptime] column: ColumnId,
        key: u32,
        amount: Ticks,
        #[comptime] underflow: FaultId,
    ) {
        let held = self.get::<Ticks>(column, key);
        self.faults.raise(underflow, lt(held, amount));
        self.set::<Ticks>(column, key, minus(held, amount));
    }

    pub fn take(&mut self, #[comptime] column: ColumnId, key: u32) -> Ticks {
        let held = self.get::<Ticks>(column, key);
        self.set::<Ticks>(column, key, zero());
        held
    }
}

#[derive(CubeType)]
struct EarlierRow {
    cells: Cells,
    identity: Ticks,
    #[cube(comptime)]
    column: ColumnId,
}

#[cube]
impl SortedProbe for EarlierRow {
    fn precedes(&self, index: u32) -> bool {
        lt(
            self.cells
                .at_row(index)
                .get::<Ticks>(comptime!(self.column), 0u32),
            self.identity,
        )
    }
}

impl CellsExpand {
    fn at_place<T: TableName>(unit: &Unit<'_>, row: NativeExpand<u32>, holding: Holding) -> Self {
        let table = unit.arguments.read::<TableInput>(T::NAME);
        Cells::__expand_new(
            unit.scope,
            &unit.arguments.read::<Words>(table.storage.owner),
            &table,
            &unit.arguments.read::<Faults>(""),
            row,
            holding,
        )
    }

    pub fn own<T: TableName>(unit: &Unit<'_>) -> Self {
        Self::at_place::<T>(unit, unit.place().row, Holding::of(unit.spec.extent))
    }

    pub fn every<T: TableName>(unit: &Unit<'_>) -> Self {
        Self::at_place::<T>(unit, 0u32.into_expand(unit.scope), Holding::Viewed)
    }
}
