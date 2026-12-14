use super::{Column, ColumnId, TableLayout, TableName};
use crate::fault::{ArithmeticOverflow, FaultId, Faults};
use bad_econ_compute::{
    storage::{
        tiles::Words,
        words::{Ticks, lt, minus, plus, zero},
    },
    system::Unit,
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
}

#[cube]
impl Cells {
    pub fn new(words: &Words, table: &TableInput, faults: &Faults, row: u32) -> Cells {
        Cells {
            words: words.clone(),
            faults: faults.clone(),
            base: table.base,
            stride: table.stride,
            row,
            layout: comptime!(table.layout.clone()),
        }
    }

    pub fn row(&self) -> u32 {
        self.row
    }

    pub fn at_row(&self, row: u32) -> Cells {
        Cells {
            words: self.words.clone(),
            faults: self.faults.clone(),
            base: self.base,
            stride: self.stride,
            row,
            layout: comptime!(self.layout.clone()),
        }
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

impl CellsExpand {
    fn at_place<T: TableName>(unit: &Unit<'_>, row: NativeExpand<u32>) -> Self {
        let table = unit.arguments.read::<TableInput>(T::NAME);
        Cells::__expand_new(
            unit.scope,
            &unit.arguments.read::<Words>(table.storage.owner),
            &table,
            &unit.arguments.read::<Faults>(""),
            row,
        )
    }

    pub fn own<T: TableName>(unit: &Unit<'_>) -> Self {
        Self::at_place::<T>(unit, unit.place().row)
    }

    pub fn every<T: TableName>(unit: &Unit<'_>) -> Self {
        Self::at_place::<T>(unit, 0u32.into_expand(unit.scope))
    }
}
