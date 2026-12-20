use super::{
    Column, ColumnId, ColumnSpan, KeyCount, Lattice, LatticeExpand, Link, Ref, TableLayout,
    TableName, Unique,
};
use crate::fault::{ArithmeticOverflow, FaultId, Faults};
use bad_econ_compute::{
    parallel::search::{SortedProbe, SortedProbeExpand, partition_point},
    storage::{
        tiles::{Words, WordsExpand},
        words::{Ticks, equal, lt, minus, plus, zero},
    },
    system::{
        Access, Arguments, Extent, Glimpse, StandIn, StandIns, Standpoint, SystemSpec, Unit,
        glimpse,
    },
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
    pub width: u32,
    #[cube(comptime)]
    pub storage: Storage,
    #[cube(comptime)]
    pub layout: TableLayout,
}

impl TableInput {
    pub fn stand_ins<T: TableName>() -> StandIns {
        StandIns::Known(vec![
            Words::stand_in(T::NAME),
            StandIn::new::<Self>(
                T::NAME,
                TableInputCompilationArg {
                    base: Default::default(),
                    stride: Default::default(),
                    rows: Default::default(),
                    width: Default::default(),
                    storage: Storage { owner: T::NAME },
                    layout: TableLayout::assumed(),
                },
            ),
            Faults::stand_in(),
        ])
    }
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct PastInput {
    pub words: Words,
    pub stride: u32,
    #[cube(comptime)]
    pub layout: TableLayout,
}

#[cube]
fn echo_row(live: &Words, table: &TableInput, next: &PastInput, row: u32) {
    let mut words = next.words.clone();
    #[unroll]
    for at in 0..comptime!(next.layout.spans().len()) {
        let target = comptime!(next.layout.spans()[at]);
        let source = comptime!(table.layout.span(target.column));
        for key in 0..comptime!(target.keys()) {
            let from = table.base
                + (comptime!(source.start) + key * comptime!(source.words)) * table.stride
                + row * comptime!(source.words);
            let to = (comptime!(target.start) + key * comptime!(target.words)) * next.stride
                + row * comptime!(target.words);
            #[unroll]
            for word in 0..comptime!(target.words) {
                words.set(to + word, live.get(from + word));
            }
        }
    }
}

impl PastInput {
    pub fn next(table: &str) -> String {
        format!("{table} next")
    }
}

impl PastInputExpand {
    pub fn echo(
        scope: &Scope,
        arguments: &Arguments,
        table: &'static str,
        spec: &SystemSpec,
        row: NativeExpand<u32>,
    ) {
        if let Some(next) = arguments.find::<PastInput>(&PastInput::next(table)) {
            let own = Self {
                words: next.words.clone(),
                stride: next.stride,
                layout: next.layout.retain(|column| spec.past.contains(&column)),
            };
            let table = arguments.read::<TableInput>(table);
            let live = arguments.read::<Words>(table.storage.owner);
            echo_row::expand(scope, &live, &table, &own, row);
        }
    }

    fn kept<T: TableName>(unit: &Unit<'_>, live: &WordsExpand) -> Self {
        match unit.arguments.find::<PastInput>(T::NAME) {
            Some(past) => Self {
                words: past.words.clone(),
                stride: past.stride,
                layout: past
                    .layout
                    .retain(|column| unit.spec.past.contains(&column)),
            },
            None => Self {
                words: live.clone(),
                stride: 0u32.into_expand(unit.scope),
                layout: TableLayout::new([]),
            },
        }
    }
}

impl TableInputExpand {
    pub fn count<T: TableName>(unit: &Unit<'_>) -> NativeExpand<u32> {
        unit.arguments.read::<TableInput>(T::NAME).rows
    }

    pub fn lattice<T: TableName>(unit: &Unit<'_>) -> LatticeExpand {
        let table = unit.arguments.read::<TableInput>(T::NAME);
        Lattice::__expand_new(unit.scope, table.width, table.rows)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Holding {
    Viewed,
    Claimed,
    Row,
    Key,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Version {
    Live,
    Past,
}

impl Holding {
    fn standpoint(self) -> Standpoint {
        match self {
            Self::Viewed => Standpoint::Viewed,
            Self::Claimed => Standpoint::Claimed,
            Self::Row | Self::Key => Standpoint::Own,
        }
    }

    fn sees(self, access: Access, column: ColumnId) {
        glimpse(Glimpse {
            access,
            column,
            standpoint: self.standpoint(),
        });
    }

    fn version(self, past: &TableLayout, column: ColumnId) -> Version {
        match (self, past.lists(column)) {
            (Self::Viewed, true) => Version::Past,
            _ => Version::Live,
        }
    }

    fn of(extent: Extent) -> Self {
        match extent {
            Extent::Rows {
                keys: KeyCount::Fixed(1),
                ..
            }
            | Extent::Records { .. }
            | Extent::Listed { .. }
            | Extent::Dispatched => Self::Row,
            Extent::Rows { .. } => Self::Key,
        }
    }

    fn admit(self, span: ColumnSpan) {
        let ColumnId { table, name } = span.column;
        match (self, span.keys()) {
            (Self::Row | Self::Claimed, _) | (Self::Key, 2..) => {}
            (Self::Key, _) => panic!(
                "{table}::{name} has one cell per row, but every key of the row would write it"
            ),
            (Self::Viewed, _) => panic!("{table}::{name} belongs to a row this thread only views"),
        }
    }

    fn whole(self, table: &str) {
        assert!(
            matches!(self, Self::Row | Self::Claimed),
            "a {table} row is shared by the threads of its keys, so none of them owns it"
        );
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Cells {
    words: Words,
    past: PastInput,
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
        past: &PastInput,
        faults: &Faults,
        row: u32,
        #[comptime] holding: Holding,
    ) -> Cells {
        Cells {
            words: words.clone(),
            past: past.clone(),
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
            past: self.past.clone(),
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
        self.held(row, comptime!(Holding::Claimed))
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

    fn past_at(&self, #[comptime] column: ColumnId, key: u32) -> u32 {
        let span = comptime!(self.past.layout.span(column));
        (comptime!(span.start) + key * comptime!(span.words)) * self.past.stride
            + self.row * comptime!(span.words)
    }

    pub fn get<C: Column>(&self, #[comptime] column: ColumnId, key: u32) -> C {
        comptime!(self.holding.sees(Access::Read, column));
        match comptime!(self.holding.version(&self.past.layout, column)) {
            Version::Live => C::load(&self.words, self.at(column, key)),
            Version::Past => C::load(&self.past.words, self.past_at(column, key)),
        }
    }

    pub fn set<C: Column>(&mut self, #[comptime] column: ColumnId, key: u32, value: C) {
        comptime!(self.holding.sees(Access::Write, column));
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
        let words = unit.arguments.read::<Words>(table.storage.owner);
        Cells::__expand_new(
            unit.scope,
            &words,
            &table,
            &PastInputExpand::kept::<T>(unit, &words),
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
