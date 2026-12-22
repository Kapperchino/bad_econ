use super::{
    Column, ColumnId, ColumnLoad, ColumnSpan, KeyCount, Lattice, LatticeExpand, Link, PartSchema,
    Ref, Run, SeatingInput, Table, TableLayout, TableName, TableSchema, Unique, Width, cell_word,
    layout::strip_place,
    part::{HOME_STRIPS, Home},
};
use crate::fault::{ArithmeticOverflow, Claims, FaultId, Faults, column_mark};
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
use std::sync::Arc;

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
    pub origin: u32,
    #[cube(comptime)]
    pub storage: Storage,
    #[cube(comptime)]
    pub layout: TableLayout,
    #[cube(comptime)]
    pub parts: Arc<[PartSchema]>,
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
                    origin: Default::default(),
                    storage: Storage { owner: T::NAME },
                    layout: TableLayout::assumed(),
                    parts: Arc::default(),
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
            let from = cell_word(source, table.base, table.stride, row, key);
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

    fn kept(unit: &Unit<'_>, table: &str, live: &WordsExpand) -> Self {
        match unit.arguments.find::<PastInput>(table) {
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
    Live,
    Claimed,
    Row,
    Key,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Version {
    Live,
    Past,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Reach {
    Bounded,
    Assured,
    Seated,
}

impl Reach {
    fn whole(self, table: &str) {
        assert!(
            self == Self::Assured,
            "an overlaid {table} row may lie outside its table, so no thread owns it"
        );
    }
}

impl Holding {
    fn standpoint(self) -> Standpoint {
        match self {
            Self::Viewed => Standpoint::Viewed,
            Self::Live => Standpoint::Live,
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

    fn reach(self) -> Reach {
        match self {
            Self::Viewed | Self::Live => Reach::Bounded,
            Self::Claimed | Self::Row | Self::Key => Reach::Assured,
        }
    }

    fn version(self, past: &TableLayout, column: ColumnId) -> Version {
        match (self, past.lists(column)) {
            (Self::Viewed, true) => Version::Past,
            _ => Version::Live,
        }
    }

    fn run_version(self, past: &TableLayout, run: Run) -> Version {
        let kept = run.columns.iter().filter(|&&column| past.lists(column));
        match (self, kept.count()) {
            (Self::Viewed, 0) | (Self::Live | Self::Claimed | Self::Row | Self::Key, _) => {
                Version::Live
            }
            (Self::Viewed, kept) if kept == run.columns.len() => Version::Past,
            (Self::Viewed, _) => panic!(
                "a view of the run {} would read some of its columns as they were before the \
                 launch and others live",
                run.name
            ),
        }
    }

    fn writes(self, layout: &TableLayout, column: ColumnId) {
        self.sees(Access::Write, column);
        self.admit(layout.span(column));
    }

    fn sees_every(self, schema: &TableSchema) {
        schema.columns.iter().for_each(|column| {
            let ColumnId { table, name } = column.id;
            assert!(
                column.words as usize == <Ticks as Column>::WORDS,
                "{table}::{name} holds no amount, so its rows cannot be read by index"
            );
            self.sees(Access::Read, column.id);
        });
    }

    fn live_strips(self, layout: &TableLayout, past: &TableLayout) -> u32 {
        layout.spans().iter().for_each(|span| {
            let ColumnId { table, name } = span.column;
            assert!(
                self.version(past, span.column) == Version::Live,
                "{table}::{name} is read by index, so this system cannot also write it"
            );
        });
        layout.strips().count() as u32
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
            (Self::Viewed | Self::Live, _) => {
                panic!("{table}::{name} belongs to a row this thread only views")
            }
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
pub struct PartCells {
    words: Words,
    past: PastInput,
    claims: ComptimeOption<Claims>,
    seating: SeatingInput,
    base: u32,
    stride: u32,
    rows: u32,
    #[cube(comptime)]
    storage: Storage,
    #[cube(comptime)]
    layout: TableLayout,
}

impl PartCellsExpand {
    fn bound(unit: &Unit<'_>, part: &PartSchema) -> Self {
        let table = unit.arguments.read::<TableInput>(part.name);
        let words = unit.arguments.read::<Words>(table.storage.owner);
        Self {
            past: PastInputExpand::kept(unit, part.name, &words),
            words: words.clone(),
            claims: Claims::audited(unit, table.storage.owner),
            seating: unit.arguments.read::<SeatingInput>(part.seats).clone(),
            base: table.base,
            stride: table.stride,
            rows: table.rows,
            storage: table.storage,
            layout: table.layout.clone(),
        }
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Cells {
    words: Words,
    past: PastInput,
    faults: Faults,
    claims: ComptimeOption<Claims>,
    parts: Sequence<PartCells>,
    base: u32,
    stride: u32,
    rows: u32,
    origin: u32,
    row: u32,
    #[cube(comptime)]
    storage: Storage,
    #[cube(comptime)]
    layout: TableLayout,
    #[cube(comptime)]
    parted: Arc<[TableLayout]>,
    #[cube(comptime)]
    holding: Holding,
    #[cube(comptime)]
    reach: Reach,
}

#[cube]
fn loaded<C: Column>(words: &Words, at: u32, #[comptime] width: Width) -> C {
    match comptime!(width) {
        Width::Narrow => C::load_narrow(words, at),
        Width::Whole => C::load(words, at),
    }
}

#[cube]
fn lent_row(row: u32, origin: u32) -> u32 {
    row + origin
}

#[cube]
impl Cells {
    pub fn row(&self) -> u32 {
        self.row
    }

    pub fn origin(&self) -> u32 {
        self.origin
    }

    fn placed(&self, row: u32, #[comptime] holding: Holding, #[comptime] reach: Reach) -> Cells {
        Cells {
            words: self.words.clone(),
            past: self.past.clone(),
            faults: self.faults.clone(),
            claims: self.claims.clone(),
            parts: self.parts.clone(),
            base: self.base,
            stride: self.stride,
            rows: self.rows,
            origin: self.origin,
            row,
            storage: comptime!(self.storage),
            layout: comptime!(self.layout.clone()),
            parted: comptime!(self.parted.clone()),
            holding,
            reach,
        }
    }

    fn seated(&self, part: &PartCells, seat: u32, #[comptime] reach: Reach) -> Cells {
        Cells {
            words: part.words.clone(),
            past: part.past.clone(),
            faults: self.faults.clone(),
            claims: part.claims.clone(),
            parts: Sequence::<PartCells>::new(),
            base: part.base,
            stride: part.stride,
            rows: part.rows,
            origin: 0u32,
            row: seat,
            storage: comptime!(part.storage),
            layout: comptime!(part.layout.clone()),
            parted: comptime!(Arc::<[TableLayout]>::default()),
            holding: comptime!(self.holding),
            reach,
        }
    }

    fn viewed(&self, #[comptime] column: ColumnId) -> Cells {
        match comptime!(Home::of(&self.parted, column)) {
            Home::Table => self.clone(),
            Home::Part(at) => {
                let part = self.parts.index(at);
                self.seated(part, part.seating.seat(self.row), comptime!(Reach::Assured))
            }
        }
    }

    fn occupied<C: Column>(&mut self, #[comptime] column: ColumnId, value: &C) -> Cells {
        match comptime!(Home::of(&self.parted, column)) {
            Home::Table => self.clone(),
            Home::Part(at) => {
                let part = self.parts.index(at);
                let seat = part
                    .seating
                    .occupy(self.row, C::vacant(value), &mut self.faults);
                self.seated(part, seat, comptime!(Reach::Seated))
            }
        }
    }

    fn seating(&self, #[comptime] column: ColumnId) -> ComptimeOption<SeatingInput> {
        match comptime!(Home::of(&self.parted, column)) {
            Home::Table => ComptimeOption::new_None(),
            Home::Part(at) => ComptimeOption::Some(self.parts.index(at).seating.clone()),
        }
    }

    fn held(&self, row: u32, #[comptime] holding: Holding) -> Cells {
        self.placed(row, holding, comptime!(holding.reach()))
    }

    pub fn overlaid(&self, base: u32, #[comptime] holding: Holding) -> Cells {
        self.placed(base - self.origin, holding, comptime!(Reach::Bounded))
    }

    pub fn beside(&self, base: &Cells) -> Cells {
        self.overlaid(base.row, comptime!(base.holding))
    }

    pub fn at_row(&self, row: u32) -> Cells {
        self.held(row, comptime!(Holding::Viewed))
    }

    pub fn live(&self, row: u32) -> Cells {
        self.held(row, comptime!(Holding::Live))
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
        comptime!(self.reach.whole(T::NAME));
        Unique::<T>::assume(Ref::<T>::new(self.row))
    }

    pub fn pair_key(&self, #[comptime] column: ColumnId, outer: u32, inner: u32) -> u32 {
        outer
            * comptime!(
                Home::of(&self.parted, column)
                    .layout(&self.layout, &self.parted)
                    .span(column)
                    .inner
            )
            + inner
    }

    fn at(&self, #[comptime] column: ColumnId, key: u32) -> u32 {
        let span = comptime!(self.layout.span(column));
        cell_word(span, self.base, self.stride, self.row, key)
    }

    fn past_at(&self, #[comptime] column: ColumnId, key: u32) -> u32 {
        let span = comptime!(self.past.layout.span(column));
        (comptime!(span.start) + key * comptime!(span.words)) * self.past.stride
            + self.row * comptime!(span.words)
    }

    fn reached(&self, at: u32, end: u32) -> u32 {
        match comptime!(self.reach) {
            Reach::Bounded => select(self.row < self.rows, at, end),
            Reach::Assured => at,
            Reach::Seated => select(self.row > 0, at, end),
        }
    }

    pub fn get<C: Column>(&self, #[comptime] column: ColumnId, key: u32) -> C {
        comptime!(self.holding.sees(Access::Read, column));
        self.viewed(column).load::<C>(column, key)
    }

    fn load<C: Column>(&self, #[comptime] column: ColumnId, key: u32) -> C {
        let width = comptime!(self.layout.fit(column, C::WORDS));
        match comptime!(self.holding.version(&self.past.layout, column)) {
            Version::Live => loaded::<C>(
                &self.words,
                self.reached(self.at(column, key), self.words.len()),
                width,
            ),
            Version::Past => loaded::<C>(
                &self.past.words,
                self.reached(self.past_at(column, key), self.past.words.len()),
                width,
            ),
        }
    }

    pub fn set<C: Column>(&mut self, #[comptime] column: ColumnId, key: u32, value: C) {
        let mut cells = self.occupied::<C>(column, &value);
        cells.store::<C>(column, key, value);
    }

    fn store<C: Column>(&mut self, #[comptime] column: ColumnId, key: u32, value: C) {
        comptime!(self.holding.writes(&self.layout, column));
        self.put::<C>(
            column,
            self.reached(self.at(column, key), self.words.len()),
            value,
        );
    }

    fn put<C: Column>(&mut self, #[comptime] column: ColumnId, at: u32, value: C) {
        if comptime!(self.holding == Holding::Claimed) {
            #[comptime]
            match &self.claims {
                ComptimeOption::Some(claims) => claims.mark(at, &mut self.faults),
                ComptimeOption::None => (),
            }
        }
        match comptime!(self.layout.fit(column, C::WORDS)) {
            Width::Narrow => {
                self.faults
                    .outgrow(comptime!(column_mark(column)), C::outgrown(&value));
                C::store_narrow(&mut self.words, at, value);
            }
            Width::Whole => C::store(&mut self.words, at, value),
        }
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

    pub fn run_get<C: Column>(&self, #[comptime] run: Run, index: u32) -> C {
        comptime!(
            run.columns
                .iter()
                .for_each(|&column| self.holding.sees(Access::Read, column))
        );
        self.viewed(comptime!(run.first()))
            .run_load::<C>(run, index)
    }

    fn run_load<C: Column>(&self, #[comptime] run: Run, index: u32) -> C {
        let first = comptime!(run.first());
        let width = comptime!(self.layout.fit(first, C::WORDS));
        match comptime!(self.holding.run_version(&self.past.layout, run)) {
            Version::Live => loaded::<C>(
                &self.words,
                self.reached(self.at(first, index), self.words.len()),
                width,
            ),
            Version::Past => loaded::<C>(
                &self.past.words,
                self.reached(self.past_at(first, index), self.past.words.len()),
                width,
            ),
        }
    }

    pub fn run_set<C: Column>(&mut self, #[comptime] run: Run, index: u32, value: C) {
        let mut cells = self.occupied::<C>(comptime!(run.first()), &value);
        cells.run_store::<C>(run, index, value);
    }

    fn run_store<C: Column>(&mut self, #[comptime] run: Run, index: u32, value: C) {
        comptime!(
            run.columns
                .iter()
                .for_each(|&column| self.holding.writes(&self.layout, column))
        );
        let first = comptime!(run.first());
        self.put::<C>(
            first,
            self.reached(self.at(first, index), self.words.len()),
            value,
        );
    }

    pub fn run_add(&mut self, #[comptime] run: Run, index: u32, amount: Ticks) {
        let sum = plus(self.run_get::<Ticks>(run, index), amount);
        self.faults.raise(
            comptime!(FaultId::of::<ArithmeticOverflow>()),
            !sum.faults.is_empty(),
        );
        self.run_set::<Ticks>(run, index, sum.value);
    }

    pub fn pick(&self, #[comptime] column: ColumnId, key: u32) -> Pick {
        let cells = self.viewed(column);
        let span = comptime!(cells.layout.span(column));
        Pick {
            words: cells.words.clone(),
            faults: cells.faults.clone(),
            claims: cells.claims.clone(),
            seating: self.seating(column),
            at: cells.reached(cells.at(column, key), cells.words.len()),
            strip: cell_word(span, cells.base, cells.stride, 0u32, key),
            row: self.row,
            held: comptime!(span.words).runtime(),
            mark: comptime!(column_mark(column)).runtime(),
            chosen: comptime!(vec![Chosen {
                holding: cells.holding,
                storage: cells.storage,
                column,
                layout: cells.layout.clone(),
                past: cells.past.layout.clone(),
            }]),
        }
    }

    pub fn by_index<T: Table>(&self, index: u32) -> Ticks {
        comptime!(self.holding.sees_every(&T::schema()));
        let home = index / HOME_STRIPS;
        let strip = index % HOME_STRIPS;
        let mut value = zero();
        if home == 0 {
            value = self.strip(strip);
        }
        #[unroll]
        for at in 0..comptime!(self.parted.len()) {
            if home == comptime!(Home::Part(at).number()) {
                let part = self.parts.index(at);
                let seat = part.seating.seat(self.row);
                value = self
                    .seated(part, seat, comptime!(Reach::Assured))
                    .strip(strip);
            }
        }
        value
    }

    fn strip(&self, strip: u32) -> Ticks {
        let strips = comptime!(self.holding.live_strips(&self.layout, &self.past.layout));
        let place = strip_place(comptime!(self.layout.clone()), strip);
        let end = self.words.len();
        let at = self.base + place.start * self.stride + self.row * place.words;
        <Ticks as ColumnLoad>::load_held(
            &self.words,
            self.reached(select(strip < strips, at, end), end),
            place.words,
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Chosen {
    holding: Holding,
    storage: Storage,
    column: ColumnId,
    layout: TableLayout,
    past: TableLayout,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Picked {
    Alike(Width),
    Mixed,
}

impl Picked {
    fn of(chosen: &[Chosen], words: usize) -> Self {
        let widths = chosen
            .iter()
            .map(|chosen| chosen.layout.fit(chosen.column, words))
            .collect::<Vec<_>>();
        match widths.iter().all(|width| *width == widths[0]) {
            true => Self::Alike(widths[0]),
            false => Self::Mixed,
        }
    }
}

impl Chosen {
    fn together(chosen: Vec<Self>) -> Vec<Self> {
        let stores = chosen
            .iter()
            .filter(|chosen| !chosen.layout.assumes())
            .map(|chosen| chosen.storage.owner)
            .collect::<Vec<_>>();
        assert!(
            stores.windows(2).all(|pair| pair[0] == pair[1]),
            "cells of the stores {stores:?} cannot be picked between, as they lie apart"
        );
        chosen
    }

    fn reads(&self) {
        let ColumnId { table, name } = self.column;
        self.holding.sees(Access::Read, self.column);
        assert!(
            self.holding.version(&self.past, self.column) == Version::Live,
            "{table}::{name} is picked among other cells, so it is read as it is now"
        );
    }

    fn writes(&self) {
        self.holding.writes(&self.layout, self.column);
    }

    fn claimed(&self) -> bool {
        self.holding == Holding::Claimed
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Pick {
    words: Words,
    faults: Faults,
    claims: ComptimeOption<Claims>,
    seating: ComptimeOption<SeatingInput>,
    at: u32,
    strip: u32,
    row: u32,
    held: u32,
    mark: u32,
    #[cube(comptime)]
    chosen: Vec<Chosen>,
}

#[cube]
impl Pick {
    pub fn or(&self, chosen: bool, other: &Pick) -> Pick {
        Pick {
            words: self.words.clone(),
            faults: self.faults.clone(),
            claims: self.claims.clone(),
            seating: self.seating.clone(),
            at: select(chosen, other.at, self.at),
            strip: select(chosen, other.strip, self.strip),
            row: select(chosen, other.row, self.row),
            held: select(chosen, other.held, self.held),
            mark: select(chosen, other.mark, self.mark),
            chosen: comptime!(Chosen::together(
                [self.chosen.clone(), other.chosen.clone()].concat()
            )),
        }
    }

    pub fn get<C: Column>(&self) -> C {
        comptime!(self.chosen.iter().for_each(Chosen::reads));
        match comptime!(Picked::of(&self.chosen, C::WORDS)) {
            Picked::Alike(width) => loaded::<C>(&self.words, self.at, width),
            Picked::Mixed => C::load_held(&self.words, self.at, self.held),
        }
    }

    pub fn set<C: Column>(&mut self, value: C) {
        comptime!(self.chosen.iter().for_each(Chosen::writes));
        let mut at = self.at;
        #[comptime]
        match &self.seating {
            ComptimeOption::Some(seating) => {
                let seat = seating.occupy(self.row, C::vacant(&value), &mut self.faults);
                at = select(seat > 0, self.strip + seat * self.held, self.words.len());
            }
            ComptimeOption::None => (),
        }
        if comptime!(self.chosen.iter().any(Chosen::claimed)) {
            #[comptime]
            match &self.claims {
                ComptimeOption::Some(claims) => claims.mark(at, &mut self.faults),
                ComptimeOption::None => (),
            }
        }
        match comptime!(Picked::of(&self.chosen, C::WORDS)) {
            Picked::Alike(Width::Whole) => C::store(&mut self.words, at, value),
            Picked::Alike(Width::Narrow) => {
                self.faults.outgrow(self.mark, C::outgrown(&value));
                C::store_narrow(&mut self.words, at, value);
            }
            Picked::Mixed => {
                self.faults
                    .outgrow(self.mark, self.held == 1 && C::outgrown(&value));
                C::store_held(&mut self.words, at, value, self.held);
            }
        }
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
        let parted = table.parts.iter().map(|part| {
            let part = unit.arguments.read::<TableInput>(part.name);
            part.layout.clone()
        });
        let parts = table.parts.iter().fold(
            Sequence::<PartCells>::__expand_new(unit.scope),
            |mut parts, part| {
                parts.__expand_push_method(unit.scope, PartCellsExpand::bound(unit, part));
                parts
            },
        );
        Self {
            past: PastInputExpand::kept(unit, T::NAME, &words),
            words: words.clone(),
            faults: unit.arguments.read::<Faults>("").clone(),
            claims: Claims::audited(unit, table.storage.owner),
            parts,
            base: table.base,
            stride: table.stride,
            rows: table.rows,
            origin: table.origin,
            row,
            storage: table.storage,
            parted: parted.collect(),
            layout: table.layout.clone(),
            holding,
            reach: holding.reach(),
        }
    }

    pub fn own<T: TableName>(unit: &Unit<'_>) -> Self {
        let lent = match unit.spec.extent {
            Extent::Rows { table, .. } if table != T::NAME => unit
                .arguments
                .find::<TableInput>(table)
                .map(|input| input.origin),
            Extent::Rows { .. }
            | Extent::Records { .. }
            | Extent::Listed { .. }
            | Extent::Dispatched => None,
        };
        let row = lent.map_or(unit.place().row, |origin| {
            lent_row::expand(unit.scope, unit.place().row, origin)
        });
        Self::at_place::<T>(unit, row, Holding::of(unit.spec.extent))
    }

    pub fn every<T: TableName>(unit: &Unit<'_>) -> Self {
        Self::at_place::<T>(unit, 0u32.into_expand(unit.scope), Holding::Viewed)
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        Ticks,
        play::Play,
        system, table,
        table::{At, Extents, Key, KeyCount, Ref, Table, Vec3},
        world::{TableStore, World},
    };
    use anyhow::Result;
    use bad_econ_compute::{Device, storage::codes::Code, testing::device};
    use bad_econ_words::word_codes;
    use cubecl::prelude::*;

    const PARCELS: usize = 5;
    const SPARE_WORDS: usize = 16;

    word_codes! {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Grade {
            Low = 1,
            High = 2,
        }
    }

    pub struct Side;

    impl Key for Side {
        const COUNT: KeyCount = KeyCount::Fixed(2);
    }

    #[table]
    pub struct Parcel {
        count: u32,
        weight: Ticks,
        place: Vec3,
        shelf: Ref<Probe>,
        next: Option<Ref<Probe>>,
        grade: Code<Grade>,
        sides: Indexed<Side, u32>,
    }

    #[table]
    pub struct Probe {
        target: u32,
        count: u32,
        weight: Ticks,
        place: Vec3,
        shelf: u32,
        next: u32,
        grade: u32,
        side: u32,
    }

    #[system(over = Probe)]
    fn look_up(mut seeker: ProbeRow, parcels: Parcels) {
        let seen = parcels.at(Ref::<Parcel>::new(seeker.target()));
        let next = seen.next();
        seeker.set_count(seen.count());
        seeker.set_weight(seen.weight());
        seeker.set_place(seen.place());
        seeker.set_shelf(seen.shelf().row());
        seeker.set_next(select(next.is_some(), next.target().row() + 1, 0u32));
        seeker.set_grade(seen.grade().bits());
        seeker.set_side(seen.sides(At::<Side>::new(1u32)));
    }

    #[system(over = Parcel)]
    fn pass_along(mut item: ParcelRow, parcels: Parcels) {
        let row = item.id().row();
        let from = parcels.at(Ref::<Parcel>::new(select(
            row % 2u32 == 0u32,
            row + 1,
            u32::MAX,
        )));
        item.set_count(from.count());
        item.set_weight(from.weight());
    }

    #[derive(Debug, Default, PartialEq)]
    struct Seen {
        count: u32,
        weight: u64,
        place: Vec3,
        shelf: u32,
        next: u32,
        grade: u32,
        side: u32,
    }

    impl Seen {
        fn held(parcels: &ParcelMirror, row: usize) -> Self {
            Self {
                count: parcels.count(row),
                weight: parcels.weight(row),
                place: parcels.place(row),
                shelf: parcels.shelf(row),
                next: parcels.next(row).map_or(0, |next| next + 1),
                grade: parcels.grade(row),
                side: parcels.sides(row, 1),
            }
        }

        fn probed(probes: &ProbeMirror, row: usize) -> Self {
            Self {
                count: probes.count(row),
                weight: probes.weight(row),
                place: probes.place(row),
                shelf: probes.shelf(row),
                next: probes.next(row),
                grade: probes.grade(row),
                side: probes.side(row),
            }
        }

        fn at(parcels: &ParcelMirror, row: u32) -> Self {
            Some(row as usize)
                .filter(|&row| row < PARCELS)
                .map_or_else(Self::default, |row| Self::held(parcels, row))
        }
    }

    fn parcels(device: &Device) -> TableStore {
        let rows = Parcel::schema().layout(&Extents::default()).row_words() * PARCELS;
        let words = (0..(rows + SPARE_WORDS) as u32)
            .map(|word| 0x4000_0000 | (word * 7 + 1))
            .collect::<Vec<_>>();
        TableStore::laid_over::<Parcel>(&device.tensor(&words), PARCELS)
    }

    #[test]
    fn a_viewed_row_outside_its_table_reads_zero_in_every_column_on_gpu() -> Result<()> {
        let device = device(64)?;
        let rows = PARCELS as u32;
        let targets = [0, 3, rows - 1, rows, rows + 1, u32::MAX - 1, u32::MAX];
        let probes =
            TableStore::filled::<Probe, ProbeMirror, _>(&device, targets, |probes, row, target| {
                probes.set_target(row, target);
            });
        let world = World::holding(&device, [parcels(&device), probes]);
        let held = world.read::<Parcel>()?;
        assert!((0..PARCELS).all(|row| Seen::held(&held, row) != Seen::default()));
        Play::new(&world).run(look_up);
        let probes = world.read::<Probe>()?;
        targets.iter().enumerate().for_each(|(row, &target)| {
            assert_eq!(
                Seen::probed(&probes, row),
                Seen::at(&held, target),
                "row {target}"
            );
        });
        Play::new(&world).run(pass_along);
        let passed = world.read::<Parcel>()?;
        (0..PARCELS).for_each(|row| {
            let from = match row % 2 {
                0 => Seen::at(&held, row as u32 + 1),
                _ => Seen::default(),
            };
            assert_eq!(passed.count(row), from.count, "row {row}");
            assert_eq!(passed.weight(row), from.weight, "row {row}");
            assert_eq!(passed.place(row), held.place(row));
        });
        Ok(())
    }
}
