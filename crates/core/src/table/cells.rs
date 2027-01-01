use super::{
    Column, ColumnId, ColumnLoad, ColumnSpan, KeyCount, Lattice, LatticeExpand, Link, PartSchema,
    Ref, Run, SeatingInput, SeatingInputExpand, Table, TableLayout, TableName, TableSchema, Unique,
    Width, cell_word,
    key::{holds_key, key_slot},
    layout::strip_place,
    part::{HOME_STRIPS, Home, Homes},
    span_word,
};
use crate::fault::{
    ArithmeticOverflow, ArithmeticUnderflow, Claims, DanglingReference, DoubleClaim, FaultId,
    Faults, column_mark,
};
use crate::filter::Observers;
use bad_econ_compute::{
    parallel::search::{SortedProbe, SortedProbeExpand, partition_point},
    storage::{
        tiles::{Words, WordsExpand},
        words::{Ticks, equal, lt, minus, plus, zero},
    },
    system::{
        Access, Arguments, Extent, Glimpse, RowEdit, StandIn, StandIns, Standpoint, SystemSpec,
        Unit, address, glimpse,
    },
};
use cubecl::prelude::*;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Storage {
    pub owner: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Marking {
    Cells,
    Aligned,
    WholeRow,
    OnWrite,
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct TableInput {
    pub base: u32,
    pub mark_base: u32,
    #[cube(comptime)]
    pub marks: TableLayout,
    #[cube(comptime)]
    pub marking: Marking,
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
                    mark_base: Default::default(),
                    marks: TableLayout::assumed(),
                    marking: Marking::Cells,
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
            let to = span_word(target, next.stride, row, key);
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
    WholeRow,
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
    Checked,
    Assured,
    Seated,
}

impl Reach {
    fn whole(self, table: &str) {
        assert!(
            matches!(self, Self::Assured | Self::Checked),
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
            Self::WholeRow => Standpoint::WholeRow,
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
            Self::Claimed | Self::WholeRow => Reach::Checked,
            Self::Row | Self::Key => Reach::Assured,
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
            (Self::Viewed, 0)
            | (Self::Live | Self::Claimed | Self::WholeRow | Self::Row | Self::Key, _) => {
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
            (Self::Row | Self::Claimed | Self::WholeRow, _) | (Self::Key, 2..) => {}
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
            matches!(self, Self::Row | Self::Claimed | Self::WholeRow),
            "a {table} row is shared by the threads of its keys, so none of them owns it"
        );
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
struct Ground {
    words: Words,
    observers: ComptimeOption<Observers>,
    past: PastInput,
    claims: ComptimeOption<Claims>,
    mark_base: u32,
    #[cube(comptime)]
    marks: TableLayout,
    #[cube(comptime)]
    marking: Marking,
    base: u32,
    stride: u32,
    rows: u32,
    #[cube(comptime)]
    storage: Storage,
    #[cube(comptime)]
    layout: TableLayout,
}

impl GroundExpand {
    fn of(unit: &Unit<'_>, table: &'static str) -> Self {
        let input = unit.arguments.read::<TableInput>(table);
        let words = unit.arguments.read::<Words>(input.storage.owner);
        Self {
            past: PastInputExpand::kept(unit, table, &words),
            observers: Observers::of(unit),
            words: words.clone(),
            claims: Claims::audited(unit),
            mark_base: input.mark_base,
            marks: input.marks.clone(),
            marking: input.marking,
            base: input.base,
            stride: input.stride,
            rows: input.rows,
            storage: input.storage,
            layout: input.layout.clone(),
        }
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct PartCells {
    ground: Ground,
    seating: SeatingInput,
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Cells {
    #[cube(comptime)]
    edit: Option<RowEdit>,
    admitted: bool,
    ground: Ground,
    faults: Faults,
    parts: Sequence<PartCells>,
    origin: u32,
    row: u32,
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
fn stored<C: Column>(
    words: &mut Words,
    faults: &mut Faults,
    at: u32,
    value: C,
    mark: u32,
    #[comptime] width: Width,
) {
    match comptime!(width) {
        Width::Narrow => {
            faults.outgrow(mark, C::outgrown(&value));
            C::store_narrow(words, at, value);
        }
        Width::Whole => C::store(words, at, value),
    }
}

#[cube]
fn claim(claims: &ComptimeOption<Claims>, strip: u32, row: u32, faults: &mut Faults) -> bool {
    #[comptime]
    match claims {
        ComptimeOption::Some(claims) => {
            let missing = strip == comptime!(u32::MAX);
            claims.admit(select(missing, comptime!(u32::MAX), strip + row), faults)
        }
        ComptimeOption::None => {
            faults.raise(comptime!(FaultId::of::<DoubleClaim>()), true);
            comptime!(false).runtime()
        }
    }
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
            edit: comptime!(None),
            admitted: false,
            ground: self.ground.clone(),
            faults: self.faults.clone(),
            parts: self.parts.clone(),
            origin: self.origin,
            row,
            parted: comptime!(self.parted.clone()),
            holding,
            reach,
        }
    }

    fn seated(&self, part: &PartCells, seat: u32, #[comptime] reach: Reach) -> Cells {
        Cells {
            edit: comptime!(None),
            admitted: false,
            ground: part.ground.clone(),
            faults: self.faults.clone(),
            parts: Sequence::<PartCells>::new(),
            origin: 0u32,
            row: seat,
            parted: comptime!(Arc::<[TableLayout]>::default()),
            holding: comptime!(self.holding),
            reach,
        }
    }

    fn viewed(&self, #[comptime] home: Home) -> Cells {
        match comptime!(home) {
            Home::Table => self.clone(),
            Home::Part(at) => {
                let part = self.parts.index(at);
                self.seated(part, part.seating.seat(self.row), comptime!(Reach::Assured))
            }
        }
    }

    fn occupied<C: Column>(&mut self, #[comptime] home: Home, value: &C) -> Cells {
        match comptime!(home) {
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

    fn seating(&self, #[comptime] home: Home) -> ComptimeOption<SeatingInput> {
        match comptime!(home) {
            Home::Table => ComptimeOption::new_None(),
            Home::Part(at) => ComptimeOption::Some(self.parts.index(at).seating.clone()),
        }
    }

    fn held(&self, row: u32, #[comptime] holding: Holding) -> Cells {
        self.placed(row, holding, comptime!(holding.reach()))
    }

    pub fn overlaid(&self, base: u32, #[comptime] holding: Holding) -> Cells {
        let overlay = comptime!(match holding {
            Holding::WholeRow => Holding::Claimed,
            other => other,
        });
        self.placed(base - self.origin, overlay, comptime!(Reach::Bounded))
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

    pub fn indexed(&self, row: u32) -> Cells {
        self.checked_row(row, comptime!(Holding::Viewed))
    }

    pub fn claimed(&self, row: u32) -> Cells {
        self.checked_row(row, comptime!(Holding::Claimed))
    }

    fn checked_row(&self, row: u32, #[comptime] holding: Holding) -> Cells {
        let mut cells = self.held(row, comptime!(holding));
        cells.faults.raise(
            comptime!(FaultId::of::<DanglingReference>()),
            row >= self.ground.rows,
        );
        cells
    }

    pub fn claim_row(&self, row: u32) -> Cells {
        match comptime!((self.ground.layout.assumes(), self.ground.marking)) {
            (true, _) => self.held(row, comptime!(Holding::WholeRow)),
            (false, Marking::Cells) => self.claimed(row),
            (false, Marking::Aligned | Marking::OnWrite) => {
                self.checked_row(row, comptime!(Holding::WholeRow))
            }
            (false, Marking::WholeRow) => {
                let mut cells = self.claimed(row);
                let mut admitted = false;
                if row < self.ground.rows {
                    admitted = claim(
                        &self.ground.claims,
                        self.ground.mark_base,
                        row,
                        &mut cells.faults,
                    );
                }
                self.held(
                    select(admitted, row, comptime!(u32::MAX)),
                    comptime!(Holding::WholeRow),
                )
            }
        }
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

    pub fn key_limit(&self, #[comptime] column: ColumnId, #[comptime] extent: u32) -> u32 {
        comptime!(self.holding.sees(Access::Read, column));
        match comptime!(Homes::of(&self.parted, column)) {
            Homes::Alone(_) => comptime!(extent).runtime(),
            Homes::Shared { part, keys } => {
                let seat = self.parts.index(part).seating.seat(self.row);
                select(
                    seat > 0,
                    comptime!(extent).runtime(),
                    comptime!(keys.inline_keys(extent)).runtime(),
                )
            }
        }
    }

    pub fn pair_key(&self, #[comptime] column: ColumnId, outer: u32, inner: u32) -> u32 {
        outer
            * comptime!(
                Homes::of(&self.parted, column)
                    .of_key(0)
                    .layout(&self.ground.layout, &self.parted)
                    .span(column)
                    .inner
            )
            + inner
    }

    fn at(&self, #[comptime] column: ColumnId, key: u32) -> u32 {
        let span = comptime!(self.ground.layout.span(column));
        let slot = key_slot(comptime!(span.kept), key);
        cell_word(span, self.ground.base, self.ground.stride, self.row, slot)
    }

    fn past_at(&self, #[comptime] column: ColumnId, key: u32) -> u32 {
        let span = comptime!(self.ground.past.layout.span(column));
        let slot = key_slot(comptime!(span.kept), key);
        span_word(span, self.ground.past.stride, self.row, slot)
    }

    fn mark_strip(&self, #[comptime] column: ColumnId, key: u32) -> u32 {
        if comptime!(self.ground.marks.lists(column)) {
            let offset = comptime!(self.ground.marks.ordinal(column, 0));
            let slot = key_slot(comptime!(self.ground.marks.span(column).kept), key);
            self.ground.mark_base + (offset + slot) * self.ground.stride
        } else {
            comptime!(u32::MAX).runtime()
        }
    }

    fn reached(&self, at: u32, end: u32) -> u32 {
        match comptime!(self.reach) {
            Reach::Checked | Reach::Bounded => select(self.row < self.ground.rows, at, end),
            Reach::Assured => at,
            Reach::Seated => select(self.row > 0, at, end),
        }
    }

    pub fn reference<T: TableName>(&self, #[comptime] column: ColumnId) -> Ref<T> {
        let target = self.get::<Ref<T>>(column, 0u32);
        self.note_reference(column, target.row());
        target
    }

    pub fn get<C: Column>(&self, #[comptime] column: ColumnId, key: u32) -> C {
        self.note_access(comptime!(Access::Read), column);
        match comptime!(Homes::of(&self.parted, column)) {
            Homes::Alone(home) => self.read::<C>(home, column, key),
            Homes::Shared { part, keys } => {
                let amount = if holds_key(keys, key) {
                    C::amount(&self.read::<C>(comptime!(Home::Part(part)), column, key))
                } else {
                    C::amount(&self.read::<C>(comptime!(Home::Table), column, key))
                };
                C::of_amount(amount)
            }
        }
    }

    fn read<C: Column>(&self, #[comptime] home: Home, #[comptime] column: ColumnId, key: u32) -> C {
        let cells = self.viewed(home);
        let version = comptime!(cells.holding.version(&cells.ground.past.layout, column));
        cells.load::<C>(column, key, version)
    }

    fn load<C: Column>(
        &self,
        #[comptime] column: ColumnId,
        key: u32,
        #[comptime] version: Version,
    ) -> C {
        let width = comptime!(self.ground.layout.fit(column, C::WORDS));
        match comptime!(version) {
            Version::Live => loaded::<C>(
                &self.ground.words,
                self.reached(self.at(column, key), self.ground.words.len()),
                width,
            ),
            Version::Past => loaded::<C>(
                &self.ground.past.words,
                self.reached(self.past_at(column, key), self.ground.past.words.len()),
                width,
            ),
        }
    }

    pub fn set<C: Column>(&mut self, #[comptime] column: ColumnId, key: u32, value: C) {
        self.note_access(comptime!(Access::Write), column);
        #[comptime]
        if comptime!(self.edit.is_some()) {
            self.note_edit(column, key);
        }
        #[comptime]
        if comptime!(self.ground.marking == Marking::OnWrite && self.holding == Holding::WholeRow) {
            if !self.admitted && self.row < self.ground.rows {
                self.admitted = claim(
                    &self.ground.claims,
                    self.ground.mark_base,
                    self.row,
                    &mut self.faults,
                );
            }
            if self.admitted {
                self.assign_cell::<C>(column, key, value);
            }
        } else {
            self.assign_cell::<C>(column, key, value);
        }
    }

    fn assign_cell<C: Column>(&mut self, #[comptime] column: ColumnId, key: u32, value: C) {
        match comptime!(Homes::of(&self.parted, column)) {
            Homes::Alone(home) => self.write::<C>(home, column, key, value),
            Homes::Shared { part, keys } => {
                let amount = C::amount(&value);
                if holds_key(keys, key) {
                    self.write::<C>(
                        comptime!(Home::Part(part)),
                        column,
                        key,
                        C::of_amount(amount),
                    );
                } else {
                    self.write::<C>(comptime!(Home::Table), column, key, C::of_amount(amount));
                }
            }
        }
    }

    fn write<C: Column>(
        &mut self,
        #[comptime] home: Home,
        #[comptime] column: ColumnId,
        key: u32,
        value: C,
    ) {
        let mut cells = self.occupied::<C>(home, &value);
        comptime!(cells.holding.admit(cells.ground.layout.span(column)));
        cells.store::<C>(column, key, value);
    }

    fn store<C: Column>(&mut self, #[comptime] column: ColumnId, key: u32, value: C) {
        let at = self.reached(self.at(column, key), self.ground.words.len());
        let mut admitted = true;
        if comptime!(Guard::of(self.holding, &self.ground.marks, column) == Guard::Shared) {
            admitted = false;
            if at < self.ground.words.len() {
                let strip = self.mark_strip(column, key);
                admitted = claim(&self.ground.claims, strip, self.row, &mut self.faults);
            }
        }
        if admitted {
            let width = comptime!(self.ground.layout.span(column).words);
            let fit = comptime!(self.ground.layout.fit(column, C::WORDS));
            let mark = comptime!(column_mark(column));
            #[comptime]
            match &self.ground.observers {
                ComptimeOption::Some(observers) => {
                    if comptime!(observers.columns.contains(&column)) {
                        let first = self.ground.words.get(at);
                        let mut second = 0u32;
                        if comptime!(width == 2) {
                            second = self.ground.words.get(at + 1);
                        }
                        if !C::unchanged(first, second, &value) {
                            stored::<C>(
                                &mut self.ground.words,
                                &mut self.faults,
                                at,
                                value,
                                mark,
                                fit,
                            );
                            let mut changed = first != self.ground.words.get(at);
                            if comptime!(width == 2) {
                                changed = changed || second != self.ground.words.get(at + 1);
                            }
                            if changed || comptime!(width > 2) {
                                observers.mark(column, self.row);
                            }
                        }
                    } else {
                        stored::<C>(
                            &mut self.ground.words,
                            &mut self.faults,
                            at,
                            value,
                            mark,
                            fit,
                        );
                    }
                }
                ComptimeOption::None => {
                    stored::<C>(
                        &mut self.ground.words,
                        &mut self.faults,
                        at,
                        value,
                        mark,
                        fit,
                    );
                }
            }
        }
    }

    fn raised(&mut self, held: Ticks, amount: Ticks) -> Ticks {
        let sum = plus(held, amount);
        self.faults.raise(
            comptime!(FaultId::of::<ArithmeticOverflow>()),
            !sum.faults.is_empty(),
        );
        sum.value
    }

    pub fn add(&mut self, #[comptime] column: ColumnId, key: u32, amount: Ticks) {
        let held = self.get::<Ticks>(column, key);
        let sum = self.raised(held, amount);
        self.set::<Ticks>(column, key, sum);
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
        let first = comptime!(run.first());
        let cells = self.viewed(comptime!(Homes::of(&self.parted, first).alone(first)));
        let version = comptime!(cells.holding.run_version(&cells.ground.past.layout, run));
        cells.load::<C>(first, index, version)
    }

    pub fn run_set<C: Column>(&mut self, #[comptime] run: Run, index: u32, value: C) {
        let first = comptime!(run.first());
        #[comptime]
        if comptime!(self.edit.is_some()) {
            comptime!(address(first));
        }
        let home = comptime!(Homes::of(&self.parted, first).alone(first));
        let mut cells = self.occupied::<C>(home, &value);
        comptime!(
            run.columns
                .iter()
                .for_each(|&column| cells.holding.writes(&cells.ground.layout, column))
        );
        cells.store::<C>(first, index, value);
    }

    pub fn run_add(&mut self, #[comptime] run: Run, index: u32, amount: Ticks) {
        let held = self.run_get::<Ticks>(run, index);
        let sum = self.raised(held, amount);
        self.run_set::<Ticks>(run, index, sum);
    }

    pub fn run_subtract(&mut self, #[comptime] run: Run, index: u32, amount: Ticks) {
        let held = self.run_get::<Ticks>(run, index);
        self.faults.raise(
            comptime!(FaultId::of::<ArithmeticUnderflow>()),
            lt(held, amount),
        );
        self.run_set::<Ticks>(run, index, minus(held, amount));
    }

    pub fn pick(&self, #[comptime] column: ColumnId, key: u32) -> Pick {
        comptime!(address(column));
        match comptime!(Homes::of(&self.parted, column)) {
            Homes::Alone(home) => self.picked(home, column, key),
            Homes::Shared { part, keys } => {
                let own = self.picked(comptime!(Home::Table), column, key);
                let apart = self.picked(comptime!(Home::Part(part)), column, key);
                own.or(holds_key(keys, key), &apart)
            }
        }
    }

    fn picked(&self, #[comptime] home: Home, #[comptime] column: ColumnId, key: u32) -> Pick {
        let cells = self.viewed(home);
        let ground = &cells.ground;
        let span = comptime!(ground.layout.span(column));
        let slot = key_slot(comptime!(span.kept), key);
        let mut spots = Sequence::<Spot>::new();
        spots.push(Spot {
            words: ground.words.clone(),
            claims: ground.claims.clone(),
            seating: self.seating(home),
            at: cells.reached(cells.at(column, key), ground.words.len()),
            mark_strip: cells.mark_strip(column, key),
            guarded: comptime!(Guard::of(cells.holding, &ground.marks, column) == Guard::Shared)
                .runtime(),
            strip: cell_word(span, ground.base, ground.stride, 0u32, slot),
            row: self.row,
            held: comptime!(span.words).runtime(),
            mark: comptime!(column_mark(column)).runtime(),
        });
        Pick {
            faults: cells.faults.clone(),
            spots,
            spot: 0u32,
            chosen: comptime!(vec![Chosen {
                holding: cells.holding,
                guard: Guard::of(cells.holding, &ground.marks, column),
                storage: ground.storage,
                column,
                layout: ground.layout.clone(),
                past: ground.past.layout.clone(),
            }]),
        }
    }

    pub fn by_index<T: Table>(&self, index: u32) -> Ticks {
        self.strand::<T>(index).of(self.row)
    }

    pub fn strand<T: Table>(&self, index: u32) -> Strand {
        comptime!(self.holding.sees_every(&T::schema()));
        let index = moved_index(
            comptime!(StripMove::all(
                &T::schema(),
                &self.ground.layout,
                &self.parted
            )),
            index,
        );
        let home = index / HOME_STRIPS;
        let strip = index % HOME_STRIPS;
        let own = self.ground.lie(strip, self.holding);
        let mut first = own.first;
        let mut words = own.words;
        let mut count = own.count;
        #[unroll]
        for at in 0..comptime!(self.parted.len()) {
            let apart = self.parts.index(at).ground.lie(strip, self.holding);
            let there = home == comptime!(Home::Part(at).number());
            first = select(there, apart.first, first);
            words = select(there, apart.words, words);
            count = select(there, apart.count, count);
        }
        Strand {
            cells: self.clone(),
            home,
            lie: Lie {
                first,
                words,
                count,
            },
        }
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct Lie {
    first: u32,
    words: u32,
    count: u32,
}

#[cube]
impl Ground {
    fn lie(&self, strip: u32, #[comptime] holding: Holding) -> Lie {
        let strips = comptime!(holding.live_strips(&self.layout, &self.past.layout));
        let place = strip_place(comptime!(self.layout.clone()), strip);
        Lie {
            first: self.base + place.start * self.stride,
            words: place.words,
            count: select(strip < strips, self.rows, 0u32),
        }
    }

    fn amount(&self, lie: &Lie, cell: u32) -> Ticks {
        let at = lie.first + cell * lie.words;
        <Ticks as ColumnLoad>::load_held(
            &self.words,
            select(cell < lie.count, at, self.words.len()),
            lie.words,
        )
    }
}

#[derive(CubeType)]
pub struct Strand {
    cells: Cells,
    home: u32,
    lie: Lie,
}

#[cube]
impl Strand {
    pub fn count(&self) -> u32 {
        self.lie.count
    }

    pub fn cell(&self, cell: u32) -> Ticks {
        let mut amount = zero();
        if self.home == 0 {
            amount = self.cells.ground.amount(&self.lie, cell);
        }
        #[unroll]
        for at in 0..comptime!(self.cells.parted.len()) {
            if self.home == comptime!(Home::Part(at).number()) {
                amount = self.cells.parts.index(at).ground.amount(&self.lie, cell);
            }
        }
        amount
    }

    pub fn of(&self, row: u32) -> Ticks {
        let mut cell = row;
        #[unroll]
        for at in 0..comptime!(self.cells.parted.len()) {
            if self.home == comptime!(Home::Part(at).number()) {
                cell = self.cells.parts.index(at).seating.seat(row);
            }
        }
        self.cell(cell)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Chosen {
    holding: Holding,
    guard: Guard,
    storage: Storage,
    column: ColumnId,
    layout: TableLayout,
    past: TableLayout,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Guard {
    Exclusive,
    Shared,
}

impl Guard {
    fn of(holding: Holding, marks: &TableLayout, column: ColumnId) -> Self {
        match holding == Holding::Claimed || marks.lists(column) {
            true => Self::Shared,
            false => Self::Exclusive,
        }
    }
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

    fn guard(chosen: &[Self]) -> Guard {
        match chosen.iter().any(|pick| pick.guard == Guard::Shared) {
            true => Guard::Shared,
            false => Guard::Exclusive,
        }
    }

    fn owners(chosen: &[Self]) -> Vec<&'static str> {
        chosen.iter().fold(Vec::new(), |mut owners, chosen| {
            if !owners.contains(&chosen.storage.owner) {
                owners.push(chosen.storage.owner);
            }
            owners
        })
    }

    fn lying_at(chosen: &[Self], spot: usize) -> Vec<Self> {
        let owner = Self::owners(chosen)[spot];
        let beside = chosen.iter().filter(|chosen| chosen.storage.owner == owner);
        beside.cloned().collect()
    }

    fn spot_in(own: &[Self], other: &[Self], spot: usize) -> Option<usize> {
        let owner = Self::owners(own)[spot];
        Self::owners(other).iter().position(|other| *other == owner)
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
struct Spot {
    words: Words,
    claims: ComptimeOption<Claims>,
    seating: ComptimeOption<SeatingInput>,
    at: u32,
    strip: u32,
    mark_strip: u32,
    guarded: bool,
    row: u32,
    held: u32,
    mark: u32,
}

#[cube]
impl Spot {
    fn or(&self, chosen: bool, other: &Spot) -> Spot {
        Spot {
            words: self.words.clone(),
            claims: self.claims.clone(),
            seating: self.seating.clone(),
            at: select(chosen, other.at, self.at),
            strip: select(chosen, other.strip, self.strip),
            mark_strip: select(chosen, other.mark_strip, self.mark_strip),
            guarded: select(chosen, other.guarded, self.guarded),
            row: select(chosen, other.row, self.row),
            held: select(chosen, other.held, self.held),
            mark: select(chosen, other.mark, self.mark),
        }
    }

    fn get<C: Column>(&self, #[comptime] picked: Picked) -> C {
        match comptime!(picked) {
            Picked::Alike(width) => loaded::<C>(&self.words, self.at, width),
            Picked::Mixed => C::load_held(&self.words, self.at, self.held),
        }
    }

    fn set<C: Column>(
        &self,
        faults: &mut Faults,
        value: C,
        #[comptime] picked: Picked,
        #[comptime] guard: Guard,
    ) {
        let mut words = self.words.clone();
        let mut at = self.at;
        let mut row = self.row;
        #[comptime]
        match &self.seating {
            ComptimeOption::Some(seating) => {
                let seat = seating.occupy(self.row, C::vacant(&value), faults);
                row = seat;
                at = select(seat > 0, self.strip + seat * self.held, words.len());
            }
            ComptimeOption::None => (),
        }
        let mut admitted = true;
        if comptime!(guard == Guard::Shared) && self.guarded && at < words.len() {
            admitted = claim(&self.claims, self.mark_strip, row, faults);
        }
        if admitted {
            match comptime!(picked) {
                Picked::Alike(width) => {
                    stored::<C>(&mut words, faults, at, value, self.mark, width);
                }
                Picked::Mixed => {
                    faults.outgrow(self.mark, self.held == 1 && C::outgrown(&value));
                    C::store_held(&mut words, at, value, self.held);
                }
            }
        }
    }
}

#[derive(CubeType, Clone)]
#[expand(derive(Clone))]
pub struct Pick {
    faults: Faults,
    spots: Sequence<Spot>,
    spot: u32,
    #[cube(comptime)]
    chosen: Vec<Chosen>,
}

#[cube]
impl Pick {
    pub fn or(&self, chosen: bool, other: &Pick) -> Pick {
        let mut spots = Sequence::<Spot>::new();
        #[unroll]
        for at in 0..comptime!(Chosen::owners(&self.chosen).len()) {
            let own = self.spots.index(at);
            match comptime!(Chosen::spot_in(&self.chosen, &other.chosen, at)) {
                Some(there) => spots.push(own.or(chosen, other.spots.index(there))),
                None => spots.push(own.clone()),
            }
        }
        let joined = comptime!([self.chosen.clone(), other.chosen.clone()].concat());
        let mut spot = self.spot;
        #[unroll]
        for at in 0..comptime!(Chosen::owners(&other.chosen).len()) {
            if comptime!(Chosen::spot_in(&other.chosen, &self.chosen, at).is_none()) {
                spots.push(other.spots.index(at).clone());
            }
            let here = comptime!(
                Chosen::spot_in(&other.chosen, &joined, at).expect("a joined spot") as u32
            );
            spot = select(chosen && other.spot == at as u32, here, spot);
        }
        Pick {
            faults: self.faults.clone(),
            spots,
            spot,
            chosen: joined,
        }
    }

    pub fn get<C: Column + CubePrimitive>(&self) -> C {
        comptime!(self.chosen.iter().for_each(Chosen::reads));
        let mut value = self.spots.index(0usize).get::<C>(comptime!(Picked::of(
            &Chosen::lying_at(&self.chosen, 0),
            C::WORDS
        )));
        #[unroll]
        for at in 1..comptime!(Chosen::owners(&self.chosen).len()) {
            if self.spot == at as u32 {
                value = self.spots.index(at).get::<C>(comptime!(Picked::of(
                    &Chosen::lying_at(&self.chosen, at),
                    C::WORDS
                )));
            }
        }
        value
    }

    pub fn set<C: Column + CubePrimitive>(&mut self, value: C) {
        comptime!(self.chosen.iter().for_each(Chosen::writes));
        #[unroll]
        for at in 0..comptime!(Chosen::owners(&self.chosen).len()) {
            let choices = comptime!(Chosen::lying_at(&self.chosen, at));
            let picked = comptime!(Picked::of(&choices, C::WORDS));
            let guard = comptime!(Chosen::guard(&choices));
            if comptime!(Chosen::owners(&self.chosen).len() == 1) || self.spot == at as u32 {
                self.spots
                    .index(at)
                    .set::<C>(&mut self.faults, value, picked, guard);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct StripMove {
    first: u32,
    count: u32,
    to: u32,
}

impl StripMove {
    fn all(schema: &TableSchema, table: &TableLayout, parts: &[TableLayout]) -> Vec<Self> {
        let declared = schema.columns.iter().filter(|_| !table.assumes());
        declared
            .flat_map(|column| match Homes::of(parts, column.id) {
                Homes::Alone(home) => {
                    let layout = home.layout(table, parts);
                    vec![Self {
                        first: schema.index(column.id, 0),
                        count: layout.span(column.id).keys(),
                        to: home.index(layout.ordinal(column.id, 0)),
                    }]
                }
                homes => (0..table.span(column.id).outer)
                    .map(|key| {
                        let home = homes.of_key(key);
                        let layout = home.layout(table, parts);
                        Self {
                            first: schema.index(column.id, key),
                            count: 1,
                            to: home.index(layout.ordinal(column.id, key)),
                        }
                    })
                    .collect(),
            })
            .filter(|strips| strips.first != strips.to)
            .fold(Vec::<Self>::new(), |mut moves, next| {
                match moves.last_mut() {
                    Some(last)
                        if last.first + last.count == next.first
                            && last.to + last.count == next.to =>
                    {
                        last.count += next.count;
                    }
                    _ => moves.push(next),
                }
                moves
            })
    }
}

#[cube]
fn moved_index(#[comptime] moves: Vec<StripMove>, index: u32) -> u32 {
    let mut moved = index;
    #[unroll]
    for at in 0..comptime!(moves.len()) {
        let strips = comptime!(*moves.get(at).expect("a listed move"));
        moved = select(
            index >= comptime!(strips.first) && index < comptime!(strips.first + strips.count),
            index - comptime!(strips.first) + comptime!(strips.to),
            moved,
        );
    }
    moved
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

impl Cells {
    pub fn edited<T: TableName>(&self, row: u32) -> Self {
        self.claim_row(row)
    }

    fn note_reference(&self, _column: ColumnId, _to: u32) {}

    fn note_access(&self, _access: Access, _column: ColumnId) {}

    fn note_edit(&self, _column: ColumnId, _key: u32) {}
}

impl CellsExpand {
    pub fn __expand_edited_method<T: TableName>(
        &self,
        scope: &Scope,
        row: NativeExpand<u32>,
    ) -> Self {
        let mut cells = self.__expand_claim_row_method(scope, row);
        cells.edit = RowEdit::open(scope, T::NAME, row);
        cells
    }

    fn __expand_note_reference_method(
        &self,
        scope: &Scope,
        column: ColumnId,
        to: NativeExpand<u32>,
    ) {
        bad_econ_compute::system::reference(scope, column, self.row, to);
    }

    fn __expand_note_access_method(&self, scope: &Scope, access: Access, column: ColumnId) {
        bad_econ_compute::system::row_access(
            scope,
            self.row,
            Glimpse {
                access,
                column,
                standpoint: self.holding.standpoint(),
            },
        );
    }

    fn __expand_note_edit_method(&self, scope: &Scope, column: ColumnId, key: NativeExpand<u32>) {
        if let Some(edit) = self.edit {
            edit.write(scope, column, key);
        }
    }

    fn at_place<T: TableName>(unit: &Unit<'_>, row: NativeExpand<u32>, holding: Holding) -> Self {
        let table = unit.arguments.read::<TableInput>(T::NAME);
        let ground = |name| GroundExpand::of(unit, name);
        let parted = table.parts.iter().map(|part| {
            let part = unit.arguments.read::<TableInput>(part.name);
            part.layout.clone()
        });
        let parts = table.parts.iter().fold(
            Sequence::<PartCells>::__expand_new(unit.scope),
            |mut parts, part| {
                let part = PartCellsExpand {
                    ground: ground(part.name),
                    seating: SeatingInputExpand::of(unit, *part),
                };
                parts.__expand_push_method(unit.scope, part);
                parts
            },
        );
        Self {
            edit: None,
            admitted: false.into_expand(unit.scope),
            ground: ground(T::NAME),
            faults: Faults::of(unit),
            parts,
            origin: table.origin,
            row,
            parted: parted.collect(),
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
            unit.place().row.__expand_add_method(unit.scope, origin)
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
