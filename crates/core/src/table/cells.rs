use super::{
    Column, ColumnId, ColumnSpan, KeyCount, Lattice, LatticeExpand, Link, Ref, TableLayout,
    TableName, Unique, cell_word,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Reach {
    Bounded,
    Assured,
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

    fn reach(self) -> Reach {
        match self {
            Self::Viewed => Reach::Bounded,
            Self::Claimed | Self::Row | Self::Key => Reach::Assured,
        }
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
    rows: u32,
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
            rows: table.rows,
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
            rows: self.rows,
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
        cell_word(span, self.base, self.stride, self.row, key)
    }

    fn past_at(&self, #[comptime] column: ColumnId, key: u32) -> u32 {
        let span = comptime!(self.past.layout.span(column));
        (comptime!(span.start) + key * comptime!(span.words)) * self.past.stride
            + self.row * comptime!(span.words)
    }

    fn reached(&self, at: u32, end: u32) -> u32 {
        match comptime!(self.holding.reach()) {
            Reach::Bounded => select(self.row < self.rows, at, end),
            Reach::Assured => at,
        }
    }

    pub fn get<C: Column>(&self, #[comptime] column: ColumnId, key: u32) -> C {
        comptime!(self.holding.sees(Access::Read, column));
        match comptime!(self.holding.version(&self.past.layout, column)) {
            Version::Live => C::load(
                &self.words,
                self.reached(self.at(column, key), self.words.len()),
            ),
            Version::Past => C::load(
                &self.past.words,
                self.reached(self.past_at(column, key), self.past.words.len()),
            ),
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
