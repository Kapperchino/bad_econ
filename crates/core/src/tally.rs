use crate::{
    operator::{prefix_words, tick_prefix},
    system::{SystemInstance, SystemParam, Unit},
    table::TableName,
    world::World,
};
use bad_econ_compute::{
    parallel::{
        reduction::sum_tick_columns,
        scatter::{ScatterGroups, ScatterSlots},
    },
    storage::{
        layout::TICK_WORDS,
        tiles::Words,
        words::{Ticks, bounded_product_ratio, maximum, minus, ticks, zero},
    },
    system::{AsBufferArg, BoundArgument, Extent, Gathering, TallyId, TallyUse},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::{any::type_name, cell::RefCell, collections::BTreeMap, marker::PhantomData};

pub trait Tally: 'static {
    type By: TableName;
}

pub trait Roll: 'static {}

pub trait Sheet: 'static {
    const COLUMNS: usize;
}

fn tally<T: Tally>() -> TallyId {
    TallyId {
        name: type_name::<T>(),
        gathering: Gathering::ByKey(T::By::NAME),
    }
}

fn roll<T: Roll>() -> TallyId {
    TallyId {
        name: type_name::<T>(),
        gathering: Gathering::Running,
    }
}

fn sheet<T: Sheet>() -> TallyId {
    TallyId {
        name: type_name::<T>(),
        gathering: Gathering::Columns(T::COLUMNS),
    }
}

#[derive(CubeType, CubeLaunch)]
pub struct OpenInput {
    pub words: Words,
    pub items: u32,
}

#[derive(CubeType, CubeLaunch)]
pub struct GatheredInput {
    pub words: Words,
    pub rows: u32,
}

#[derive(CubeType)]
pub struct Post<T: 'static> {
    words: Words,
    slots: ScatterSlots,
    item: u32,
    #[cube(comptime)]
    tally: PhantomData<T>,
}

#[cube]
impl<T: Tally> Post<T> {
    pub fn open(input: &OpenInput, item: u32) -> Post<T> {
        let mut words = input.words.clone();
        let slots = ScatterSlots::new(input.items);
        slots.clear(&mut words, item);
        Post::<T> {
            words,
            slots,
            item,
            tally: comptime!(PhantomData),
        }
    }

    pub fn post(&mut self, key: u32, first: u32, second: u32) {
        self.slots
            .store(&mut self.words, self.item, key, first, second);
    }
}

impl<T: Tally> SystemParam for Post<T> {
    fn tallies() -> Vec<TallyUse> {
        vec![TallyUse::Posts(tally::<T>())]
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        Post::<T>::__expand_open(
            unit.scope,
            &unit.arguments.read::<OpenInput>(type_name::<T>()),
            unit.place().item,
        )
    }
}

#[derive(CubeType)]
pub struct Sums<T: 'static> {
    words: Words,
    #[cube(comptime)]
    tally: PhantomData<T>,
}

#[cube]
impl<T: Tally> Sums<T> {
    pub fn over(input: &GatheredInput) -> Sums<T> {
        Sums::<T> {
            words: input.words.clone(),
            tally: comptime!(PhantomData),
        }
    }

    pub fn first(&self, key: u32) -> u32 {
        self.words.get(2 * key)
    }

    pub fn second(&self, key: u32) -> u32 {
        self.words.get(2 * key + 1)
    }
}

impl<T: Tally> SystemParam for Sums<T> {
    fn tallies() -> Vec<TallyUse> {
        vec![TallyUse::Reads(tally::<T>())]
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        Sums::<T>::__expand_over(
            unit.scope,
            &unit.arguments.read::<GatheredInput>(type_name::<T>()),
        )
    }
}

#[derive(CubeType)]
pub struct Enter<T: 'static> {
    words: Words,
    item: u32,
    #[cube(comptime)]
    roll: PhantomData<T>,
}

#[cube]
impl<T: Roll> Enter<T> {
    pub fn open(input: &OpenInput, item: u32) -> Enter<T> {
        let mut words = input.words.clone();
        words.set_amount(item * comptime!(TICK_WORDS as u32), zero());
        Enter::<T> {
            words,
            item,
            roll: comptime!(PhantomData),
        }
    }

    pub fn enter(&mut self, amount: Ticks) {
        self.words
            .set_amount(self.item * comptime!(TICK_WORDS as u32), amount);
    }
}

impl<T: Roll> SystemParam for Enter<T> {
    fn tallies() -> Vec<TallyUse> {
        vec![TallyUse::Posts(roll::<T>())]
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        Enter::<T>::__expand_open(
            unit.scope,
            &unit.arguments.read::<OpenInput>(type_name::<T>()),
            unit.place().item,
        )
    }
}

#[derive(CubeType)]
pub struct Shares<T: 'static> {
    words: Words,
    rows: u32,
    #[cube(comptime)]
    roll: PhantomData<T>,
}

#[cube]
impl<T: Roll> Shares<T> {
    pub fn over(input: &GatheredInput) -> Shares<T> {
        Shares::<T> {
            words: input.words.clone(),
            rows: input.rows,
            roll: comptime!(PhantomData),
        }
    }

    fn through(&self, row: u32) -> Ticks {
        self.words.amount(row * comptime!(TICK_WORDS as u32))
    }

    fn before(&self, row: u32) -> Ticks {
        select(row == 0, zero(), self.through(max(row, 1) - 1))
    }

    pub fn total(&self) -> Ticks {
        self.through(self.rows - 1)
    }

    pub fn share(&self, row: u32, amount: Ticks) -> Ticks {
        let total = maximum(self.total(), ticks(1, 0));
        minus(
            bounded_product_ratio(self.through(row), amount, total),
            bounded_product_ratio(self.before(row), amount, total),
        )
    }
}

impl<T: Roll> SystemParam for Shares<T> {
    fn tallies() -> Vec<TallyUse> {
        vec![TallyUse::Reads(roll::<T>())]
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        Shares::<T>::__expand_over(
            unit.scope,
            &unit.arguments.read::<GatheredInput>(type_name::<T>()),
        )
    }
}

#[derive(CubeType)]
pub struct Fill<T: 'static> {
    words: Words,
    item: u32,
    #[cube(comptime)]
    sheet: PhantomData<T>,
}

#[cube]
impl<T: Sheet> Fill<T> {
    pub fn open(input: &OpenInput, item: u32) -> Fill<T> {
        let mut sheet = Fill::<T> {
            words: input.words.clone(),
            item,
            sheet: comptime!(PhantomData),
        };
        #[unroll]
        for column in 0..comptime!(T::COLUMNS as u32) {
            sheet.fill(column, zero());
        }
        sheet
    }

    pub fn fill(&mut self, column: u32, amount: Ticks) {
        let at = self.item * comptime!(T::COLUMNS as u32) + column;
        self.words
            .set_amount(at * comptime!(TICK_WORDS as u32), amount);
    }
}

impl<T: Sheet> SystemParam for Fill<T> {
    fn tallies() -> Vec<TallyUse> {
        vec![TallyUse::Posts(sheet::<T>())]
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        Fill::<T>::__expand_open(
            unit.scope,
            &unit.arguments.read::<OpenInput>(type_name::<T>()),
            unit.place().item,
        )
    }
}

#[derive(CubeType)]
pub struct Columns<T: 'static> {
    words: Words,
    #[cube(comptime)]
    sheet: PhantomData<T>,
}

#[cube]
impl<T: Sheet> Columns<T> {
    pub fn over(input: &GatheredInput) -> Columns<T> {
        Columns::<T> {
            words: input.words.clone(),
            sheet: comptime!(PhantomData),
        }
    }

    pub fn total(&self, column: u32) -> Ticks {
        self.words.amount(column * comptime!(TICK_WORDS as u32))
    }
}

impl<T: Sheet> SystemParam for Columns<T> {
    fn tallies() -> Vec<TallyUse> {
        vec![TallyUse::Reads(sheet::<T>())]
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        Columns::<T>::__expand_over(
            unit.scope,
            &unit.arguments.read::<GatheredInput>(type_name::<T>()),
        )
    }
}

enum Entries {
    ByKey(ScatterGroups),
    Running(CubeTensor),
    Columns { rows: CubeTensor, columns: usize },
}

struct Opened {
    name: &'static str,
    items: usize,
    entries: Entries,
}

impl Opened {
    fn new(world: &World, system: &SystemInstance, id: TallyId) -> Self {
        let device = &world.device;
        let items = match system.spec.extent {
            Extent::Rows { table, .. } => (world.table(table).rows * system.keys as usize).max(1),
            Extent::Records { .. } | Extent::Dispatched => {
                panic!("{} posts totals but runs over no table", system.spec.name)
            }
        };
        Self {
            name: id.name,
            items,
            entries: match id.gathering {
                Gathering::ByKey(keys) => {
                    Entries::ByKey(ScatterGroups::new(device, items, world.table(keys).rows))
                }
                Gathering::Running => Entries::Running(device.empty(prefix_words(device, items))),
                Gathering::Columns(columns) => Entries::Columns {
                    rows: device.empty(items * columns * TICK_WORDS),
                    columns,
                },
            },
        }
    }

    fn argument(&self) -> BoundArgument {
        let words = match &self.entries {
            Entries::ByKey(groups) => &groups.buffer,
            Entries::Running(entries) => entries,
            Entries::Columns { rows, .. } => rows,
        };
        BoundArgument::new::<OpenInput>(
            self.name,
            OpenInputLaunch {
                words: words.buffer_arg(),
                items: self.items as u32,
            },
        )
    }

    fn keyed(&self) -> Option<(&'static str, ScatterGroups)> {
        match &self.entries {
            Entries::ByKey(groups) => Some((self.name, groups.clone())),
            Entries::Running(_) | Entries::Columns { .. } => None,
        }
    }

    fn gathered(&self, world: &World) -> Option<(&'static str, Gathered)> {
        let device = &world.device;
        let words = match &self.entries {
            Entries::ByKey(_) => None,
            Entries::Running(entries) => {
                tick_prefix(device, entries, self.items);
                Some(entries.clone())
            }
            Entries::Columns { rows, columns } => {
                let shape = [self.items, *columns];
                Some(sum_tick_columns(device, rows, shape, &world.faults))
            }
        };
        let rows = self.items;
        words.map(|words| (self.name, Gathered { words, rows }))
    }
}

struct Gathered {
    words: CubeTensor,
    rows: usize,
}

impl Gathered {
    fn argument(&self, name: &'static str) -> BoundArgument {
        BoundArgument::new::<GatheredInput>(
            name,
            GatheredInputLaunch {
                words: self.words.buffer_arg(),
                rows: self.rows as u32,
            },
        )
    }
}

#[derive(Default)]
pub struct Totals {
    gathered: RefCell<BTreeMap<&'static str, Gathered>>,
}

impl Totals {
    pub(crate) fn passing(
        &self,
        world: &World,
        systems: &[SystemInstance],
        launch: impl FnOnce(Vec<BoundArgument>),
    ) {
        let uses = systems.iter().flat_map(|system| {
            system
                .spec
                .tallies
                .iter()
                .map(move |&tally| (system, tally))
        });
        let opened = uses
            .clone()
            .filter_map(|(system, tally)| tally.posted().map(|id| Opened::new(world, system, id)))
            .collect::<Vec<_>>();
        let read = uses
            .filter_map(|(_, tally)| tally.read())
            .map(|id| self.gathered.borrow()[id.name].argument(id.name));
        launch(read.chain(opened.iter().map(Opened::argument)).collect());
        self.gather(world, &opened);
    }

    fn gather(&self, world: &World, opened: &[Opened]) {
        let (names, groups): (Vec<_>, Vec<_>) = opened.iter().filter_map(Opened::keyed).unzip();
        let sums = match groups.is_empty() {
            true => Vec::new(),
            false => ScatterGroups::sums_of(&world.device, &groups),
        };
        let keyed = names
            .into_iter()
            .zip(sums)
            .map(|(name, words)| (name, Gathered { words, rows: 0 }));
        let others = opened.iter().filter_map(|opened| opened.gathered(world));
        self.gathered.borrow_mut().extend(keyed.chain(others));
    }
}
