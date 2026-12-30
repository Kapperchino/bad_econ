use crate::{
    fault::{ArithmeticOverflow, FaultId, Faults},
    gift::AtomicWords,
    list::{List, ManyInput},
    operator::{prefix_words, tick_prefix},
    proof::allocate,
    stream::{StreamStore, Strip},
    system::{StandIn, StandIns, SystemInstance, SystemParam, SystemSpec, Unit},
    table::TableName,
    world::World,
};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    parallel::reduction::TickRows,
    storage::{
        flags::{FaultFlags, KernelFaults},
        layout::{HIGH_WORD, LOW_WORD, TICK_WORDS},
        tiles::Words,
        words::{Ticks, equal, lt, maximum, ticks, zero},
    },
    system::{
        AsBufferArg, BoundArgument, Extent, FrameArg, Gathering, InstanceArgument, TallyId,
        TallyUse,
    },
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::{any::type_name, cell::RefCell, collections::BTreeMap, marker::PhantomData, rc::Rc};

const SUM_WORDS: usize = 2;
const _: () = assert!(TICK_WORDS == SUM_WORDS);
const _: () = assert!(LOW_WORD == 0 && HIGH_WORD == 1);

pub trait Tally: 'static {
    type By: TableName;
}

pub trait Roll: 'static {}

pub trait Sheet: 'static {
    const COLUMNS: usize = 1;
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

#[derive(CubeType, CubeLaunch, FrameArg)]
pub struct OpenInput {
    pub words: Words,
    pub items: u32,
}

#[derive(CubeType, CubeLaunch, FrameArg)]
pub struct PostInput {
    pub sums: AtomicWords,
    pub keys: u32,
}

#[derive(CubeType, CubeLaunch, FrameArg)]
pub struct GatheredInput {
    pub words: Words,
    pub rows: u32,
}

impl OpenInput {
    fn stand_ins(name: &str) -> StandIns {
        StandIns::Known(vec![StandIn::new::<Self>(
            name,
            OpenInputCompilationArg {
                words: Words::standing(),
                items: Default::default(),
            },
        )])
    }
}

impl PostInput {
    fn stand_ins(name: &str) -> StandIns {
        StandIns::Known(vec![StandIn::new::<Self>(
            name,
            PostInputCompilationArg {
                sums: Words::standing(),
                keys: Default::default(),
            },
        )])
    }
}

impl GatheredInput {
    fn stand_ins(name: &str) -> StandIns {
        StandIns::Known(vec![StandIn::new::<Self>(
            name,
            GatheredInputCompilationArg {
                words: Words::standing(),
                rows: Default::default(),
            },
        )])
    }
}

#[derive(CubeType)]
pub struct Post<T: 'static> {
    sums: AtomicWords,
    keys: u32,
    #[cube(comptime)]
    tally: PhantomData<T>,
}

#[cube]
impl<T: Tally> Post<T> {
    pub fn open(input: &PostInput) -> Post<T> {
        Post::<T> {
            sums: input.sums.clone(),
            keys: input.keys,
            tally: comptime!(PhantomData),
        }
    }

    fn add(&mut self, word: u32, value: u32) {
        if value != 0 {
            self.sums[word as usize].fetch_add(value);
        }
    }

    pub(crate) fn reserve(&self, key: u32) -> bool {
        let mut first = false;
        if key < self.keys {
            first = self.sums[(2 * key) as usize].fetch_add(1u32) == 0;
        }
        first
    }

    fn add_carrying(&self, word: u32, value: u32) -> u32 {
        let mut carried = false;
        if value != 0 {
            let before = self.sums[word as usize].fetch_add(value);
            carried = before > comptime!(u32::MAX) - value;
        }
        u32::cast_from(carried)
    }

    pub fn post(&mut self, key: u32, first: u32, second: u32) {
        if key < self.keys {
            self.add(2 * key, first);
            self.add(2 * key + 1, second);
        }
    }

    pub(crate) fn post_checked(&self, key: u32, first: u32, second: u32, control: &mut [u32]) {
        let mut overflow = 0u32;
        if key >= self.keys {
            KernelFaults::new(comptime!(FaultFlags::INVALID_COORDINATE)).record(control);
        }
        if key < self.keys {
            let a = self.add_carrying(2 * key, first);
            let b = self.add_carrying(2 * key + 1, second);
            overflow = a | b;
        }
        if overflow != 0 {
            KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)).record(control);
        }
    }

    pub(crate) fn post_checked_amount(&self, key: u32, amount: Ticks, control: &mut [u32]) {
        let mut overflow = 0u32;
        if key >= self.keys {
            KernelFaults::new(comptime!(FaultFlags::INVALID_COORDINATE)).record(control);
        }
        if key < self.keys {
            let carry = self.add_carrying(2 * key, amount.extract(LOW_WORD));
            let high = amount.extract(HIGH_WORD) + carry;
            let lost = u32::cast_from(high < carry);
            overflow = lost | self.add_carrying(2 * key + 1, high);
        }
        if overflow != 0 {
            KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)).record(control);
        }
    }

    pub fn post_amount(&mut self, key: u32, amount: Ticks) {
        if key < self.keys {
            let carry = self.add_carrying(2 * key, amount.extract(LOW_WORD));
            self.add(2 * key + 1, amount.extract(HIGH_WORD) + carry);
        }
    }
}

impl<T: Tally> SystemParam for Post<T> {
    fn stand_ins() -> StandIns {
        PostInput::stand_ins(type_name::<T>())
    }

    fn tallies() -> Vec<TallyUse> {
        vec![TallyUse::Posts(tally::<T>())]
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        Post::<T>::__expand_open(
            unit.scope,
            &unit.arguments.read::<PostInput>(type_name::<T>()),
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

    pub fn amount(&self, key: u32) -> Ticks {
        ticks(self.first(key), self.second(key))
    }
}

impl<T: Tally> SystemParam for Sums<T> {
    fn stand_ins() -> StandIns {
        GatheredInput::stand_ins(type_name::<T>())
    }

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
    fn stand_ins() -> StandIns {
        OpenInput::stand_ins(type_name::<T>())
    }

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
    faults: Faults,
    #[cube(comptime)]
    roll: PhantomData<T>,
}

#[cube]
impl<T: Roll> Shares<T> {
    pub fn over(input: &GatheredInput, faults: &Faults) -> Shares<T> {
        Shares::<T> {
            words: input.words.clone(),
            rows: input.rows,
            faults: faults.clone(),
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
        let through = self.through(row);
        let before = self.before(row);
        let mut faults = self.faults.clone();
        faults.raise(
            comptime!(FaultId::of::<ArithmeticOverflow>()),
            lt(through, before) || lt(total, through),
        );
        let mut share = zero();
        if !equal(through, before) {
            share = allocate(before, through, amount, total).share;
        }
        share
    }
}

impl<T: Roll> SystemParam for Shares<T> {
    fn stand_ins() -> StandIns {
        GatheredInput::stand_ins(type_name::<T>()).joined(Faults::stand_ins())
    }

    fn tallies() -> Vec<TallyUse> {
        vec![TallyUse::Reads(roll::<T>())]
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        Shares::<T>::__expand_over(
            unit.scope,
            &unit.arguments.read::<GatheredInput>(type_name::<T>()),
            &Faults::of(unit),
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
    fn stand_ins() -> StandIns {
        OpenInput::stand_ins(type_name::<T>())
    }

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
    fn stand_ins() -> StandIns {
        GatheredInput::stand_ins(type_name::<T>())
    }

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
    List(StreamStore),
    Many {
        rows: StreamStore,
        added: CubeTensor,
    },
    ByKey(Gathered),
    Running(CubeTensor),
    Columns {
        rows: CubeTensor,
        columns: usize,
    },
}

struct Opened {
    name: &'static str,
    items: usize,
    entries: Entries,
}

impl Entries {
    fn words(&self) -> CubeTensor {
        match self {
            Self::List(rows) | Self::Many { rows, .. } => rows.words.clone(),
            Self::ByKey(sums) => sums.words(),
            Self::Running(words) | Self::Columns { rows: words, .. } => words.clone(),
        }
    }

    fn strip(device: &Device, id: TallyId, postings: &[usize]) -> Vec<Self> {
        let items = || postings.iter().map(|&posting| posting.max(1));
        match id.gathering {
            Gathering::List { words } => StreamStore::strip_of(device, id.name, words, items(), 0)
                .into_iter()
                .map(Self::List)
                .collect(),
            Gathering::Many { words } => postings
                .iter()
                .map(|&posting| Self::Many {
                    rows: StreamStore::sized(device, id.name, words, posting),
                    added: device.tensor(&[0]),
                })
                .collect(),
            Gathering::ByKey(_) => {
                let sums = Strip::new(device, items().map(|keys| keys * SUM_WORDS));
                device.clear(&sums.words);
                Gathered::sharing(sums, items())
                    .into_iter()
                    .map(Self::ByKey)
                    .collect()
            }
            Gathering::Running => {
                Strip::new(device, items().map(|items| prefix_words(device, items)))
                    .parts()
                    .into_iter()
                    .map(Self::Running)
                    .collect()
            }
            Gathering::Columns(columns) => {
                Strip::new(device, items().map(|items| items * columns * TICK_WORDS))
                    .parts()
                    .into_iter()
                    .map(|rows| Self::Columns { rows, columns })
                    .collect()
            }
        }
    }
}

impl Opened {
    fn new(device: &Device, name: &'static str, posting: usize, entries: Entries) -> Self {
        match posting {
            0 => device.clear(&entries.words()),
            _ => {}
        }
        Self {
            name,
            items: posting.max(1),
            entries,
        }
    }

    fn argument(&self) -> InstanceArgument {
        match &self.entries {
            Entries::List(list) => list.emit_argument(),
            Entries::Many { rows, added } => ManyInput::argument(self.name, rows, added),
            Entries::ByKey(sums) => InstanceArgument::of::<PostInput>(
                self.name,
                PostInputLaunch {
                    sums: sums.words().buffer_arg(),
                    keys: self.items as u32,
                },
            ),
            Entries::Running(_) | Entries::Columns { .. } => InstanceArgument::of::<OpenInput>(
                self.name,
                OpenInputLaunch {
                    words: self.entries.words().buffer_arg(),
                    items: self.items as u32,
                },
            ),
        }
    }
}

#[derive(Clone)]
struct Gathered {
    strip: Rc<Strip>,
    part: usize,
    rows: usize,
}

impl Gathered {
    fn alone(words: &CubeTensor, rows: usize) -> Self {
        Self {
            strip: Rc::new(Strip::whole(words.clone())),
            part: 0,
            rows,
        }
    }

    fn sharing(strip: Strip, rows: impl Iterator<Item = usize>) -> Vec<Self> {
        let strip = Rc::new(strip);
        rows.enumerate()
            .map(|(part, rows)| Self {
                strip: strip.clone(),
                part,
                rows,
            })
            .collect()
    }

    fn words(&self) -> CubeTensor {
        self.strip.part(self.part)
    }

    fn shares(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.strip, &other.strip)
    }

    fn side_by_side(device: &Device, gathered: &[Self]) -> Vec<Self> {
        match gathered {
            [first, others @ ..] if !others.iter().all(|other| other.shares(first)) => {
                let words = gathered.iter().map(Self::words).collect::<Vec<_>>();
                Self::sharing(
                    Strip::joining(device, &words),
                    gathered.iter().map(|gathered| gathered.rows),
                )
            }
            _ => gathered.to_vec(),
        }
    }

    fn argument(&self, name: &'static str) -> InstanceArgument {
        InstanceArgument::of::<GatheredInput>(
            name,
            GatheredInputLaunch {
                words: self.words().buffer_arg(),
                rows: self.rows as u32,
            },
        )
    }
}

pub struct Pooled<T> {
    pub firsts: Vec<u32>,
    words: CubeTensor,
    tally: PhantomData<T>,
}

fn latest<V: Clone>(kept: &RefCell<BTreeMap<&'static str, V>>, name: &str, missing: &str) -> V {
    let held = kept.borrow().get(name).cloned();
    held.unwrap_or_else(|| panic!("{missing} {name}"))
}

#[derive(Default)]
pub struct Totals {
    gathered: RefCell<BTreeMap<&'static str, Gathered>>,
    lists: RefCell<BTreeMap<&'static str, StreamStore>>,
    rooms: RefCell<BTreeMap<&'static str, usize>>,
    added: RefCell<BTreeMap<&'static str, CubeTensor>>,
}

pub(crate) struct Cue<'a> {
    pub world: &'a World,
    pub totals: &'a Totals,
}

impl Cue<'_> {
    pub fn items(&self, spec: &SystemSpec) -> usize {
        match spec.extent {
            Extent::Rows { table, keys } => {
                self.world.table(table).rows * self.world.extents.count(keys) as usize
            }
            Extent::Listed { list } => self.totals.listed(list).capacity,
            Extent::Records { .. } | Extent::Dispatched => {
                panic!("{} posts totals but runs over no table", spec.name)
            }
        }
    }

    fn posting(&self, spec: &SystemSpec, id: TallyId) -> usize {
        match id.gathering {
            Gathering::ByKey(table) => self.world.table(table).rows,
            Gathering::Many { .. } => self.totals.room(id.name),
            Gathering::Running | Gathering::Columns(_) | Gathering::List { .. } => self.items(spec),
        }
    }
}

pub(crate) struct Passing<'a> {
    cues: &'a [Cue<'a>],
    opened: Vec<Vec<Opened>>,
}

impl<'a> Passing<'a> {
    pub fn open<'s>(cues: &'a [Cue<'a>], specs: impl IntoIterator<Item = &'s SystemSpec>) -> Self {
        let posted = specs.into_iter().flat_map(|spec| {
            spec.tallies
                .iter()
                .filter_map(move |tally| tally.posted().map(|id| (spec, id)))
        });
        let opened = posted.fold(
            cues.iter().map(|_| Vec::new()).collect::<Vec<_>>(),
            |mut opened, (spec, id)| {
                let postings = cues
                    .iter()
                    .map(|cue| cue.posting(spec, id))
                    .collect::<Vec<_>>();
                let device = &cues[0].world.device;
                let entries = Entries::strip(device, id, &postings);
                opened
                    .iter_mut()
                    .zip(postings.iter().zip(entries))
                    .for_each(|(opened, (&posting, entries))| {
                        opened.push(Opened::new(device, id.name, posting, entries));
                    });
                opened
            },
        );
        Self { cues, opened }
    }

    pub fn arguments<'s>(
        &self,
        cue: usize,
        specs: impl IntoIterator<Item = &'s SystemSpec>,
    ) -> Vec<InstanceArgument> {
        let totals = self.cues[cue].totals;
        specs
            .into_iter()
            .flat_map(|spec| spec.tallies.iter().filter_map(|tally| tally.read()))
            .map(|id| (id.name, id.gathering))
            .collect::<BTreeMap<_, _>>()
            .into_iter()
            .map(|(name, gathering)| totals.argument(name, gathering))
            .chain(self.opened[cue].iter().map(Opened::argument))
            .collect()
    }

    pub fn close(self) {
        let device = &self.cues[0].world.device;
        let (mut sheets, mut columns) = (Vec::new(), Vec::new());
        self.cues
            .iter()
            .zip(&self.opened)
            .for_each(|(cue, opened)| {
                let totals = cue.totals;
                opened.iter().for_each(|opened| {
                    let (name, items) = (opened.name, opened.items);
                    match &opened.entries {
                        Entries::List(rows) => totals.keep_list(name, rows),
                        Entries::Many { rows, added } => {
                            totals.keep_list(name, rows);
                            totals.added.borrow_mut().insert(name, added.clone());
                        }
                        Entries::Running(words) => {
                            tick_prefix(device, words, items);
                            totals.gather(name, Gathered::alone(words, items));
                        }
                        Entries::ByKey(sums) => totals.gather(name, sums.clone()),
                        &Entries::Columns {
                            ref rows,
                            columns: count,
                        } => {
                            sheets.push(Sheaf {
                                totals,
                                name,
                                rows: items,
                            });
                            columns.push(TickRows {
                                words: rows,
                                rows: items,
                                columns: count,
                            });
                        }
                    }
                });
            });
        if !columns.is_empty() {
            let totals = TickRows::summed(device, &columns, &self.cues[0].world.faults);
            Sheaf::store_all(sheets, totals);
        }
    }
}

struct Sheaf<'a> {
    totals: &'a Totals,
    name: &'static str,
    rows: usize,
}

impl Sheaf<'_> {
    fn store_all(sheaves: Vec<Self>, strip: Strip) {
        let gathered = Gathered::sharing(strip, sheaves.iter().map(|sheaf| sheaf.rows));
        sheaves
            .iter()
            .zip(gathered)
            .for_each(|(sheaf, gathered)| sheaf.totals.gather(sheaf.name, gathered));
    }
}

impl Totals {
    pub(crate) fn passing(
        &self,
        world: &World,
        systems: &[SystemInstance],
        launch: impl FnOnce(Vec<BoundArgument>),
    ) {
        let cues = [Cue {
            world,
            totals: self,
        }];
        let specs = || systems.iter().map(|system| system.spec.as_ref());
        let passing = Passing::open(&cues, specs());
        launch(
            passing
                .arguments(0, specs())
                .into_iter()
                .map(|argument| argument.argument)
                .collect(),
        );
        passing.close();
    }

    fn argument(&self, name: &'static str, gathering: Gathering) -> InstanceArgument {
        match gathering {
            Gathering::List { .. } | Gathering::Many { .. } => self.listed(name).emit_argument(),
            Gathering::ByKey(_) | Gathering::Running | Gathering::Columns(_) => {
                self.gathered.borrow()[name].argument(name)
            }
        }
    }

    fn room(&self, name: &str) -> usize {
        latest(&self.rooms, name, "no room was made for the list")
    }

    pub(crate) fn make_room<L: List>(&self, rows: usize) {
        self.rooms.borrow_mut().insert(type_name::<L>(), rows);
    }

    pub(crate) fn added<L: List>(&self, device: &Device) -> Result<usize> {
        let added = self.added.borrow()[type_name::<L>()].clone();
        Ok(device.read(&added)?[0] as usize)
    }

    pub fn list<L: List>(&self) -> StreamStore {
        self.listed(type_name::<L>())
    }

    pub fn sheet<S: Sheet>(&self) -> CubeTensor {
        let missing = "no earlier system fills the sheet";
        latest(&self.gathered, type_name::<S>(), missing).words()
    }

    fn summed<T: Tally>(&self) -> Gathered {
        let missing = "no earlier system posts the tally";
        latest(&self.gathered, type_name::<T>(), missing)
    }

    pub(crate) fn pooled<'s, T: Tally>(
        device: &Device,
        totals: impl IntoIterator<Item = &'s Self>,
    ) -> Pooled<T> {
        let sums = totals.into_iter().map(Self::summed::<T>);
        let sums = Gathered::side_by_side(device, &sums.collect::<Vec<_>>());
        Pooled {
            words: match sums.first() {
                Some(first) => first.strip.words.clone(),
                None => device.tensor(&[0; SUM_WORDS]),
            },
            firsts: sums
                .iter()
                .map(|sums| (sums.strip.start(sums.part) / SUM_WORDS) as u32)
                .collect(),
            tally: PhantomData,
        }
    }

    pub(crate) fn clear<T: Tally>(&self, device: &Device, rows: usize) {
        let words = device.empty((SUM_WORDS * rows).max(1));
        device.clear(&words);
        self.gather(type_name::<T>(), Gathered::alone(&words, rows));
    }

    pub(crate) fn hand_over_sums<T: Tally>(&self, pooled: &Pooled<T>) {
        self.gather(type_name::<T>(), Gathered::alone(&pooled.words, 0));
    }

    pub(crate) fn listed(&self, name: &str) -> StreamStore {
        latest(&self.lists, name, "no earlier system fills the list")
    }

    pub fn hand_over<L: List>(&self, rows: StreamStore) {
        let name = type_name::<L>();
        let named = StreamStore {
            label: name.into(),
            ..rows
        };
        self.lists.borrow_mut().insert(name, named);
    }

    fn keep_list(&self, name: &'static str, rows: &StreamStore) {
        self.lists.borrow_mut().insert(name, rows.clone());
    }

    fn gather(&self, name: &'static str, gathered: Gathered) {
        self.gathered.borrow_mut().insert(name, gathered);
    }
}
