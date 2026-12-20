use crate::{
    fault::{ArithmeticOverflow, FaultId, Faults},
    list::{List, ManyInput},
    operator::{prefix_words, tick_prefix},
    stream::{StreamStore, Strip},
    system::{StandIn, StandIns, SystemInstance, SystemParam, SystemSpec, Unit},
    table::TableName,
    world::World,
};
use anyhow::Result;
use bad_econ_compute::{
    Device,
    parallel::{
        reduction::TickRows,
        scatter::{ScatterGroups, ScatterSize, ScatterSlots},
    },
    storage::{
        layout::{HIGH_WORD, LOW_WORD, TICK_WORDS},
        tiles::Words,
        words::{Ticks, bounded_product_ratio, lt, maximum, minus, ticks, zero},
    },
    system::{
        AsBufferArg, BoundArgument, Extent, FrameArg, Gathering, InstanceArgument, TallyId,
        TallyUse,
    },
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::{any::type_name, cell::RefCell, collections::BTreeMap, marker::PhantomData, rc::Rc};

const HALF_BITS: u32 = u32::BITS / 2;
const SUM_WORDS: usize = 2;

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

    pub fn post_amount(&mut self, key: u32, amount: Ticks) {
        let low = amount.extract(LOW_WORD);
        let high = amount.extract(HIGH_WORD);
        self.post(
            key,
            low & comptime!((1u32 << HALF_BITS) - 1),
            (low >> comptime!(HALF_BITS)) | (high << comptime!(HALF_BITS)),
        );
    }
}

impl<T: Tally> SystemParam for Post<T> {
    fn stand_ins() -> StandIns {
        OpenInput::stand_ins(type_name::<T>())
    }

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
pub struct PostEach<T: 'static, L: 'static> {
    words: Words,
    slots: ScatterSlots,
    #[cube(comptime)]
    tally: PhantomData<(T, L)>,
}

#[cube]
impl<T: Tally, L: List> PostEach<T, L> {
    pub fn open(input: &OpenInput) -> PostEach<T, L> {
        PostEach::<T, L> {
            words: input.words.clone(),
            slots: ScatterSlots::new(input.items),
            tally: comptime!(PhantomData),
        }
    }

    pub fn post(&mut self, row: u32, key: u32, first: u32, second: u32) {
        self.slots.store(&mut self.words, row, key, first, second);
    }
}

impl<T: Tally, L: List> SystemParam for PostEach<T, L> {
    fn stand_ins() -> StandIns {
        OpenInput::stand_ins(type_name::<T>())
    }

    fn tallies() -> Vec<TallyUse> {
        vec![TallyUse::PostsEach {
            tally: tally::<T>(),
            list: type_name::<L>(),
        }]
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        PostEach::<T, L>::__expand_open(
            unit.scope,
            &unit.arguments.read::<OpenInput>(type_name::<T>()),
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
        let low = u64::cast_from(self.first(key));
        let whole = low + (u64::cast_from(self.second(key)) << comptime!(u64::from(HALF_BITS)));
        ticks(
            u32::cast_from(whole),
            u32::cast_from(whole >> comptime!(u64::from(u32::BITS))),
        )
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
            lt(through, before),
        );
        minus(
            bounded_product_ratio(through, amount, total),
            bounded_product_ratio(before, amount, total),
        )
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
            &unit.arguments.read::<Faults>(""),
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
    ByKey(ScatterGroups),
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
    fn words(&self) -> &CubeTensor {
        match self {
            Self::List(rows) | Self::Many { rows, .. } => &rows.words,
            Self::ByKey(groups) => &groups.buffer,
            Self::Running(words) | Self::Columns { rows: words, .. } => words,
        }
    }

    fn strip(device: &Device, id: TallyId, sizes: &[Size]) -> Vec<Self> {
        let items = || sizes.iter().map(Size::items);
        match id.gathering {
            Gathering::List { words } => StreamStore::strip_of(device, id.name, words, items(), 0)
                .into_iter()
                .map(Self::List)
                .collect(),
            Gathering::Many { words } => sizes
                .iter()
                .map(|size| Self::Many {
                    rows: StreamStore::sized(device, id.name, words, size.posting),
                    added: device.tensor(&[0]),
                })
                .collect(),
            Gathering::ByKey(_) => {
                let groups = sizes.iter().map(|size| ScatterSize {
                    items: size.items(),
                    keys: size.keys,
                });
                ScatterGroups::strip(device, groups)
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

#[derive(Clone, Copy)]
struct Size {
    posting: usize,
    keys: usize,
}

impl Size {
    fn items(&self) -> usize {
        self.posting.max(1)
    }
}

impl Opened {
    fn new(device: &Device, name: &'static str, size: &Size, entries: Entries) -> Self {
        match size.posting {
            0 => device.clear(entries.words()),
            _ => {}
        }
        Self {
            name,
            items: size.items(),
            entries,
        }
    }

    fn argument(&self) -> InstanceArgument {
        match &self.entries {
            Entries::List(list) => list.emit_argument(),
            Entries::Many { rows, added } => ManyInput::argument(self.name, rows, added),
            Entries::ByKey(_) | Entries::Running(_) | Entries::Columns { .. } => {
                InstanceArgument::of::<OpenInput>(
                    self.name,
                    OpenInputLaunch {
                        words: self.entries.words().buffer_arg(),
                        items: self.items as u32,
                    },
                )
            }
        }
    }

    fn keyed(&self) -> Option<(&'static str, ScatterGroups)> {
        match &self.entries {
            Entries::ByKey(groups) => Some((self.name, groups.clone())),
            Entries::Running(_)
            | Entries::Columns { .. }
            | Entries::List(_)
            | Entries::Many { .. } => None,
        }
    }

    fn listed(&self) -> Option<(&'static str, StreamStore)> {
        match &self.entries {
            Entries::List(rows) | Entries::Many { rows, .. } => Some((self.name, rows.clone())),
            Entries::ByKey(_) | Entries::Running(_) | Entries::Columns { .. } => None,
        }
    }

    fn added(&self) -> Option<(&'static str, CubeTensor)> {
        match &self.entries {
            Entries::Many { added, .. } => Some((self.name, added.clone())),
            Entries::List(_)
            | Entries::ByKey(_)
            | Entries::Running(_)
            | Entries::Columns { .. } => None,
        }
    }

    fn running(&self, device: &Device) -> Option<(&'static str, Gathered)> {
        match &self.entries {
            Entries::Running(entries) => {
                tick_prefix(device, entries, self.items);
                Some((
                    self.name,
                    Gathered {
                        strip: Rc::new(Strip::whole(entries.clone())),
                        part: 0,
                        rows: self.items,
                    },
                ))
            }
            Entries::ByKey(_)
            | Entries::List(_)
            | Entries::Many { .. }
            | Entries::Columns { .. } => None,
        }
    }

    fn columns(&self) -> Option<(&'static str, TickRows<'_>)> {
        match &self.entries {
            Entries::Columns { rows, columns } => Some((
                self.name,
                TickRows {
                    words: rows,
                    rows: self.items,
                    columns: *columns,
                },
            )),
            Entries::ByKey(_) | Entries::List(_) | Entries::Many { .. } | Entries::Running(_) => {
                None
            }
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
                let strip = Rc::new(Strip::joining(device, &words));
                gathered
                    .iter()
                    .enumerate()
                    .map(|(part, gathered)| Self {
                        strip: strip.clone(),
                        part,
                        rows: gathered.rows,
                    })
                    .collect()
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

    fn size(&self, spec: &SystemSpec, tally: TallyUse, id: TallyId) -> Size {
        let posting = match (tally, id.gathering) {
            (TallyUse::Posts(_), Gathering::Many { .. }) => self.totals.room(id.name),
            (TallyUse::PostsEach { list, .. }, _) => self.totals.listed(list).capacity,
            (TallyUse::Posts(_) | TallyUse::Reads(_), _) => self.items(spec),
        };
        Size {
            posting,
            keys: match id.gathering {
                Gathering::ByKey(table) => self.world.table(table).rows,
                _ => 0,
            },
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
                .filter_map(move |&tally| tally.posted().map(|id| (spec, tally, id)))
        });
        let opened = posted.fold(
            cues.iter().map(|_| Vec::new()).collect::<Vec<_>>(),
            |mut opened, (spec, tally, id)| {
                let sizes = cues
                    .iter()
                    .map(|cue| cue.size(spec, tally, id))
                    .collect::<Vec<_>>();
                let device = &cues[0].world.device;
                let entries = Entries::strip(device, id, &sizes);
                opened.iter_mut().zip(sizes.iter().zip(entries)).for_each(
                    |(opened, (size, entries))| {
                        opened.push(Opened::new(device, id.name, size, entries));
                    },
                );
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
        let opened = || {
            self.cues
                .iter()
                .zip(&self.opened)
                .flat_map(|(cue, opened)| opened.iter().map(|opened| (cue.totals, opened)))
        };
        self.cues
            .iter()
            .zip(&self.opened)
            .for_each(|(cue, opened)| cue.totals.keep(device, opened));
        let keyed = opened().filter_map(|(totals, opened)| Some((totals, opened.keyed()?)));
        let (keyed, groups): (Vec<_>, Vec<_>) = keyed
            .map(|(totals, (name, groups))| {
                (
                    Sheaf {
                        totals,
                        name,
                        rows: 0,
                    },
                    groups,
                )
            })
            .unzip();
        let columns = opened().filter_map(|(totals, opened)| Some((totals, opened.columns()?)));
        let (sheets, columns): (Vec<_>, Vec<_>) = columns
            .map(|(totals, (name, columns))| {
                let rows = columns.rows;
                (Sheaf { totals, name, rows }, columns)
            })
            .unzip();
        if !groups.is_empty() {
            Sheaf::store_all(keyed, ScatterGroups::summed(device, &groups));
        }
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
        let strip = Rc::new(strip);
        sheaves.into_iter().enumerate().for_each(|(part, sheaf)| {
            let gathered = Gathered {
                strip: strip.clone(),
                part,
                rows: sheaf.rows,
            };
            sheaf
                .totals
                .gathered
                .borrow_mut()
                .insert(sheaf.name, gathered);
        });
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
        *self
            .rooms
            .borrow()
            .get(name)
            .unwrap_or_else(|| panic!("no room was made for the list {name}"))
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
        let name = type_name::<S>();
        self.gathered
            .borrow()
            .get(name)
            .map(Gathered::words)
            .unwrap_or_else(|| panic!("no earlier system fills the sheet {name}"))
    }

    fn summed<T: Tally>(&self) -> Gathered {
        let name = type_name::<T>();
        self.gathered
            .borrow()
            .get(name)
            .cloned()
            .unwrap_or_else(|| panic!("no earlier system posts the tally {name}"))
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
                None => ScatterGroups::none(device, 1),
            },
            firsts: sums
                .iter()
                .map(|sums| (sums.strip.start(sums.part) / SUM_WORDS) as u32)
                .collect(),
            tally: PhantomData,
        }
    }

    pub(crate) fn hand_over_sums<T: Tally>(&self, pooled: &Pooled<T>) {
        self.gathered.borrow_mut().insert(
            type_name::<T>(),
            Gathered {
                strip: Rc::new(Strip::whole(pooled.words.clone())),
                part: 0,
                rows: 0,
            },
        );
    }

    pub(crate) fn listed(&self, name: &str) -> StreamStore {
        self.lists
            .borrow()
            .get(name)
            .cloned()
            .unwrap_or_else(|| panic!("no earlier system fills the list {name}"))
    }

    pub fn hand_over<L: List>(&self, rows: StreamStore) {
        let name = type_name::<L>();
        let named = StreamStore {
            label: name.into(),
            ..rows
        };
        self.lists.borrow_mut().insert(name, named);
    }

    fn keep(&self, device: &Device, opened: &[Opened]) {
        self.lists
            .borrow_mut()
            .extend(opened.iter().filter_map(Opened::listed));
        self.added
            .borrow_mut()
            .extend(opened.iter().filter_map(Opened::added));
        self.gathered
            .borrow_mut()
            .extend(opened.iter().filter_map(|opened| opened.running(device)));
    }
}
