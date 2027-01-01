mod sum;
use super::{ActiveInput, ActiveInputLaunch, FilterPlan};
use crate::world::incremental::{Action, Subject, Work, record};
use crate::{
    Buffer,
    gift::AtomicWords,
    index::{IndexId, IndexInput},
    stream::{Counts, DISPATCH_GROUPS, Words},
    system,
    system::{
        FilterTouch, Reach, ResourceTouch, Sharing, StandIn, StandIns, SystemParam, Touch, Unit,
    },
    table::{ColumnId, ColumnMarker, Domain},
    world::{Revisions, World},
};
use bad_econ_compute::{
    gpu::tensor::word_slice,
    storage::words::ceildiv,
    system::{AsBufferArg, BoundArgument, Config, Journal, Members, Tiling, dispatch},
};
use cubecl::prelude::*;
use std::{
    marker::PhantomData,
    sync::{Arc, Mutex, OnceLock},
};
pub use sum::RunningSum;

#[derive(Clone)]
pub struct Changes {
    inputs: Vec<Dependency>,
    outputs: Vec<ColumnId>,
    sum: Option<sum::Sum>,
}

#[derive(Clone)]
pub struct Dependency {
    source: ColumnId,
    links: Vec<ColumnId>,
    owner: Option<ColumnId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Record {
    Rows,
    Blocks(u32),
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct Entries {
    words: AtomicWords,
    #[cube(comptime)]
    record: Record,
    span: u32,
    rows: u32,
}

#[cube]
fn allocate(words: &AtomicWords, count: u32, span: u32, population: u32, dense_at: u32) -> u32 {
    let start = words[0].fetch_add(count);
    let end = start + count;
    let dense = population > 0 && end >= dense_at;
    let groups = ceildiv(select(dense, population, end), span);
    words[1].fetch_max(min(groups, comptime!(DISPATCH_GROUPS)));
    words[2].fetch_max(ceildiv(groups, comptime!(DISPATCH_GROUPS)));
    words[3].fetch_max(1u32);
    start
}

#[cube]
fn row_bit(row: u32) -> u32 {
    1u32 << (row & 31u32)
}

#[cube]
fn admit(words: &AtomicWords, base: u32, row: u32) -> bool {
    let bit = row_bit(row);
    let prior = words[(base + (row >> 5u32)) as usize].fetch_or(bit);
    prior & bit == 0
}

#[derive(CubeType)]
pub struct Notify<C: 'static, S: 'static> {
    entries: Entries,
    #[cube(comptime)]
    key: PhantomData<(C, S)>,
}

#[cube]
impl<C: 'static, S: 'static> Notify<C, S> {
    pub fn mark(&self, row: u32) {
        self.entries.mark(row);
    }
}

#[cube]
impl Entries {
    fn record_row(&self, row: u32) {
        if admit(&self.words, 4u32, row) {
            let at = allocate(&self.words, 1u32, self.span, 0u32, 0u32);
            self.words[(at + ceildiv(self.rows, 32u32) + 4) as usize].store(row);
        }
    }

    fn mark(&self, row: u32) {
        match comptime!(self.record) {
            Record::Blocks(count) => {
                let group = (row / self.span) % comptime!(count);
                self.words[group as usize].store(1u32);
            }
            Record::Rows => {
                if row < self.rows {
                    self.record_row(row);
                }
            }
        }
    }
}

fn label(name: &str, column: ColumnId) -> String {
    format!("changes/{name}/{}/{}", column.table, column.name)
}

impl<C: ColumnMarker, S: 'static> SystemParam for Notify<C, S> {
    fn resources() -> Vec<ResourceTouch> {
        vec![ResourceTouch {
            bindings: 1,
            ..ResourceTouch::standing(std::any::type_name::<S>(), Sharing::Commute)
        }]
    }
    fn journals() -> Vec<Journal> {
        vec![Journal {
            column: C::ID,
            watcher: std::any::type_name::<S>(),
        }]
    }

    fn stand_ins() -> StandIns {
        StandIns::Known(vec![StandIn::new::<Entries>(
            &label(std::any::type_name::<S>(), C::ID),
            EntriesCompilationArg {
                words: Words::standing(),
                record: Record::Rows,
                span: Default::default(),
                rows: Default::default(),
            },
        )])
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        NotifyExpand {
            entries: unit
                .arguments
                .read::<Entries>(&label(std::any::type_name::<S>(), C::ID))
                .clone(),
            key: PhantomData,
        }
    }
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub(crate) struct Observers {
    #[cube(comptime)]
    pub(crate) columns: Arc<[ColumnId]>,
    logs: Sequence<Entries>,
}

impl Observers {
    pub fn of(unit: &Unit<'_>) -> ComptimeOptionExpand<Self> {
        match unit.arguments.find::<Self>("") {
            Some(observers) => ComptimeOptionExpand::Some(observers.clone()),
            None => ComptimeOptionExpand::None,
        }
    }

    pub fn argument(world: &World, journals: &[(Journal, Arc<Log>)]) -> Option<BoundArgument> {
        (!journals.is_empty()).then(|| {
            let mut logs = SequenceArg::new();
            for (_, log) in journals {
                logs.push(log.entries(world));
            }
            BoundArgument::new::<Self>(
                "",
                ObserversLaunch {
                    columns: journals.iter().map(|(id, _)| id.column).collect(),
                    logs,
                },
            )
        })
    }
}

#[cube]
impl Observers {
    pub fn mark(&self, #[comptime] column: ColumnId, row: u32) {
        #[unroll]
        for index in 0..comptime!(self.columns.len()) {
            if comptime!(self.columns[index] == column) {
                self.logs.index(index).mark(row);
            }
        }
    }
}

pub(crate) struct Log {
    pub rows: usize,
    words: OnceLock<Buffer>,
    record: Record,
    span: u32,
    layout: Mutex<Revisions>,
    last: Mutex<Revisions>,
    totals: Mutex<Option<Buffer>>,
}

impl Log {
    pub fn new(world: &World, rows: usize) -> Self {
        Self {
            rows,
            words: OnceLock::new(),
            record: Record::Rows,
            span: world.device.workgroup(),
            layout: Mutex::default(),
            last: Mutex::default(),
            totals: Mutex::default(),
        }
    }

    pub(crate) fn blocks(world: &World, rows: usize, groups: u32) -> Self {
        Self {
            record: Record::Blocks(groups),
            ..Self::new(world, rows)
        }
    }

    pub(crate) fn dirty(&self, blocks: u32) -> Option<&Buffer> {
        self.words
            .get()
            .filter(|_| self.record == Record::Blocks(blocks))
    }

    fn header(&self) -> usize {
        match self.record {
            Record::Rows => 4 + self.rows.div_ceil(32),
            Record::Blocks(count) => count as usize,
        }
    }

    fn clear(&self, world: &World, words: &Buffer) {
        world.device.clear(&word_slice(words, 0, self.header()));
    }

    fn words(&self, world: &World) -> &Buffer {
        self.words.get_or_init(|| {
            let entries = match self.record {
                Record::Rows => self.rows,
                Record::Blocks(_) => 0,
            };
            let words = world.device.empty(self.header() + entries);
            self.clear(world, &words);
            words
        })
    }

    fn entries(&self, world: &World) -> EntriesLaunch {
        EntriesLaunch {
            words: self.words(world).buffer_arg(),
            record: self.record,
            span: self.span,
            rows: self.rows as u32,
        }
    }

    pub fn argument(&self, world: &World, id: Journal) -> BoundArgument {
        BoundArgument::new::<Entries>(&label(id.watcher, id.column), self.entries(world))
    }
}

#[derive(CubeType, CubeLaunch)]
struct Owners {
    contributions: ComptimeOption<sum::Contributions>,
    table: Words,
    first: u32,
    rows: u32,
}

#[derive(CubeType, CubeLaunch)]
struct Destination {
    rows: Words,
    counts: AtomicWords,
    flags: ComptimeOption<AtomicWords>,
    population: u32,
    dense_at: u32,
    span: u32,
}

#[cube]
impl Destination {
    fn append(&mut self, row: u32) {
        #[comptime]
        let fresh = match &self.flags {
            ComptimeOption::Some(flags) => admit(flags, 0u32, row),
            ComptimeOption::None => true,
        };
        if fresh {
            let first = allocate(
                &self.counts,
                1u32,
                self.span,
                self.population,
                self.dense_at,
            );
            if self.population == 0 || first + 1 < self.dense_at {
                self.rows.set(first, row);
            }
        }
    }

    fn related(&mut self, index: &IndexInput, row: u32, parents: u32) {
        let count = index.held(row);
        if count > 0 {
            let start = index.first(row);
            #[comptime]
            match &self.flags {
                ComptimeOption::Some(_) => {
                    for item in 0u32..count {
                        self.append(index.row(start + item));
                    }
                }
                ComptimeOption::None => {
                    let first = allocate(
                        &self.counts,
                        count,
                        self.span,
                        self.population,
                        self.dense_at,
                    );
                    let base = index.row(start);
                    let contiguous = parents == 1
                        && self.population > 0
                        && index.row(start + count - 1) - base == count - 1;
                    if contiguous {
                        self.counts[4].store(base + 1);
                    } else if self.population == 0 || first + count < self.dense_at {
                        for item in 0u32..count {
                            self.rows.set(first + item, index.row(start + item));
                        }
                    }
                }
            }
        }
    }

    fn grouped(&mut self, owners: &Owners, row: u32) {
        let target = owners.table.get(owners.first + row);
        #[comptime]
        match &owners.contributions {
            ComptimeOption::Some(sum) => {
                let change = sum.update(&owners.table, row, target, owners.rows);
                if change.removed {
                    self.append(change.previous);
                }
                if change.changed {
                    self.append(target);
                }
            }
            ComptimeOption::None => {
                if target < owners.rows {
                    self.append(target);
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct Propagation {
    owners: ComptimeOption<Owners>,
    source: AtomicWords,
    output: Destination,
    links: ComptimeOption<IndexInput>,
    previous: ComptimeOption<Words>,
    rows: u32,
}

#[system(threads)]
fn propagate(input: Config<Propagation>, members: Members) {
    let mut input = input.value;
    let at = members.item;
    #[comptime]
    let count = match &input.previous {
        ComptimeOption::Some(previous) => previous.get(0),
        ComptimeOption::None => input.source[0].load(),
    };
    if at < count {
        #[comptime]
        let row = match &input.previous {
            ComptimeOption::Some(_) => input.source[at as usize].load(),
            ComptimeOption::None => {
                let start = 4u32 + ceildiv(input.rows, 32u32);
                let row = input.source[(start + at) as usize].load();
                input.source[(4u32 + (row >> 5u32)) as usize].fetch_and(!row_bit(row));
                row
            }
        };
        #[comptime]
        match &input.links {
            ComptimeOption::Some(index) => input.output.related(index, row, count),
            ComptimeOption::None =>
            {
                #[comptime]
                match &input.owners {
                    ComptimeOption::Some(owners) => input.output.grouped(owners, row),
                    ComptimeOption::None => input.output.append(row),
                }
            }
        }
    }
}

struct Active {
    rows: Buffer,
    counts: Counts,
    flags: Option<Buffer>,
    span: u32,
    population: u32,
    dense_at: u32,
}

enum Destinations {
    Local,
    Unique,
    Overlapping,
}

impl Active {
    fn new(
        world: &World,
        rows: usize,
        span: u32,
        population: u32,
        destinations: Destinations,
    ) -> Self {
        let device = &world.device;
        let dense_at = match (population, &destinations) {
            (0, _) => 0,
            (n, Destinations::Local) => n - n / 2,
            (n, _) => n - n / 4,
        };
        let flags = match destinations {
            Destinations::Local | Destinations::Unique => None,
            Destinations::Overlapping => {
                let flags = device.empty(rows.div_ceil(32).max(1));
                device.clear(&flags);
                Some(flags)
            }
        };
        Self {
            rows: device.empty(
                match dense_at {
                    0 => rows,
                    _ => dense_at as usize,
                }
                .max(1)
                .next_multiple_of(span as usize),
            ),
            counts: Counts::new(device, 2),
            dense_at,
            flags,
            span,
            population,
        }
    }

    fn launch(&self) -> DestinationLaunch {
        DestinationLaunch {
            population: self.population,
            dense_at: self.dense_at,
            rows: self.rows.buffer_arg(),
            counts: self.counts.words.buffer_arg(),
            span: self.span,
            flags: match &self.flags {
                Some(flags) => ComptimeOptionArgs::Some(flags.buffer_arg()),
                None => ComptimeOptionArgs::None,
            },
        }
    }
}

impl Changes {
    pub fn filter(name: &'static str, source: ColumnId, link: Option<ColumnId>) -> FilterTouch {
        Self::through(name, source, link.into_iter().collect())
    }

    pub fn through(name: &'static str, source: ColumnId, links: Vec<ColumnId>) -> FilterTouch {
        let table = links.last().copied().unwrap_or(source).table;
        Self::watch(name, table, vec![Dependency::through(source, links)])
    }

    pub fn aggregate(
        name: &'static str,
        source: ColumnId,
        owner: ColumnId,
        table: &'static str,
    ) -> FilterTouch {
        Self::watch(name, table, vec![Dependency::aggregate(source, owner)])
    }

    pub fn watch(name: &'static str, table: &'static str, inputs: Vec<Dependency>) -> FilterTouch {
        Self::derived(name, table, inputs, Vec::new())
    }

    pub fn derived(
        name: &'static str,
        table: &'static str,
        inputs: Vec<Dependency>,
        outputs: Vec<ColumnId>,
    ) -> FilterTouch {
        Self {
            inputs,
            outputs,
            sum: None,
        }
        .filter_touch(name, table)
    }

    pub fn sum(
        name: &'static str,
        value: ColumnId,
        owner: ColumnId,
        predicate: Option<ColumnId>,
        output: ColumnId,
    ) -> FilterTouch {
        Self::reduction(name, Some(value), owner, predicate, output)
    }

    pub fn count(
        name: &'static str,
        owner: ColumnId,
        predicate: Option<ColumnId>,
        output: ColumnId,
    ) -> FilterTouch {
        Self::reduction(name, None, owner, predicate, output)
    }

    fn reduction(
        name: &'static str,
        value: Option<ColumnId>,
        owner: ColumnId,
        predicate: Option<ColumnId>,
        output: ColumnId,
    ) -> FilterTouch {
        let inputs = std::iter::once(owner)
            .chain(value)
            .chain(predicate)
            .map(|column| Dependency::aggregate(column, owner))
            .collect();
        Self {
            inputs,
            outputs: vec![output],
            sum: Some(sum::Sum {
                owner,
                value,
                predicate,
                output,
            }),
        }
        .filter_touch(name, output.table)
    }

    fn layout(&self, input: &Dependency, filter: &FilterTouch, world: &World) -> Vec<ColumnId> {
        let owner = input
            .owner
            .filter(|_| !self.sum.as_ref().is_some_and(|sum| sum.worthwhile(world)));
        input
            .links
            .iter()
            .enumerate()
            .filter_map(|(step, &link)| {
                let watched = self.inputs.iter().any(|other| {
                    other.source == link
                        && other.owner.is_none()
                        && other.links == input.links[step + 1..]
                });
                (!watched).then_some(link)
            })
            .chain(owner)
            .chain(self.outputs.iter().copied())
            .chain([
                ColumnId {
                    table: filter.table,
                    name: "",
                },
                ColumnId {
                    table: input.source.table,
                    name: "",
                },
            ])
            .collect()
    }

    fn filter_touch(self, name: &'static str, table: &'static str) -> FilterTouch {
        FilterTouch {
            name,
            table,
            reads: self
                .inputs
                .iter()
                .flat_map(|input| {
                    std::iter::once(input.source)
                        .chain(input.owner)
                        .chain(input.links.iter().copied())
                })
                .map(|column| Touch {
                    column,
                    reach: Reach::Any,
                })
                .collect(),
            plan: std::sync::Arc::new(FilterPlan::Changed(self)),
        }
    }

    pub(crate) fn replaced_index(&self, configs: &[BoundArgument]) -> Option<IndexId> {
        let sum = self.sum.as_ref()?;
        let key = bad_econ_compute::system::ArgumentKey::of::<Words>(sum::TOTALS);
        configs
            .iter()
            .any(|input| input.key() == &key)
            .then_some(IndexId {
                column: sum.owner,
                domain: Domain::Rows(sum.output.table),
            })
    }

    pub(crate) fn idle(&self, filter: &FilterTouch, world: &World) -> bool {
        self.inputs
            .iter()
            .all(|input| input.idle(filter, world, &self.layout(input, filter, world)))
    }

    pub(crate) fn observed(&self, filter: &FilterTouch, world: &World) {
        if let Some(sum) = &self.sum {
            sum.observe(filter, world);
        }
        if !self.outputs.is_empty() {
            for input in &self.inputs {
                let log = input.log(filter, world);
                *log.layout.lock().expect("derived layout") =
                    Revisions::of(world, &self.layout(input, filter, world));
            }
        }
    }

    pub(crate) fn description(&self, world: &World) -> String {
        let mode = match self.outputs.is_empty() {
            true => "explicit",
            false => "inferred",
        };
        let paths = self
            .inputs
            .iter()
            .map(|input| {
                let route = match (input.owner, input.links.len()) {
                    (Some(_), _) => "group",
                    (None, 0) => "local",
                    _ => "linked",
                };
                format!("{route} {}", input.source)
            })
            .collect::<Vec<_>>()
            .join(", ");
        let strategy = match &self.sum {
            Some(sum) if sum.value.is_none() && sum.worthwhile(world) => {
                ", update counts by difference"
            }
            Some(sum) if sum.worthwhile(world) => ", update totals by difference",
            _ => "",
        };
        format!("{mode} changes from {paths}{strategy}")
    }

    pub(crate) fn prepare(
        &self,
        filter: &FilterTouch,
        binding: &str,
        world: &World,
        span: u32,
        tiling: Tiling,
        configs: &mut Vec<BoundArgument>,
    ) -> Tiling {
        let mut lists = Vec::new();
        let mut ready = true;
        for input in &self.inputs {
            let log = input.log(filter, world);
            let layout = self.layout(input, filter, world);
            let mut observed = log.layout.lock().expect("watch layout");
            let stable = observed.matches(world, &layout);
            let mut last = log.last.lock().expect("watch source");
            if stable && !last.matches(world, &[input.source]) {
                lists.push(input);
            }
            if !stable {
                *observed = Revisions::of(world, &layout);
                ready = false;
            }
            *last = Revisions::of(world, &[input.source]);
        }
        let subject = Subject::Rule(filter.name);
        match ready && !lists.is_empty() {
            false => {
                record(
                    world,
                    subject,
                    Action::Rebuild,
                    || {
                        if ready {
                            "no usable journal".into()
                        } else {
                            "opening or invalidated layout".into()
                        }
                    },
                    world.table(filter.table).rows,
                    Work::All,
                );
                if let Some(sum) = &self.sum {
                    sum.reset(filter, world);
                }
                for input in &self.inputs {
                    let log = input.log(filter, world);
                    if let Some(words) = log.words.get() {
                        log.clear(world, words);
                    }
                }
                tiling
            }
            true => {
                let cache = self
                    .sum
                    .as_ref()
                    .and_then(|sum| sum.bind(filter, world, configs));
                let rows = world.table(filter.table).rows;
                let population = match (self.outputs.is_empty(), span, cache.is_some()) {
                    (true, _, _) | (_, 1, false) => 0,
                    _ => rows as u32,
                };
                let destinations = match lists.as_slice() {
                    [path]
                        if path.owner.is_none()
                            && path.links.is_empty()
                            && self.outputs.iter().filter(|c| !c.name.is_empty()).count() == 1 =>
                    {
                        Destinations::Local
                    }
                    [path] if path.owner.is_none() => Destinations::Unique,
                    _ => Destinations::Overlapping,
                };
                let active = Active::new(world, rows, span, population, destinations);
                record(
                    world,
                    subject,
                    match cache {
                        Some(_) => Action::Difference,
                        None => Action::Refresh,
                    },
                    || {
                        lists
                            .iter()
                            .map(|input| input.source.to_string())
                            .collect::<Vec<_>>()
                            .join(", ")
                    },
                    rows,
                    Work::Rows {
                        counts: &active.counts.words,
                        dense_at: match active.dense_at {
                            0 => usize::MAX,
                            n => n as usize,
                        },
                    },
                );
                for input in lists {
                    let updates = self
                        .sum
                        .as_ref()
                        .zip(cache.as_ref())
                        .map(|(sum, cache)| sum.contributions(world, cache));
                    input.propagate(filter, world, &active, updates);
                }
                configs.push(BoundArgument::new::<ActiveInput>(
                    binding,
                    ActiveInputLaunch {
                        rows: active.rows.buffer_arg(),
                        counts: active.counts.words.buffer_arg(),
                        count_word: 0,
                        dense_at: active.dense_at,
                        population,
                    },
                ));
                tiling.indirect(&active.counts.words, Counts::dispatch_word(0))
            }
        }
    }
}

impl Dependency {
    pub fn through(source: ColumnId, links: Vec<ColumnId>) -> Self {
        Self {
            source,
            links,
            owner: None,
        }
    }

    pub fn aggregate(source: ColumnId, owner: ColumnId) -> Self {
        Self {
            source,
            links: Vec::new(),
            owner: Some(owner),
        }
    }

    fn log(&self, filter: &FilterTouch, world: &World) -> std::sync::Arc<Log> {
        let id = Journal {
            column: self.source,
            watcher: filter.name,
        };
        world.table(self.source.table).derived.journal(id, world)
    }

    fn idle(&self, filter: &FilterTouch, world: &World, layout: &[ColumnId]) -> bool {
        let log = self.log(filter, world);
        let stable = log
            .layout
            .lock()
            .expect("watch layout")
            .matches(world, layout);
        stable
            && log
                .last
                .lock()
                .expect("watch source")
                .matches(world, &[self.source])
    }

    fn propagate(
        &self,
        filter: &FilterTouch,
        world: &World,
        destination: &Active,
        mut updates: Option<sum::ContributionsLaunch>,
    ) {
        let log = self.log(filter, world);
        let entries = log.words(world);
        let mut domain = self.source.table;
        let mut previous: Option<Active> = None;
        let steps = self.links.len().max(1);
        for depth in 0..steps {
            let rows = world.table(domain).rows;
            let index = self.links.get(depth).map(|&column| {
                let index = world.index(IndexId {
                    column,
                    domain: Domain::Rows(domain),
                });
                domain = column.table;
                index
            });
            let next = (depth + 1 < steps).then(|| {
                Active::new(
                    world,
                    world.table(domain).rows,
                    log.span,
                    0,
                    Destinations::Unique,
                )
            });
            let dispatches = previous
                .as_ref()
                .map_or(entries, |prior| &prior.counts.words);
            let source = previous.as_ref().map_or(entries, |prior| &prior.rows);
            dispatch(
                &world.device,
                propagate,
                Tiling::whole(rows, log.span).indirect(dispatches, Counts::dispatch_word(0)),
                PropagationLaunch {
                    owners: match self.owner {
                        Some(link) => {
                            let table = world.table(link.table);
                            ComptimeOptionArgs::Some(OwnersLaunch {
                                contributions: match updates.take() {
                                    Some(input) => ComptimeOptionArgs::Some(input),
                                    None => ComptimeOptionArgs::None,
                                },
                                table: table.buffer.buffer_arg(),
                                first: table.strip(link, 0).start as u32,
                                rows: world.table(filter.table).rows as u32,
                            })
                        }
                        None => ComptimeOptionArgs::None,
                    },
                    source: source.buffer_arg(),
                    output: next.as_ref().unwrap_or(destination).launch(),
                    links: match &index {
                        Some(index) => ComptimeOptionArgs::Some(index.input()),
                        None => ComptimeOptionArgs::None,
                    },
                    previous: match &previous {
                        Some(prior) => ComptimeOptionArgs::Some(prior.counts.words.buffer_arg()),
                        None => ComptimeOptionArgs::None,
                    },
                    rows: rows as u32,
                },
            );
            previous = next;
        }
        world.device.clear(&word_slice(entries, 0, 4));
    }
}
