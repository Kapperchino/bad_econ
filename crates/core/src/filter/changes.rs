mod sum;
use super::{ActiveInput, ActiveInputLaunch, FilterPlan};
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

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub struct Entries {
    words: AtomicWords,
    span: u32,
    rows: u32,
}

#[cube]
fn allocate(words: &AtomicWords, count: u32, span: u32, population: u32) -> u32 {
    let start = words[0].fetch_add(count);
    let end = start + count;
    let dense = population > 0 && end >= population - population / 4;
    let groups = ceildiv(select(dense, population, end), span);
    words[1].fetch_max(min(groups, comptime!(DISPATCH_GROUPS)));
    words[2].fetch_max(ceildiv(groups, comptime!(DISPATCH_GROUPS)));
    words[3].fetch_max(1u32);
    start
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
    fn mark(&self, row: u32) {
        if row < self.rows {
            let previous = self.words[(row + 4) as usize].fetch_or(1u32);
            if previous == 0 {
                let at = allocate(&self.words, 1u32, self.span, 0u32);
                self.words[(at + self.rows + 4) as usize].store(row);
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
            span: world.device.workgroup(),
            layout: Mutex::default(),
            last: Mutex::default(),
            totals: Mutex::default(),
        }
    }

    fn words(&self, world: &World) -> &Buffer {
        self.words.get_or_init(|| {
            let words = world.device.empty(4 + 2 * self.rows);
            world.device.clear(&words);
            words
        })
    }

    fn entries(&self, world: &World) -> EntriesLaunch {
        EntriesLaunch {
            words: self.words(world).buffer_arg(),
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
    flags: AtomicWords,
    rows: u32,
}

#[derive(CubeType, CubeLaunch)]
struct Propagation {
    population: u32,
    owners: ComptimeOption<Owners>,
    source: Words,
    output: Words,
    counts: AtomicWords,
    links: ComptimeOption<IndexInput>,
    previous: ComptimeOption<Words>,
    rows: u32,
    span: u32,
}

#[system(threads)]
fn propagate(input: Config<Propagation>, members: Members) {
    let mut input = input.value;
    let at = members.item;
    #[comptime]
    let count = match &input.previous {
        ComptimeOption::Some(previous) => previous.get(0),
        ComptimeOption::None => input.source.get(0),
    };
    if at < count {
        #[comptime]
        let row = match &input.previous {
            ComptimeOption::Some(_) => input.source.get(at),
            ComptimeOption::None => {
                let row = input.source.get(4 + input.rows + at);
                input.source.set(4 + row, 0);
                row
            }
        };
        #[comptime]
        match &input.links {
            ComptimeOption::Some(index) => {
                let count = index.held(row);
                if count > 0 {
                    let first = allocate(&input.counts, count, input.span, input.population);
                    for item in 0u32..count {
                        input
                            .output
                            .set(first + item, index.row(index.first(row) + item));
                    }
                }
            }
            ComptimeOption::None =>
            {
                #[comptime]
                match &input.owners {
                    ComptimeOption::Some(owners) => {
                        let target = owners.table.get(owners.first + row);
                        if target < owners.rows {
                            #[comptime]
                            match &owners.contributions {
                                ComptimeOption::Some(sum) => sum.update(&owners.table, row, target),
                                ComptimeOption::None => (),
                            }
                            if owners.flags[target as usize].fetch_or(1u32) == 0 {
                                let first =
                                    allocate(&input.counts, 1u32, input.span, input.population);
                                input.output.set(first, target);
                            }
                        }
                    }
                    ComptimeOption::None => {
                        let first = allocate(&input.counts, 1u32, input.span, input.population);
                        input.output.set(first, row);
                    }
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct Union {
    population: u32,
    source: Words,
    count: Words,
    flags: AtomicWords,
    rows: Words,
    counts: AtomicWords,
    span: u32,
}

#[system(threads)]
fn merge(input: Config<Union>, members: Members) {
    let mut input = input.value;
    if members.item < input.count.get(0) {
        let row = input.source.get(members.item);
        if input.flags[row as usize].fetch_or(1u32) == 0 {
            let at = allocate(&input.counts, 1u32, input.span, input.population);
            input.rows.set(at, row);
        }
    }
}

struct Active {
    rows: Buffer,
    counts: Counts,
}

impl Active {
    fn union(mut lists: Vec<Self>, world: &World, rows: usize, span: u32, population: u32) -> Self {
        match lists.len() {
            1 => lists.pop().expect("one changed set"),
            _ => {
                let device = &world.device;
                let flags = device.empty(rows.max(1));
                device.clear(&flags);
                let output = device.empty(rows.max(1).next_multiple_of(span as usize));
                let counts = Counts::new(device, 1);
                for input in lists {
                    dispatch(
                        device,
                        merge,
                        Tiling::whole(rows, span)
                            .indirect(&input.counts.words, Counts::dispatch_word(0)),
                        UnionLaunch {
                            population,
                            source: input.rows.buffer_arg(),
                            count: input.counts.words.buffer_arg(),
                            flags: flags.buffer_arg(),
                            rows: output.buffer_arg(),
                            counts: counts.words.buffer_arg(),
                            span,
                        },
                    );
                }
                Self {
                    rows: output,
                    counts,
                }
            }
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
        let inputs = std::iter::once(value)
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

    pub(crate) fn idle(&self, filter: &FilterTouch, world: &World) -> bool {
        self.inputs
            .iter()
            .all(|input| input.idle(filter, world, &self.outputs))
    }

    pub(crate) fn observed(&self, filter: &FilterTouch, world: &World) {
        if let Some(sum) = &self.sum {
            sum.observe(filter, world);
        }
        if !self.outputs.is_empty() {
            for input in &self.inputs {
                let log = input.log(filter, world);
                *log.layout.lock().expect("derived layout") =
                    Revisions::of(world, &input.layout(filter, &self.outputs));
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
            let layout = input.layout(filter, &self.outputs);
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
        match ready && !lists.is_empty() {
            false => {
                if let Some(sum) = &self.sum {
                    sum.reset(filter, world);
                }
                for input in &self.inputs {
                    if let Some(words) = input.log(filter, world).words.get() {
                        world.device.clear(words);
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
                let population = match self.outputs.is_empty() {
                    true => 0,
                    false => rows as u32,
                };
                let single = match lists.len() {
                    1 => population,
                    _ => 0,
                };
                let lists = lists
                    .into_iter()
                    .map(|input| {
                        let updates = self
                            .sum
                            .as_ref()
                            .zip(cache.as_ref())
                            .map(|(sum, cache)| sum.contributions(world, cache));
                        input.propagate(filter, world, span, single, updates)
                    })
                    .collect();
                let active = Active::union(lists, world, rows, span, population);
                configs.push(BoundArgument::new::<ActiveInput>(
                    binding,
                    ActiveInputLaunch {
                        rows: active.rows.buffer_arg(),
                        counts: active.counts.words.buffer_arg(),
                        count_word: 0,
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

    fn layout(&self, filter: &FilterTouch, outputs: &[ColumnId]) -> Vec<ColumnId> {
        self.links
            .iter()
            .copied()
            .chain(self.owner)
            .chain(outputs.iter().copied())
            .chain([
                ColumnId {
                    table: filter.table,
                    name: "",
                },
                ColumnId {
                    table: self.source.table,
                    name: "",
                },
            ])
            .collect()
    }

    fn idle(&self, filter: &FilterTouch, world: &World, outputs: &[ColumnId]) -> bool {
        let log = self.log(filter, world);
        let stable = log
            .layout
            .lock()
            .expect("watch layout")
            .matches(world, &self.layout(filter, outputs));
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
        span: u32,
        population: u32,
        mut updates: Option<sum::ContributionsLaunch>,
    ) -> Active {
        let target = world.table(filter.table);
        let device = &world.device;
        let log = self.log(filter, world);
        let entries = log.words(world);
        let mut source = entries.clone();
        let mut domain = self.source.table;
        let mut previous: Option<Counts> = None;
        let steps = self.links.len().max(1);
        for depth in 0..steps {
            let link = self.links.get(depth).copied();
            let index = link.map(|column| {
                world.index(IndexId {
                    column,
                    domain: Domain::Rows(domain),
                })
            });
            let rows = world.table(domain).rows;
            if let Some(column) = link {
                domain = column.table;
            }
            let width = match depth + 1 == steps {
                true => span,
                false => log.span,
            };
            let flags = self.owner.map(|_| {
                domain = filter.table;
                let flags = device.empty(target.rows.max(1));
                device.clear(&flags);
                flags
            });
            let counts = Counts::new(device, 1);
            let output = device.empty(
                world
                    .table(domain)
                    .rows
                    .max(1)
                    .next_multiple_of(width as usize),
            );
            let dispatches = previous.as_ref().map_or(entries, |prior| &prior.words);
            dispatch(
                device,
                propagate,
                Tiling::whole(rows, log.span).indirect(dispatches, Counts::dispatch_word(0)),
                PropagationLaunch {
                    population: if depth + 1 == steps { population } else { 0 },
                    owners: match (self.owner, &flags) {
                        (Some(link), Some(flags)) => {
                            let table = world.table(link.table);
                            ComptimeOptionArgs::Some(OwnersLaunch {
                                contributions: match updates.take() {
                                    Some(input) => ComptimeOptionArgs::Some(input),
                                    None => ComptimeOptionArgs::None,
                                },
                                table: table.buffer.buffer_arg(),
                                first: table.strip(link, 0).start as u32,
                                flags: flags.buffer_arg(),
                                rows: target.rows as u32,
                            })
                        }
                        _ => ComptimeOptionArgs::None,
                    },
                    source: source.buffer_arg(),
                    output: output.buffer_arg(),
                    counts: counts.words.buffer_arg(),
                    links: match &index {
                        Some(index) => ComptimeOptionArgs::Some(index.input()),
                        None => ComptimeOptionArgs::None,
                    },
                    previous: match &previous {
                        Some(prior) => ComptimeOptionArgs::Some(prior.words.buffer_arg()),
                        None => ComptimeOptionArgs::None,
                    },
                    rows: rows as u32,
                    span: width,
                },
            );
            source = output;
            previous = Some(counts);
        }
        let counts = previous.expect("at least one propagation step");
        device.clear(&word_slice(entries, 0, 4));
        Active {
            rows: source,
            counts,
        }
    }
}
