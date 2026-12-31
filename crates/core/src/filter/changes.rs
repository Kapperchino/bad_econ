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
use std::{marker::PhantomData, sync::Mutex};

#[derive(Clone)]
pub struct Changes(Vec<Dependency>);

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
fn allocate(words: &AtomicWords, count: u32, span: u32) -> u32 {
    let start = words[0].fetch_add(count);
    let groups = ceildiv(start + count, span);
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
        let entries = &self.entries;
        if row < entries.rows {
            let previous = entries.words[(row + 4) as usize].fetch_or(1u32);
            if previous == 0 {
                let at = allocate(&entries.words, 1u32, entries.span);
                entries.words[(at + entries.rows + 4) as usize].store(row);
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

pub(crate) struct Log {
    pub rows: usize,
    words: Buffer,
    span: u32,
    layout: Mutex<Revisions>,
    last: Mutex<Revisions>,
}

impl Log {
    pub fn new(world: &World, rows: usize) -> Self {
        let words = world.device.empty(4 + 2 * rows);
        world.device.clear(&words);
        Self {
            rows,
            words,
            span: world.device.workgroup(),
            layout: Mutex::default(),
            last: Mutex::default(),
        }
    }

    pub fn argument(&self, id: Journal) -> BoundArgument {
        BoundArgument::new::<Entries>(
            &label(id.watcher, id.column),
            EntriesLaunch {
                words: self.words.buffer_arg(),
                span: self.span,
                rows: self.rows as u32,
            },
        )
    }
}

#[derive(CubeType, CubeLaunch)]
struct Owners {
    table: Words,
    first: u32,
    flags: AtomicWords,
    rows: u32,
}

#[derive(CubeType, CubeLaunch)]
struct Propagation {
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
                    let first = allocate(&input.counts, count, input.span);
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
                        if target < owners.rows && owners.flags[target as usize].fetch_or(1u32) == 0
                        {
                            let first = allocate(&input.counts, 1u32, input.span);
                            input.output.set(first, target);
                        }
                    }
                    ComptimeOption::None => {
                        let first = allocate(&input.counts, 1u32, input.span);
                        input.output.set(first, row);
                    }
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct Union {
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
            let at = allocate(&input.counts, 1u32, input.span);
            input.rows.set(at, row);
        }
    }
}

struct Active {
    rows: Buffer,
    counts: Counts,
}

impl Active {
    fn union(mut lists: Vec<Self>, world: &World, rows: usize, span: u32) -> Self {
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
        FilterTouch {
            name,
            table,
            reads: inputs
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
            plan: std::sync::Arc::new(FilterPlan::Changed(Self(inputs))),
        }
    }

    pub(crate) fn idle(&self, filter: &FilterTouch, world: &World) -> bool {
        self.0.iter().all(|input| input.idle(filter, world))
    }

    pub(crate) fn prepare(
        &self,
        filter: &FilterTouch,
        world: &World,
        span: u32,
        tiling: Tiling,
        configs: &mut Vec<BoundArgument>,
    ) -> Tiling {
        let mut lists = Vec::new();
        let mut ready = true;
        for input in &self.0 {
            let log = input.log(filter, world);
            let layout = input.layout(filter);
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
                for input in &self.0 {
                    world.device.clear(&input.log(filter, world).words);
                }
                tiling
            }
            true => {
                let lists = lists
                    .into_iter()
                    .map(|input| input.propagate(filter, world, span))
                    .collect();
                let active = Active::union(lists, world, world.table(filter.table).rows, span);
                configs.push(BoundArgument::new::<ActiveInput>(
                    filter.name,
                    ActiveInputLaunch {
                        rows: active.rows.buffer_arg(),
                        counts: active.counts.words.buffer_arg(),
                        count_word: 0,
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

    fn layout(&self, filter: &FilterTouch) -> Vec<ColumnId> {
        self.links
            .iter()
            .copied()
            .chain(self.owner)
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

    pub(crate) fn idle(&self, filter: &FilterTouch, world: &World) -> bool {
        let log = self.log(filter, world);
        let stable = log
            .layout
            .lock()
            .expect("watch layout")
            .matches(world, &self.layout(filter));
        stable
            && log
                .last
                .lock()
                .expect("watch source")
                .matches(world, &[self.source])
    }

    fn propagate(&self, filter: &FilterTouch, world: &World, span: u32) -> Active {
        let target = world.table(filter.table);
        let device = &world.device;
        let log = self.log(filter, world);
        let mut source = log.words.clone();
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
            let dispatches = previous.as_ref().map_or(&log.words, |prior| &prior.words);
            dispatch(
                device,
                propagate,
                Tiling::whole(rows, log.span).indirect(dispatches, Counts::dispatch_word(0)),
                PropagationLaunch {
                    owners: match (self.owner, &flags) {
                        (Some(link), Some(flags)) => {
                            let table = world.table(link.table);
                            ComptimeOptionArgs::Some(OwnersLaunch {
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
        device.clear(&word_slice(&log.words, 0, 4));
        Active {
            rows: source,
            counts,
        }
    }
}
