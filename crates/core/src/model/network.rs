mod resident;
use crate::{
    Buffer,
    gift::AtomicWords,
    system,
    table::ColumnMarker,
    world::{Revisions, World},
};
use anyhow::{Context, Result};
use bad_econ_compute::{
    storage::tiles::Words,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use cubecl::prelude::*;
use std::{collections::VecDeque, marker::PhantomData};

#[derive(Debug, PartialEq, Eq)]
pub struct Path {
    pub next: u32,
    pub distance: u32,
}

impl Path {
    fn read(pair: &[u32]) -> Option<Self> {
        (pair[0] != u32::MAX).then_some(Self {
            distance: pair[0],
            next: pair[1],
        })
    }
}

#[derive(CubeType, CubeLaunch)]
struct Destinations {
    tree: Words,
    ends: Words,
    results: Words,
    count: u32,
}

#[system(threads)]
fn gather_routes(input: Config<Destinations>, members: Members) {
    let mut input = input.value;
    let at = members.item;
    if at < input.count {
        let end = input.ends.get(at);
        input.results.set(2 * at, input.tree.get(2 * end));
        input.results.set(2 * at + 1, input.tree.get(2 * end + 1));
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Current,
    Repair,
}

struct Tree {
    state: State,
    start: u32,
    data: Buffer,
}

pub struct Network<From, To, Cost> {
    columns: PhantomData<(From, To, Cost)>,
    nodes: u32,
    capacity: usize,
    trees: VecDeque<Tree>,
    endpoints: Revisions,
    costs: Revisions,
    previous: Option<Buffer>,
}

#[derive(CubeType, CubeLaunch)]
struct Search {
    edges: Words,
    paths: Words,
    origin: u32,
    nodes: u32,
    rows: u32,
    from: u32,
    to: u32,
    cost: u32,
}

#[cube]
impl Search {
    fn build(&mut self) {
        for node in 0u32..self.nodes {
            self.paths.set(2 * node, u32::MAX);
            self.paths.set(2 * node + 1, u32::MAX);
        }
        self.paths.set(2 * self.origin, 0u32);
        self.paths.set(2 * self.origin + 1, self.origin);
        let mut changed = true;
        let mut rounds = 0u32;
        let mut invalid = 0u32;
        while changed && rounds < self.nodes {
            changed = false;
            rounds += 1;
            for edge in 0u32..self.rows {
                let from = self.edges.get(self.from + edge);
                let to = self.edges.get(self.to + edge);
                if from < self.nodes && to < self.nodes {
                    let first = self.paths.get(2 * from);
                    let distance = first + self.edges.get(self.cost + edge);
                    let next = select(from == self.origin, to, self.paths.get(2 * from + 1));
                    let old = self.paths.get(2 * to);
                    let improves =
                        distance < old || (distance == old && next < self.paths.get(2 * to + 1));
                    if from != to
                        && to != self.origin
                        && distance >= first
                        && distance < u32::MAX
                        && improves
                    {
                        self.paths.set(2 * to, distance);
                        self.paths.set(2 * to + 1, next);
                        changed = true;
                    }
                } else {
                    invalid = edge + 1;
                }
            }
        }
        self.paths.set(2 * self.nodes, invalid);
    }
}

#[system(threads)]
fn search_network(input: Config<Search>, members: Members) {
    let mut search = input.value;
    if members.item == 0 {
        search.build();
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Pass {
    Initialize,
    Repair,
    Distance,
    Hop,
}

#[derive(CubeType, CubeLaunch)]
struct Relax {
    edges: Words,
    paths: AtomicWords,
    status: AtomicWords,
    origin: u32,
    nodes: u32,
    rows: u32,
    from: u32,
    to: u32,
    cost: u32,
    round: u32,
    #[cube(comptime)]
    pass: Pass,
}

#[system(threads)]
fn relax(input: Config<Relax>, members: Members) {
    let net = input.value;
    let i = members.item;
    match comptime!(net.pass) {
        Pass::Initialize | Pass::Repair => {
            if i < net.nodes {
                #[comptime]
                if comptime!(net.pass == Pass::Initialize) {
                    net.paths[(2 * i) as usize].store(select(i == net.origin, 0u32, u32::MAX));
                }
                net.paths[(2 * i + 1) as usize].store(select(i == net.origin, i, u32::MAX));
            }
        }
        Pass::Distance | Pass::Hop => {
            if i < net.rows {
                let from = net.edges.get(net.from + i);
                let to = net.edges.get(net.to + i);
                if from >= net.nodes || to >= net.nodes {
                    net.status[0].fetch_max(i + 1);
                } else if to != net.origin && from != to {
                    let first = net.paths[(2 * from) as usize].load();
                    let distance = first + net.edges.get(net.cost + i);
                    if distance >= first && distance < u32::MAX {
                        let mut improved = false;
                        #[comptime]
                        if comptime!(net.pass == Pass::Distance) {
                            let old = net.paths[(2 * to) as usize].fetch_min(distance);
                            improved = distance < old;
                        } else if distance == net.paths[(2 * to) as usize].load() {
                            let hop = select(
                                from == net.origin,
                                to,
                                net.paths[(2 * from + 1) as usize].load(),
                            );
                            let old = net.paths[(2 * to + 1) as usize].fetch_min(hop);
                            improved = hop < old;
                        }
                        if improved {
                            net.status[1].fetch_max(net.round);
                        }
                    }
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct Update {
    edges: Words,
    previous: Words,
    changes: AtomicWords,
    rows: u32,
    cost: u32,
}

#[system(threads)]
fn compare_costs(input: Config<Update>, members: Members) {
    let prices = input.value;
    let i = members.item;
    if i < prices.rows {
        let old = prices.previous.get(i);
        let cost = prices.edges.get(prices.cost + i);
        if old != cost {
            prices.changes[0].fetch_max(select(cost < old, 1u32, 2u32));
        }
    }
}

impl<From, To, Cost> Network<From, To, Cost>
where
    From: ColumnMarker<Value = u32>,
    To: ColumnMarker<Value = u32, Table = From::Table>,
    Cost: ColumnMarker<Value = u32, Table = From::Table>,
{
    pub fn new(nodes: u32) -> Result<Self> {
        let words = nodes
            .checked_mul(2)
            .filter(|&words| words > 0)
            .context("a network needs between 1 and 2147483647 nodes")?;
        let capacity = ((16 << 20) / (words as usize + 1)).clamp(1, nodes as usize);
        Ok(Self {
            columns: PhantomData,
            nodes,
            capacity,
            trees: VecDeque::new(),
            endpoints: Revisions::default(),
            costs: Revisions::default(),
            previous: None,
        })
    }

    fn refresh(&mut self, world: &World) -> Result<()> {
        use bad_econ_compute::gpu::tensor::{copy_contiguous, word_slice};
        let endpoints = [From::ID, To::ID];
        let costs = [Cost::ID];
        let table = world.table(From::ID.table);
        let rows = table.rows;
        let same = self.endpoints.matches(world, &endpoints);
        if !same || !self.costs.matches(world, &costs) {
            let start = table.strip(Cost::ID, 0).start;
            let device = &world.device;
            let change = match &self.previous {
                Some(previous) if same && rows > 0 => {
                    let changes = device.tensor(&[0]);
                    dispatch(
                        device,
                        compare_costs,
                        Tiling::items(rows),
                        UpdateLaunch {
                            edges: table.buffer.buffer_arg(),
                            previous: previous.buffer_arg(),
                            changes: changes.buffer_arg(),
                            rows: rows as u32,
                            cost: start as u32,
                        },
                    );
                    device.read_range(&changes, 0, 1)?[0]
                }
                _ => 2,
            };
            match change {
                0 => (),
                1 => self
                    .trees
                    .iter_mut()
                    .for_each(|tree| tree.state = State::Repair),
                _ => self.trees.clear(),
            }
            if rows > 0 && self.parallel(rows) {
                let snapshot = device.empty(rows);
                copy_contiguous(device, &word_slice(&table.buffer, start, rows), &snapshot);
                self.previous = Some(snapshot);
            } else {
                self.previous = None;
            }
            self.endpoints = Revisions::of(world, &endpoints);
            self.costs = Revisions::of(world, &costs);
        }
        Ok(())
    }

    fn parallel(&self, rows: usize) -> bool {
        rows >= 128 || self.nodes >= 512
    }

    fn solve(&self, world: &World, start: u32, previous: Option<Tree>) -> Result<Tree> {
        let table = world.table(From::ID.table);
        let offset = |column| table.strip(column, 0).start as u32;
        let device = &world.device;
        let status = device.tensor(&[0, 0]);
        let initial = match previous {
            Some(_) => Pass::Repair,
            None => Pass::Initialize,
        };
        let data = previous.map_or_else(|| device.empty(2 * self.nodes as usize), |tree| tree.data);
        let launch = |pass, round, rows| {
            dispatch(
                device,
                relax,
                Tiling::items(rows),
                RelaxLaunch {
                    edges: table.buffer.buffer_arg(),
                    paths: data.buffer_arg(),
                    status: status.buffer_arg(),
                    origin: start,
                    nodes: self.nodes,
                    rows: table.rows as u32,
                    from: offset(From::ID),
                    to: offset(To::ID),
                    cost: offset(Cost::ID),
                    round,
                    pass,
                },
            );
        };
        launch(initial, 0, self.nodes as usize);
        for pass in [Pass::Distance, Pass::Hop] {
            let mut round = 0;
            let mut active = table.rows > 0;
            device.clear(&status);
            while active && round < self.nodes {
                let end = (round + 8).min(self.nodes);
                for step in round + 1..=end {
                    launch(pass, step, table.rows);
                }
                round = end;
                let report = device.read_range(&status, 0, 2)?;
                (report[0] == 0).then_some(()).with_context(|| {
                    format!(
                        "edge {} has an endpoint outside the network",
                        report[0].saturating_sub(1)
                    )
                })?;
                active = report[1] == round;
            }
        }
        Ok(Tree {
            state: State::Current,
            start,
            data,
        })
    }

    fn build(&self, world: &World, start: u32) -> Result<Tree> {
        let table = world.table(From::ID.table);
        let offset = |column| table.strip(column, 0).start as u32;
        let words = 2 * self.nodes as usize;
        let data = world.device.empty(words + 1);
        let launch = SearchLaunch {
            edges: table.buffer.buffer_arg(),
            paths: data.buffer_arg(),
            origin: start,
            nodes: self.nodes,
            rows: table.rows as u32,
            from: offset(From::ID),
            to: offset(To::ID),
            cost: offset(Cost::ID),
        };
        match resident::fits(world, self.nodes, table.rows) {
            true => dispatch(
                &world.device,
                resident::explore,
                Tiling::items(world.device.workgroup() as usize),
                launch,
            ),
            false => dispatch(&world.device, search_network, Tiling::items(1), launch),
        }
        let invalid = world.device.read_range(&data, words, 1)?[0];
        (invalid == 0)
            .then_some(Tree {
                state: State::Current,
                start,
                data,
            })
            .with_context(|| {
                format!(
                    "edge {} has an endpoint outside the network",
                    invalid.saturating_sub(1)
                )
            })
    }

    pub fn cached_origins(&self) -> usize {
        self.trees.len()
    }

    fn tree(&mut self, world: &World, start: u32) -> Result<Buffer> {
        self.refresh(world)?;
        let cached = self
            .trees
            .iter()
            .position(|tree| tree.start == start)
            .and_then(|at| self.trees.remove(at));
        self.trees.truncate(self.capacity - 1);
        let tree = match cached {
            Some(tree) if tree.state == State::Current => tree,
            None if resident::fits(world, self.nodes, world.table(From::ID.table).rows) => {
                self.build(world, start)?
            }
            previous if self.parallel(world.table(From::ID.table).rows) => {
                self.solve(world, start, previous)?
            }
            _ => self.build(world, start)?,
        };
        let data = tree.data.clone();
        self.trees.push_front(tree);
        Ok(data)
    }

    pub fn route(&mut self, world: &World, start: u32, end: u32) -> Result<Option<Path>> {
        (start.max(end) < self.nodes)
            .then_some(())
            .context("route endpoint outside the network")?;
        let tree = self.tree(world, start)?;
        let words = world.device.read_range(&tree, 2 * end as usize, 2)?;
        Ok(Path::read(&words))
    }

    pub fn routes(&mut self, world: &World, start: u32, ends: &[u32]) -> Result<Vec<Option<Path>>> {
        (start < self.nodes && ends.iter().all(|&end| end < self.nodes))
            .then_some(())
            .context("route endpoint outside the network")?;
        let device = &world.device;
        let limit = device
            .memory_budget
            .bytes()
            .min(device.client.properties().memory.max_page_size);
        match ends {
            [] => Ok(Vec::new()),
            [end] => Ok(vec![self.route(world, start, *end)?]),
            _ => {
                let tree = self.tree(world, start)?;
                let batch = (limit / 8).min(u64::from(u32::MAX / 2)).max(1) as usize;
                let mut paths = Vec::with_capacity(ends.len());
                for chunk in ends.chunks(batch) {
                    let results = device.empty(2 * chunk.len());
                    let destinations = device.tensor(chunk);
                    dispatch(
                        device,
                        gather_routes,
                        Tiling::items(chunk.len()),
                        DestinationsLaunch {
                            tree: tree.buffer_arg(),
                            ends: destinations.buffer_arg(),
                            results: results.buffer_arg(),
                            count: chunk.len() as u32,
                        },
                    );
                    let words = device.read_range(&results, 0, 2 * chunk.len())?;
                    paths.extend(words.chunks_exact(2).map(Path::read));
                }
                Ok(paths)
            }
        }
    }
}
