use crate::{
    Buffer, system,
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

struct Tree {
    start: u32,
    data: Buffer,
}

pub struct Network<From, To, Cost> {
    columns: PhantomData<(From, To, Cost)>,
    nodes: u32,
    capacity: usize,
    trees: VecDeque<Tree>,
    revisions: Revisions,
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
                    if distance >= first && distance < self.paths.get(2 * to) {
                        let next = select(from == self.origin, to, self.paths.get(2 * from + 1));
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
            revisions: Revisions::default(),
        })
    }

    fn build(&self, world: &World, start: u32) -> Result<Tree> {
        let table = world.table(From::ID.table);
        let offset = |column| table.strip(column, 0).start as u32;
        let words = 2 * self.nodes as usize;
        let data = world.device.empty(words + 1);
        dispatch(
            &world.device,
            search_network,
            Tiling::items(1),
            SearchLaunch {
                edges: table.buffer.buffer_arg(),
                paths: data.buffer_arg(),
                origin: start,
                nodes: self.nodes,
                rows: table.rows as u32,
                from: offset(From::ID),
                to: offset(To::ID),
                cost: offset(Cost::ID),
            },
        );
        let invalid = world.device.read_range(&data, words, 1)?[0];
        (invalid == 0)
            .then_some(Tree { start, data })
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

    pub fn route(&mut self, world: &World, start: u32, end: u32) -> Result<Option<Path>> {
        (start.max(end) < self.nodes)
            .then_some(())
            .context("route endpoint outside the network")?;
        let columns = [From::ID, To::ID, Cost::ID];
        if !self.revisions.matches(world, &columns) {
            self.trees.clear();
            self.revisions = Revisions::of(world, &columns);
        }
        let tree = match self.trees.iter().position(|tree| tree.start == start) {
            Some(at) => self.trees.remove(at).expect("cached origin"),
            None => {
                self.trees.truncate(self.capacity - 1);
                self.build(world, start)?
            }
        };
        let words = world.device.read_range(&tree.data, 2 * end as usize, 2)?;
        self.trees.push_front(tree);
        Ok((words[0] != u32::MAX).then_some(Path {
            distance: words[0],
            next: words[1],
        }))
    }
}
