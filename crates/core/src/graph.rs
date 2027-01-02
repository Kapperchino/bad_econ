use crate::{
    capabilities::SIMDGROUP_WIDTH,
    parameters,
    system::{Group, LaneMode, Lanes},
    table::DirtyRows,
    world::World,
};
use bad_econ_compute::kernel::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RouteStorage {
    Local(usize),
    Table,
}

#[parameters]
pub struct SearchPlan {
    #[fixed]
    storage: RouteStorage,
}

impl SearchPlan {
    pub fn for_nodes(world: &World, nodes: usize) -> Self {
        let width = match world.lane_mode(Lanes::Search) {
            LaneMode::Plane => SIMDGROUP_WIDTH as usize,
            LaneMode::Tile(tile) => tile.width() as usize,
            LaneMode::Single | LaneMode::Shared => 1,
        };
        match nodes.div_ceil(width) {
            slots @ 1..=8 => Self {
                storage: RouteStorage::Local(slots),
            },
            _ => Self::table(),
        }
    }

    pub fn table() -> Self {
        Self {
            storage: RouteStorage::Table,
        }
    }

    pub fn storage(&self) -> RouteStorage {
        self.storage
    }
}

#[derive(KernelType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Edge {
    pub id: u32,
    pub penalty: u32,
    pub distance: u32,
    pub open: bool,
}

#[derive(KernelType, MutableValue, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Path {
    pub node: u32,
    pub penalty: u32,
    pub distance: u32,
}

#[device_fn]
impl Path {
    pub fn new(node: u32, penalty: u32, distance: u32) -> Path {
        Path {
            node,
            penalty,
            distance,
        }
    }

    fn beats(&self, penalty: u32, distance: u32) -> bool {
        self.penalty < penalty || self.penalty == penalty && self.distance < distance
    }

    fn follow(&self, edge: &Edge, target: u32, limit: u32) -> Path {
        let penalty = self.penalty + edge.penalty;
        let distance = self.distance + edge.distance;
        let reachable = edge.open
            && penalty >= self.penalty
            && distance >= self.distance
            && penalty < limit
            && distance < limit;
        Path::new(
            target,
            select(reachable, penalty, limit),
            select(reachable, distance, limit),
        )
    }

    fn across(&self, group: &Group) -> Path {
        let penalty = group.minimum(self.penalty);
        let distance = group.minimum(select(self.penalty == penalty, self.distance, u32::MAX));
        let node = group.minimum(select(
            self.penalty == penalty && self.distance == distance,
            self.node,
            u32::MAX,
        ));
        Path::new(node, penalty, distance)
    }
}

#[device_fn]
pub trait Graph: KernelType {
    fn edges(&self, from: u32, to: u32) -> u32;
    fn edge(&self, from: u32, to: u32, ordinal: u32) -> Edge;
    fn tentative(&self, node: u32) -> Path;
    fn settle(&self, node: u32);
    fn store(&self, path: &Path, predecessor: u32, visits: u32);
}

#[derive(KernelType)]
struct Frontier {
    rows: DirtyRows,
    distance: Array<u32>,
    penalty: Array<u32>,
    edges: Array<u32>,
}

#[device_fn]
impl Frontier {
    fn new(group: &Group, nodes: u32, start: u32, limit: u32, #[comptime] slots: usize) -> Self {
        let mut paths = Frontier {
            rows: DirtyRows::empty(),
            distance: Array::<u32>::new(slots),
            penalty: Array::<u32>::new(slots),
            edges: Array::<u32>::new(slots),
        };
        for node in group.split(0u32, nodes) {
            let slot = group.local_index(node) as usize;
            let initial = select(node == start, 0, limit);
            paths.distance[slot] = initial;
            paths.penalty[slot] = initial;
            paths.edges[slot] = 0u32;
        }
        paths
    }

    fn get(&self, node: u32, slot: u32) -> Path {
        Path::new(
            node,
            self.penalty[slot as usize],
            self.distance[slot as usize],
        )
    }

    fn relax(&mut self, slot: u32, edge: &Edge, proposed: &Path) {
        if proposed.beats(self.penalty[slot as usize], self.distance[slot as usize]) {
            self.distance[slot as usize] = proposed.distance;
            self.penalty[slot as usize] = proposed.penalty;
            self.edges[slot as usize] = edge.id + 1;
            self.rows.mark(slot);
        }
    }

    fn nearest(&self, group: &Group, nodes: u32, limit: u32) -> Path {
        let mut best = Path::new(nodes, limit, limit);
        let mut pending = self.rows.pending();
        while !pending.is_empty() {
            let slot = pending.take_first();
            let candidate = self.get(group.global_index(slot), slot);
            if candidate.beats(best.penalty, best.distance) {
                best = candidate;
            }
        }
        best.across(group)
    }
}

#[device_fn]
fn local<G: Graph>(
    graph: &G,
    group: &Group,
    nodes: u32,
    start: u32,
    limit: u32,
    #[comptime] slots: usize,
) {
    let mut paths = Frontier::new(group, nodes, start, limit, slots);
    let mut nearest = Path::new(start, 0, 0);
    let mut remaining = nodes;
    while remaining > 0 && nearest.node < nodes {
        remaining -= 1;
        if group.owns(nearest.node) {
            paths.rows.settle(group.local_index(nearest.node));
        }
        for target in group.split(0u32, nodes) {
            let slot = group.local_index(target);
            let count = select(
                paths.rows.settled(slot),
                0,
                graph.edges(nearest.node, target),
            );
            for at in 0..count {
                let edge = graph.edge(nearest.node, target, at);
                paths.relax(slot, &edge, &nearest.follow(&edge, target, limit));
            }
        }
        nearest = paths.nearest(group, nodes, limit);
    }
    for node in group.split(0u32, nodes) {
        let slot = group.local_index(node);
        graph.store(
            &paths.get(node, slot),
            paths.edges[slot as usize],
            u32::cast_from(paths.rows.settled(slot)),
        );
    }
}

#[device_fn]
fn table<G: Graph>(graph: &G, group: &Group, nodes: u32, start: u32, limit: u32) {
    for node in group.split(0u32, nodes) {
        let cost = select(node == start, 0, limit);
        graph.store(&Path::new(node, cost, cost), 0, 0);
    }
    let mut remaining = nodes;
    while remaining > 0 {
        let mut best = Path::new(nodes, limit, limit);
        for node in group.split(0u32, nodes) {
            let candidate = graph.tentative(node);
            if candidate.beats(best.penalty, best.distance) {
                best = candidate;
            }
        }
        let nearest = best.across(group);
        remaining = select(nearest.node < nodes, remaining - 1, 0);
        if nearest.node < nodes {
            if group.owns(nearest.node) {
                graph.settle(nearest.node);
            }
            for target in group.split(0u32, nodes) {
                for at in 0..graph.edges(nearest.node, target) {
                    let edge = graph.edge(nearest.node, target, at);
                    let proposed = nearest.follow(&edge, target, limit);
                    let current = graph.tentative(target);
                    if current.node < nodes && proposed.beats(current.penalty, current.distance) {
                        graph.store(&proposed, edge.id + 1, 0);
                    }
                }
            }
        }
    }
}

#[device_fn]
impl SearchPlan {
    pub fn routes<G: Graph>(
        &self,
        graph: &G,
        nodes: u32,
        start: u32,
        limit: u32,
        context: crate::model::query::Context,
    ) {
        self.query_with_routes::<G>(graph, nodes, start, limit, context);
    }

    pub fn query_with_routes<G: Graph>(
        &self,
        graph: &G,
        nodes: u32,
        start: u32,
        limit: u32,
        context: crate::model::query::Context,
    ) {
        self.shortest_paths::<G>(graph, &context.group(), nodes, start, limit);
    }

    pub fn shortest_paths<G: Graph>(
        &self,
        graph: &G,
        group: &Group,
        nodes: u32,
        start: u32,
        limit: u32,
    ) {
        match comptime!(self.storage) {
            RouteStorage::Local(slots) => {
                if nodes <= group.width() * comptime!(slots as u32) {
                    local::<G>(graph, group, nodes, start, limit, comptime!(slots));
                } else {
                    table::<G>(graph, group, nodes, start, limit);
                }
            }
            RouteStorage::Table => table::<G>(graph, group, nodes, start, limit),
        }
    }
}
