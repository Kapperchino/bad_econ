use crate::fault::Faults;
use bad_econ_compute::kernel::prelude::*;

#[derive(KernelType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Nearest {
    pub index: u32,
    pub distance_squared: f32,
}

#[device_fn]
impl Nearest {
    pub fn found(&self) -> bool {
        self.index != u32::MAX
    }

    pub fn index_or(&self, fallback: u32) -> u32 {
        select(self.found(), self.index, fallback)
    }
}

#[derive(KernelType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Route {
    pub next: u32,
    pub distance: u32,
}

#[device_fn]
impl Route {
    pub fn found(&self) -> bool {
        self.distance != u32::MAX
    }

    pub fn distance_or(&self, fallback: u32) -> u32 {
        select(self.found(), self.distance, fallback)
    }
}

#[derive(KernelType)]
pub struct Paths {
    distances: Array<u32>,
    hops: Array<u32>,
    start: u32,
    #[fixed]
    nodes: usize,
}

#[device_fn]
impl Paths {
    pub fn from(start: u32, #[comptime] nodes: usize, faults: &mut Faults) -> Paths {
        let first = super::query::bucket(start, comptime!(nodes), faults);
        let mut distances = super::filled::<u32>(u32::MAX, comptime!(nodes));
        let mut hops = super::filled::<u32>(u32::MAX, comptime!(nodes));
        distances[first as usize] = 0;
        hops[first as usize] = first;
        Paths {
            distances,
            hops,
            start: first,
            nodes: comptime!(nodes),
        }
    }

    pub fn relax(&mut self, origin: u32, target: u32, cost: u32, faults: &mut Faults) -> bool {
        let a = super::query::bucket(origin, comptime!(self.nodes), faults) as usize;
        let b = super::query::bucket(target, comptime!(self.nodes), faults) as usize;
        let first = self.distances[a];
        let distance = first + cost;
        let improves = distance >= first && distance < self.distances[b];
        if improves {
            self.distances[b] = distance;
            self.hops[b] = select(origin == self.start, target, self.hops[a]);
        }
        improves
    }

    pub fn component(&self) -> u32 {
        let mut least = self.start;
        for node in 0u32..comptime!(self.nodes as u32) {
            if self.distances[node as usize] < u32::MAX {
                least = min(least, node);
            }
        }
        least
    }

    pub fn to(&self, target: u32, faults: &mut Faults) -> Route {
        let at = super::query::bucket(target, comptime!(self.nodes), faults) as usize;
        Route {
            next: self.hops[at],
            distance: self.distances[at],
        }
    }
}

#[derive(KernelType)]
pub struct Flow {
    remaining: Array<u64>,
    parent: Array<u32>,
    queue: Array<u32>,
    #[fixed]
    nodes: usize,
}

pub const fn matrix(nodes: usize) -> usize {
    assert!(nodes > 0 && nodes <= 65535);
    nodes * nodes
}

#[device_fn]
impl Flow {
    pub fn new(#[comptime] nodes: usize) -> Flow {
        Flow {
            remaining: super::filled::<u64>(0u64, comptime!(matrix(nodes))),
            parent: Array::<u32>::new(nodes),
            queue: Array::<u32>::new(nodes),
            nodes: comptime!(nodes),
        }
    }

    pub fn connect(&mut self, from: u32, to: u32, capacity: u32, faults: &mut Faults) {
        let a = super::query::bucket(from, comptime!(self.nodes), faults);
        let b = super::query::bucket(to, comptime!(self.nodes), faults);
        let slot = a * comptime!(self.nodes as u32) + b;
        self.remaining[slot as usize] += u64::cast_from(capacity);
    }

    fn augment(&mut self, start: u32, end: u32) -> u64 {
        let size = comptime!(self.nodes as u32);
        for row in 0u32..size {
            self.parent[row as usize] = size;
        }
        self.parent[start as usize] = start;
        self.queue[0] = start;
        let mut first = 0u32;
        let mut past = 1u32;
        while first < past && self.parent[end as usize] == size {
            let a = self.queue[first as usize];
            first += 1;
            for b in 0u32..size {
                let fresh = self.parent[b as usize] == size;
                if fresh && self.remaining[(a * size + b) as usize] > 0u64 {
                    self.parent[b as usize] = a;
                    self.queue[past as usize] = b;
                    past += 1;
                }
            }
        }
        let mut amount = 0u64;
        if start != end && self.parent[end as usize] < size {
            amount = u64::MAX;
            let mut b = end;
            while b != start {
                let a = self.parent[b as usize];
                amount = min(amount, self.remaining[(a * size + b) as usize]);
                b = a;
            }
            b = end;
            while b != start {
                let a = self.parent[b as usize];
                self.remaining[(a * size + b) as usize] -= amount;
                self.remaining[(b * size + a) as usize] += amount;
                b = a;
            }
        }
        amount
    }

    pub fn maximum(&mut self, start: u32, end: u32, faults: &mut Faults) -> u64 {
        let a = super::query::bucket(start, comptime!(self.nodes), faults);
        let b = super::query::bucket(end, comptime!(self.nodes), faults);
        let mut amount = self.augment(a, b);
        let mut total = 0u64;
        while amount > 0u64 {
            total += amount;
            amount = self.augment(a, b);
        }
        total
    }
}
