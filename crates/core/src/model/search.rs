use crate::fault::Faults;
use cubecl::prelude::*;

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Nearest {
    pub index: u32,
    pub distance_squared: f32,
}

#[cube]
impl Nearest {
    pub fn found(&self) -> bool {
        self.index != u32::MAX
    }

    pub fn index_or(&self, fallback: u32) -> u32 {
        select(self.found(), self.index, fallback)
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Route {
    pub next: u32,
    pub distance: u32,
}

#[cube]
impl Route {
    pub fn found(&self) -> bool {
        self.distance != u32::MAX
    }

    pub fn distance_or(&self, fallback: u32) -> u32 {
        select(self.found(), self.distance, fallback)
    }
}

#[derive(CubeType)]
pub struct Paths {
    distances: Array<u32>,
    hops: Array<u32>,
    start: u32,
    #[cube(comptime)]
    nodes: usize,
}

#[cube]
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

    pub fn to(&self, target: u32, faults: &mut Faults) -> Route {
        let at = super::query::bucket(target, comptime!(self.nodes), faults) as usize;
        Route {
            next: self.hops[at],
            distance: self.distances[at],
        }
    }
}
