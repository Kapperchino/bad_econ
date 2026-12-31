use super::*;

const CAPACITY: usize = 512;
const WORDS: usize = 5 * CAPACITY + 2;

pub(super) fn fits(world: &World, nodes: u32, rows: usize) -> bool {
    let hardware = &world.device.client.properties().hardware;
    nodes as usize <= CAPACITY
        && (32..=CAPACITY).contains(&rows)
        && hardware.max_shared_memory_size >= WORDS * size_of::<u32>()
}

#[system(threads)]
pub(super) fn explore(input: Config<Search>, members: Members) {
    let mut net = input.value;
    let mut edges = Shared::<[u32]>::new_slice(3 * CAPACITY);
    let distances = Shared::<[Atomic<u32>]>::new_slice(CAPACITY);
    let hops = Shared::<[Atomic<u32>]>::new_slice(CAPACITY);
    let status = Shared::<[Atomic<u32>]>::new_slice(2usize);
    if members.unit == 0 {
        status[0].store(0);
    }
    let mut node = members.unit;
    while node < net.nodes {
        distances[node as usize].store(select(node == net.origin, 0u32, u32::MAX));
        hops[node as usize].store(select(node == net.origin, node, u32::MAX));
        node += members.width;
    }
    sync_cube();
    let mut edge = members.unit;
    while edge < net.rows {
        let from = net.edges.get(net.from + edge);
        let to = net.edges.get(net.to + edge);
        let at = edge as usize;
        let valid = from < net.nodes && to < net.nodes;
        if !valid {
            status[0].fetch_max(edge + 1);
        }
        edges[at] = select(valid, from, net.origin);
        edges[comptime!(CAPACITY) + at] = select(valid, to, net.origin);
        edges[comptime!(2 * CAPACITY) + at] = net.edges.get(net.cost + edge);
        edge += members.width;
    }
    sync_cube();
    #[unroll]
    for phase in 0..2 {
        let mut round = 0u32;
        let mut active = true;
        while active && round < net.nodes {
            if members.unit == 0 {
                status[1].store(0);
            }
            sync_cube();
            let mut cursor = members.unit;
            let mut changed = false;
            while cursor < net.rows {
                let at = cursor as usize;
                let from = edges[at];
                let to = edges[comptime!(CAPACITY) + at];
                let cost = edges[comptime!(2 * CAPACITY) + at];
                let first = distances[from as usize].load();
                let distance = first + cost;
                if from != to && to != net.origin && distance >= first && distance < u32::MAX {
                    if comptime!(phase == 0) {
                        let old = distances[to as usize].fetch_min(distance);
                        changed = changed || distance < old;
                    } else if distance == distances[to as usize].load() {
                        let next = select(from == net.origin, to, hops[from as usize].load());
                        let old = hops[to as usize].fetch_min(next);
                        changed = changed || next < old;
                    }
                }
                cursor += members.width;
            }
            if changed {
                status[1].store(1);
            }
            sync_cube();
            active = status[1].load() != 0;
            round += 1;
            sync_cube();
        }
    }
    let mut at = members.unit;
    while at < net.nodes {
        net.paths.set(2 * at, distances[at as usize].load());
        net.paths.set(2 * at + 1, hops[at as usize].load());
        at += members.width;
    }
    if members.unit == 0 {
        net.paths.set(2 * net.nodes, status[0].load());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{table, world::WorldBuilder};

    #[table]
    pub struct LinkRoad {
        start: u32,
        end: u32,
        cost: u32,
    }

    #[test]
    fn a_resident_network_handles_ties_disconnected_nodes_and_bad_edges_on_gpu() -> Result<()> {
        let mut builder = WorldBuilder::default();
        builder.populate::<LinkRoad>(256, |r, i| {
            r.set_start(i, (255 - i) as u32);
            r.set_end(i, (256 - i) as u32);
            r.set_cost(i, 1);
        });
        let mut world = builder.open(12)?;
        assert!(fits(&world, 300, 256));
        let mut network = Network::<link_road::start, link_road::end, link_road::cost>::new(300)?;
        let routes = network.routes(&world, 0, &[256, 299, 0])?;
        assert_eq!(
            routes,
            [
                Some(Path {
                    distance: 256,
                    next: 1
                }),
                None,
                Some(Path {
                    distance: 0,
                    next: 0
                })
            ]
        );
        world.fill::<LinkRoad>(|r, i| {
            let from = [0, 0, 2, 1][i % 4];
            let to = [2, 1, 3, 3][i % 4];
            r.set_start(i, from);
            r.set_end(i, to);
            r.set_cost(i, 1);
        });
        assert_eq!(
            network.route(&world, 0, 3)?,
            Some(Path {
                distance: 2,
                next: 1
            })
        );
        world.fill::<LinkRoad>(|r, i| r.set_end(i, 300));
        assert!(network.route(&world, 0, 3).is_err());
        world.check()
    }
}
