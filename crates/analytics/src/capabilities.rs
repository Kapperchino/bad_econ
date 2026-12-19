use anyhow::{Context, Result};
use bad_econ_compute::system::AsBufferArg;
pub use bad_econ_compute::{
    Device,
    parallel::{Reduction, reduce},
    storage::{segments::Segmented, tiles::Words},
    system::{Members, Tiling},
};
use bad_econ_core::{
    system,
    system::{Config, dispatch},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct CapabilityEdge {
    pub prerequisite: u32,
    pub dependent: u32,
}

#[derive(Clone, Debug)]
pub(super) struct CapabilityGraph {
    nodes: usize,
    edges: Vec<CapabilityEdge>,
}

impl CapabilityGraph {
    pub(super) fn new(nodes: usize, mut edges: Vec<CapabilityEdge>) -> Result<Self> {
        let admitted = nodes <= 1_000_000
            && edges.len() <= 10_000_000
            && edges
                .iter()
                .all(|edge| edge.prerequisite < nodes as u32 && edge.dependent < nodes as u32);
        admitted
            .then_some(())
            .context("capability graph exceeds index or size bounds")?;
        edges.sort_unstable();
        edges.dedup();
        Ok(Self { nodes, edges })
    }

    pub(super) fn closure(&self, device: &Device, seeds: &[u32]) -> Result<Vec<u32>> {
        (seeds.len() == self.nodes)
            .then_some(())
            .context("capability seed/mask shape mismatch")?;
        let adjacency =
            self.edges
                .iter()
                .fold(vec![Vec::new(); self.nodes], |mut adjacency, edge| {
                    adjacency[edge.dependent as usize].push(edge.prerequisite);
                    adjacency
                });
        let segmented = Segmented::new(&adjacency, |neighbors| neighbors.iter().copied());
        let offsets = segmented.offsets(0).collect::<Vec<_>>();
        let edges = segmented.entries.len();
        let _words = (self.nodes + 1).max(edges);
        let seed = device.tensor(non_empty(seeds));
        let offsets = device.tensor(&offsets);
        let sources = device.tensor(non_empty(&segmented.entries));
        let mut current = device.empty(self.nodes.max(1));
        let mut next = device.empty(self.nodes.max(1));
        dispatch::<_, ClosureInitializationInput>(
            device,
            initialize_closure,
            Tiling::over(self.nodes, device.workgroup()),
            || ClosureInitializationInputLaunch {
                seed: seed.buffer_arg(),
                output: current.buffer_arg(),
                nodes: self.nodes as u32,
            },
        );
        propagate_until_stable(device, self.nodes, |changes| {
            dispatch::<_, ClosurePropagationInput>(
                device,
                propagate_closure,
                Tiling::over(self.nodes, device.workgroup()),
                || ClosurePropagationInputLaunch {
                    seed: seed.buffer_arg(),
                    offsets: offsets.buffer_arg(),
                    sources: sources.buffer_arg(),
                    previous: current.buffer_arg(),
                    next: next.buffer_arg(),
                    changes: changes.tensor.buffer_arg(),
                    nodes: self.nodes as u32,
                },
            );
            std::mem::swap(&mut current, &mut next);
        })?;
        device.read_range(&current, 0, self.nodes)
    }
}

fn non_empty(values: &[u32]) -> &[u32] {
    match values {
        [] => &[0],
        values => values,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClosureProgress {
    Propagating,
    Converged,
}

struct ChangeFlags {
    tensor: CubeTensor,
    groups: usize,
}

impl ChangeFlags {
    fn new(device: &Device, nodes: usize) -> Self {
        let groups = nodes.div_ceil(device.workgroup() as usize).max(1);
        Self {
            tensor: device.tensor(&vec![0; groups]),
            groups,
        }
    }

    fn progress(&self, device: &Device) -> Result<ClosureProgress> {
        Ok(
            match device
                .read_range(&self.tensor, 0, self.groups)?
                .into_iter()
                .fold(0, |changed, flag| changed | flag)
            {
                0 => ClosureProgress::Converged,
                _ => ClosureProgress::Propagating,
            },
        )
    }
}

fn propagate_until_stable(
    device: &Device,
    nodes: usize,
    mut propagate: impl FnMut(&ChangeFlags),
) -> Result<()> {
    let changes = ChangeFlags::new(device, nodes);
    (0..nodes.saturating_sub(1))
        .try_fold(ClosureProgress::Propagating, |progress, _| match progress {
            ClosureProgress::Converged => Ok(ClosureProgress::Converged),
            ClosureProgress::Propagating => {
                propagate(&changes);
                changes.progress(device)
            }
        })
        .map(|_| ())
}

#[cube]
fn record_change(changes: &mut Words, changed: u32, group: u32, members: &Members) {
    let any = reduce::<u32>(changed, Reduction::Maximum, members);
    if members.unit == 0 {
        changes.set(group, any);
    }
}

#[derive(CubeType, CubeLaunch)]
struct ClosureInitializationInput {
    seed: Words,
    output: Words,
    nodes: u32,
}

#[system(threads)]
fn initialize_closure(input: Config<ClosureInitializationInput>, members: Members) {
    let mut input = input.value;
    let seed = input.seed;
    let mut output = input.output;
    let node = members.item;
    if node < input.nodes {
        output.set(node, seed.get(node));
    }
}

#[derive(CubeType, CubeLaunch)]
struct ClosurePropagationInput {
    seed: Words,
    offsets: Words,
    sources: Words,
    previous: Words,
    next: Words,
    changes: Words,
    nodes: u32,
}

#[derive(CubeType, Clone)]
struct ClosureSources {
    seed: Words,
    offsets: Words,
    sources: Words,
    previous: Words,
}

#[cube]
impl ClosureSources {
    fn gather(&self, node: u32) -> u32 {
        let mut labels = self.seed.get(node);
        for edge in self.offsets.get(node)..self.offsets.get(node + 1) {
            labels |= self.previous.get(self.sources.get(edge));
        }
        labels
    }
}

#[system(threads)]
fn propagate_closure(input: Config<ClosurePropagationInput>, members: Members) {
    let mut input = input.value;
    let closure = ClosureSources {
        seed: input.seed,
        offsets: input.offsets,
        sources: input.sources,
        previous: input.previous,
    };
    let mut next = input.next;
    let mut changes = input.changes;
    let node = members.item;
    let mut changed = 0u32;
    if node < input.nodes {
        let labels = closure.gather(node);
        next.set(node, labels);
        changed = u32::cast_from(labels != closure.previous.get(node));
    }
    record_change(&mut changes, changed, members.group, &members);
}
