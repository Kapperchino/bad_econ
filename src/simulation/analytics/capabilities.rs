use crate::simulation::{
    Device,
    parallel::{Reduction, reduce},
    storage::{
        segments::Segmented,
        tiles::{CellMut, Words},
    },
    system::{Kernel, Members, Partitioning, System, Tiling},
};
use anyhow::{Context, Result};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use cubecl::tile::{Dimension, TileTensor};
use serde::{Deserialize, Serialize};

const NODE: Dimension = Dimension(2);
const WORD: Dimension = Dimension(3);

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

    pub(super) fn closure(&self, device: &Device, seeds: &[u32]) -> Result<CapabilityClosure> {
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
        let words = (self.nodes + 1).max(edges);
        let seed = device.tensor(non_empty(seeds));
        let offsets = device.tensor(&offsets);
        let sources = device.tensor(non_empty(&segmented.entries));
        let mut current = device.empty(self.nodes.max(1));
        let mut next = device.empty(self.nodes.max(1));
        ClosureInitialization::launch_tiled(
            device,
            Tiling::over(NODE, self.nodes, device.workgroup),
            |binder| ClosureInitializationInputLaunch {
                seed: binder.bind(&seed, &[NODE], &[self.nodes]),
                output: binder.bind(&current, &[NODE], &[self.nodes]),
                nodes: self.nodes as u32,
            },
        );
        propagate_until_stable(device, self.nodes, |changes| {
            ClosurePropagation::launch_tiled(
                device,
                Tiling::over(NODE, self.nodes, device.workgroup)
                    .axis(WORD, words.max(changes.groups)),
                |binder| ClosurePropagationInputLaunch {
                    seed: binder.bind(&seed, &[NODE], &[self.nodes]),
                    offsets: binder.bind(&offsets, &[WORD], &[self.nodes + 1]),
                    sources: binder.bind(&sources, &[WORD], &[edges]),
                    previous: binder.bind(&current, &[NODE], &[self.nodes]),
                    next: binder.bind(&next, &[NODE], &[self.nodes]),
                    changes: binder.bind(&changes.tensor, &[WORD], &[changes.groups]),
                    nodes: self.nodes as u32,
                },
            );
            std::mem::swap(&mut current, &mut next);
        })?;
        Ok(CapabilityClosure {
            values: current,
            nodes: self.nodes,
        })
    }
}

fn non_empty(values: &[u32]) -> &[u32] {
    match values {
        [] => &[0],
        values => values,
    }
}

pub(super) struct CapabilityClosure {
    values: CubeTensor,
    nodes: usize,
}

impl CapabilityClosure {
    pub(super) fn download(&self, device: &Device) -> Result<Vec<u32>> {
        device.read_range(&self.values, 0, self.nodes)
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
        let groups = nodes.div_ceil(device.workgroup as usize).max(1);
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
    seed: TileTensor<'static>,
    output: TileTensor<'static>,
    nodes: u32,
}

struct ClosureInitialization;

#[cube]
impl Kernel for ClosureInitialization {
    type Input = ClosureInitializationInput;

    fn execute(mut input: ClosureInitializationInput, space: &Partitioning) {
        let seed = Words::of(&input.seed.tile(space), NODE);
        let output = input.output.tile_mut(space);
        for group in space {
            for unit in &group {
                let node = unit.origin(NODE) as u32;
                if node < input.nodes {
                    CellMut::of(output.at(&unit)).set(seed.get(node));
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct ClosurePropagationInput {
    seed: TileTensor<'static>,
    offsets: TileTensor<'static>,
    sources: TileTensor<'static>,
    previous: TileTensor<'static>,
    next: TileTensor<'static>,
    changes: TileTensor<'static>,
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

struct ClosurePropagation;

#[cube]
impl Kernel for ClosurePropagation {
    type Input = ClosurePropagationInput;

    fn execute(mut input: ClosurePropagationInput, space: &Partitioning) {
        let closure = ClosureSources {
            seed: Words::of(&input.seed.tile(space), NODE),
            offsets: Words::of(&input.offsets.tile(space), WORD),
            sources: Words::of(&input.sources.tile(space), WORD),
            previous: Words::of(&input.previous.tile(space), NODE),
        };
        let next = input.next.tile_mut(space);
        let mut changes = Words::of(&input.changes.tile_mut(space), WORD);
        for group in space {
            for unit in &group {
                let node = unit.origin(NODE) as u32;
                let mut changed = 0u32;
                if node < input.nodes {
                    let labels = closure.gather(node);
                    CellMut::of(next.at(&unit)).set(labels);
                    changed = u32::cast_from(labels != closure.previous.get(node));
                }
                record_change(
                    &mut changes,
                    changed,
                    group.coord(NODE) as u32,
                    &Members::of(space, &unit),
                );
            }
        }
    }
}
