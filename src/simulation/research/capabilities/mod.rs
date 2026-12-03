pub mod boundary;
mod systems;

use super::super::{
    Device,
    gpu::batch::Segmented,
    system::{AsBufferArg, System},
};
use anyhow::{Result, anyhow};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use serde::{Deserialize, Serialize};
use systems::*;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct CapabilityEdge {
    pub prerequisite: u32,
    pub dependent: u32,
}

#[derive(Clone, Debug)]
pub struct CapabilityGraph {
    nodes: usize,
    edges: Vec<CapabilityEdge>,
}

impl CapabilityGraph {
    pub fn new(nodes: usize, mut edges: Vec<CapabilityEdge>) -> Result<Self> {
        let admitted = nodes <= 1_000_000
            && edges.len() <= 10_000_000
            && edges
                .iter()
                .all(|edge| edge.prerequisite < nodes as u32 && edge.dependent < nodes as u32);
        match admitted {
            true => {
                edges.sort_unstable();
                edges.dedup();
                Ok(Self { nodes, edges })
            }
            false => Err(anyhow!("capability graph exceeds index or size bounds")),
        }
    }

    pub fn closure(&self, device: &Device, seeds: &[u32]) -> Result<CapabilityClosure> {
        match seeds.len() == self.nodes {
            false => Err(anyhow!("capability seed/mask shape mismatch")),
            true => {
                let adjacency =
                    self.edges
                        .iter()
                        .fold(vec![Vec::new(); self.nodes], |mut adjacency, edge| {
                            adjacency[edge.dependent as usize].push(edge.prerequisite);
                            adjacency
                        });
                let segmented = Segmented::new(&adjacency, |neighbors| neighbors.iter().copied());
                let offsets = std::iter::once(0)
                    .chain(
                        segmented
                            .segments
                            .iter()
                            .map(|segment| segment.first + segment.count),
                    )
                    .collect::<Vec<_>>();
                let seed = device.tensor(non_empty(seeds));
                let offsets = device.tensor(&offsets);
                let sources = device.tensor(non_empty(&segmented.entries));
                let mut current = device.empty(self.nodes.max(1));
                let mut next = device.empty(self.nodes.max(1));
                ClosureInitialization::launch_elements(
                    device,
                    self.nodes,
                    ClosureInitializationInputLaunch {
                        seed: seed.buffer_arg(),
                        output: current.buffer_arg(),
                        nodes: self.nodes as u32,
                    },
                );
                propagate_until_stable(device, self.nodes, |changed| {
                    ClosurePropagation::launch_elements(
                        device,
                        self.nodes,
                        ClosurePropagationInputLaunch {
                            seed: seed.buffer_arg(),
                            offsets: offsets.buffer_arg(),
                            sources: sources.buffer_arg(),
                            previous: current.buffer_arg(),
                            next: next.buffer_arg(),
                            changed: changed.buffer_arg(),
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
    }
}

fn non_empty(values: &[u32]) -> &[u32] {
    match values {
        [] => &[0],
        values => values,
    }
}

pub struct CapabilityClosure {
    values: CubeTensor,
    nodes: usize,
}

impl CapabilityClosure {
    pub fn download(&self, device: &Device) -> Result<Vec<u32>> {
        device.read_range(&self.values, 0, self.nodes)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClosureProgress {
    Propagating,
    Converged,
}

fn propagate_until_stable(
    device: &Device,
    nodes: usize,
    mut propagate: impl FnMut(&CubeTensor),
) -> Result<()> {
    let changed = device.tensor(&[0]);
    (0..nodes.saturating_sub(1))
        .try_fold(ClosureProgress::Propagating, |progress, _| match progress {
            ClosureProgress::Converged => Ok(ClosureProgress::Converged),
            ClosureProgress::Propagating => {
                device.write(&changed, &[0]);
                propagate(&changed);
                Ok(match device.read(&changed)?[0] {
                    0 => ClosureProgress::Converged,
                    _ => ClosureProgress::Propagating,
                })
            }
        })
        .map(|_| ())
}

#[cube]
fn initialize(seed: &[u32], output: &mut [u32], nodes: u32) {
    let id = ABSOLUTE_POS;
    if id < nodes as usize {
        output[id] = seed[id];
    }
}

#[cube]
fn propagate(
    seed: &[u32],
    offsets: &[u32],
    sources: &[u32],
    previous: &[u32],
    next: &mut [u32],
    changed: &[Atomic<u32>],
    nodes: u32,
) {
    let id = ABSOLUTE_POS;
    if id < nodes as usize {
        let mut labels = seed[id];
        for edge in offsets[id]..offsets[id + 1] {
            labels |= previous[sources[edge as usize] as usize];
        }
        next[id] = labels;
        if next[id] != previous[id] {
            changed[0].fetch_or(1);
        }
    }
}
