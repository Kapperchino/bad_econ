use anyhow::{Context, Result};
use bad_econ_compute::{
    Device,
    storage::{layout::decode, words::ticks},
};
use bad_econ_core::{
    index::Partition,
    play::Play,
    system, table,
    table::Ref,
    tally::{Fill, Sheet},
    world::{TableStore, World},
};
use cubecl::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct CapabilityEdge {
    pub prerequisite: u32,
    pub dependent: u32,
}

#[table]
pub struct Holder {
    labels: u32,
}

#[table]
pub struct Dependence {
    prerequisite: Ref<Holder>,
    dependent: Ref<Holder>,
}

struct Changes;

impl Sheet for Changes {}

#[system(over = Holder)]
fn inherit_labels(
    mut holder: HolderRow,
    holders: Holders,
    dependences: Dependences,
    needs: Partition<dependence::dependent>,
    mut changes: Fill<Changes>,
) {
    let row = holder.id().row();
    let held = holder.labels();
    let mut labels = held;
    for at in 0..needs.count(row) {
        let prerequisite = dependences.at(needs.nth(row, at)).prerequisite();
        labels |= holders.at(prerequisite).labels();
    }
    holder.set_labels(labels);
    changes.fill(0u32, ticks(u32::cast_from(labels != held), 0));
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClosureProgress {
    Propagating,
    Converged,
}

impl ClosureProgress {
    fn after(changed: u64) -> Self {
        match changed {
            0 => Self::Converged,
            _ => Self::Propagating,
        }
    }

    fn advance(self, play: &Play<'_, World>, device: &Device) -> Result<Self> {
        match self {
            Self::Converged => Ok(Self::Converged),
            Self::Propagating => {
                let changed = device.read(&play.run(inherit_labels).sheet::<Changes>())?;
                Ok(Self::after(decode(&changed).into_iter().sum()))
            }
        }
    }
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
        let holders = TableStore::filled::<Holder, HolderMirror, _>(
            device,
            seeds,
            |holders, row, &labels| holders.set_labels(row, labels),
        );
        let dependences = TableStore::filled::<Dependence, DependenceMirror, _>(
            device,
            &self.edges,
            |dependences, row, edge| {
                dependences.set_prerequisite(row, edge.prerequisite);
                dependences.set_dependent(row, edge.dependent);
            },
        );
        let world = World::holding(device, [holders, dependences]);
        let play = Play::new(&world);
        (1..self.nodes).try_fold(ClosureProgress::Propagating, |progress, _| {
            progress.advance(&play, device)
        })?;
        let holders = world.read::<Holder>()?;
        Ok((0..self.nodes).map(|row| holders.labels(row)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn edge(prerequisite: u32, dependent: u32) -> CapabilityEdge {
        CapabilityEdge {
            prerequisite,
            dependent,
        }
    }

    fn settled(edges: &[CapabilityEdge], seeds: &[u32]) -> Vec<u32> {
        (0..seeds.len()).fold(seeds.to_vec(), |labels, _| {
            edges.iter().fold(labels, |mut labels, edge| {
                labels[edge.dependent as usize] |= labels[edge.prerequisite as usize];
                labels
            })
        })
    }

    #[test]
    fn labels_spread_along_every_path_of_a_graph_on_gpu() -> Result<()> {
        let device = bad_econ_compute::testing::device(64)?;
        let chain = (1..200).map(|node| edge(node - 1, node));
        let scattered = (0..300).map(|at| edge(at * 37 % 200, at * 91 % 200));
        let graphs = [
            (0, Vec::new()),
            (1, vec![edge(0, 0)]),
            (70, Vec::new()),
            (200, chain.collect()),
            (200, scattered.collect()),
        ];
        graphs.into_iter().try_for_each(|(nodes, edges)| {
            let seeds = (0..nodes as u32)
                .map(|node| 1 << (node % 32))
                .collect::<Vec<_>>();
            let labels = CapabilityGraph::new(nodes, edges.clone())?.closure(&device, &seeds)?;
            assert_eq!(labels, settled(&edges, &seeds), "{nodes} nodes");
            Ok(())
        })
    }
}
