use super::{
    CELL, CapabilityClosure, CapabilityGraph, NODE, WORD, non_empty, propagate_until_stable,
    record_change,
};
use crate::simulation::{
    Device,
    analytics::SparseMatrix,
    parallel::bits::SetBits,
    storage::tiles::{CellMut, Words},
    system::{Kernel, Members, Partitioning, System, Tiling},
};
use anyhow::{Context, Result};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use cubecl::tile::TileTensor;

const MAX_BOUNDARY_NODES: usize = 4096;
const SUPPORT_WORDS: usize = 3;

pub struct DeviceCapabilityGraph {
    adjacency: CubeTensor,
    labels: CubeTensor,
    nodes: usize,
    row_words: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundaryObservation {
    pub nodes: usize,
    pub row_words: usize,
    pub adjacency: Vec<u32>,
    pub labels: Vec<u32>,
}

impl CapabilityGraph {
    pub fn upload(&self, device: &Device, labels: &[u32]) -> Result<DeviceCapabilityGraph> {
        let admitted = self.nodes <= MAX_BOUNDARY_NODES && labels.len() == self.nodes;
        admitted
            .then_some(())
            .context("packed capability graph exceeds shape or node bounds")?;
        let row_words = self.nodes.div_ceil(32);
        let adjacency =
            self.edges
                .iter()
                .fold(vec![0; self.nodes * row_words], |mut adjacency, edge| {
                    adjacency
                        [edge.prerequisite as usize * row_words + edge.dependent as usize / 32] |=
                        1 << (edge.dependent % 32);
                    adjacency
                });
        Ok(DeviceCapabilityGraph {
            adjacency: device.tensor(non_empty(&adjacency)),
            labels: device.tensor(non_empty(labels)),
            nodes: self.nodes,
            row_words,
        })
    }
}

impl DeviceCapabilityGraph {
    pub fn support(device: &Device, matrix: &SparseMatrix, labels: &[u32]) -> Result<Self> {
        let admitted = matrix.rows() == matrix.columns()
            && matrix.rows() <= MAX_BOUNDARY_NODES
            && labels.len() == matrix.rows();
        admitted
            .then_some(())
            .context("matrix support requires a square bounded capability graph")?;
        let nodes = matrix.rows();
        let row_words = nodes.div_ceil(32);
        let cells = nodes * row_words;
        let records = matrix
            .entries()
            .iter()
            .flat_map(|entry| [entry.row as u32, entry.column as u32, entry.numerator])
            .collect::<Vec<_>>();
        let input = device.tensor(non_empty(&records));
        let adjacency = device.tensor(&vec![0; cells.max(1)]);
        PositiveSupport::launch_tiled(
            device,
            Tiling::over(CELL, cells, device.workgroup).axis(WORD, records.len()),
            |binder| PositiveSupportInputLaunch {
                input: binder.bind(&input, &[WORD], &[records.len()]),
                output: binder.bind(&adjacency, &[CELL], &[cells]),
                entries: matrix.entries().len() as u32,
                row_words: row_words as u32,
                cells: cells as u32,
            },
        );
        Ok(Self {
            adjacency,
            labels: device.tensor(non_empty(labels)),
            nodes,
            row_words,
        })
    }

    pub fn eliminate(&self, device: &Device, retained: usize) -> Result<Self> {
        (retained <= self.nodes)
            .then_some(())
            .context("retained capability boundary exceeds graph dimension")?;
        let cells = self.nodes * self.row_words;
        let adjacency = device.empty(cells.max(1));
        let labels = device.empty(self.nodes.max(1));
        crate::simulation::gpu::tensor::copy(device, &self.adjacency, &adjacency);
        crate::simulation::gpu::tensor::copy(device, &self.labels, &labels);
        for pivot in retained..self.nodes {
            BoundaryElimination::launch_tiled(
                device,
                Tiling::over(NODE, self.nodes, device.workgroup).axis(WORD, cells),
                |binder| BoundaryEliminationInputLaunch {
                    adjacency: binder.bind(&adjacency, &[WORD], &[cells]),
                    labels: binder.bind(&labels, &[NODE], &[self.nodes]),
                    nodes: self.nodes as u32,
                    row_words: self.row_words as u32,
                    pivot: pivot as u32,
                },
            );
        }
        let row_words = retained.div_ceil(32);
        let result = Self {
            adjacency: device.empty((retained * row_words).max(1)),
            labels: device.empty(retained.max(1)),
            nodes: retained,
            row_words,
        };
        BoundaryProjection::launch_tiled(
            device,
            Tiling::over(NODE, retained, device.workgroup)
                .axis(WORD, cells.max(self.nodes).max(retained * row_words)),
            |binder| BoundaryProjectionInputLaunch {
                input: binder.bind(&adjacency, &[WORD], &[cells]),
                labels: binder.bind(&labels, &[WORD], &[self.nodes]),
                output: binder.bind(&result.adjacency, &[WORD], &[retained * row_words]),
                reduced_labels: binder.bind(&result.labels, &[NODE], &[retained]),
                old_stride: self.row_words as u32,
                nodes: retained as u32,
                row_words: row_words as u32,
            },
        );
        Ok(result)
    }

    pub fn closure(&self, device: &Device) -> Result<CapabilityClosure> {
        let cells = self.nodes * self.row_words;
        let incoming = device.empty(cells.max(1));
        BoundaryTransposition::launch_tiled(
            device,
            Tiling::over(CELL, cells, device.workgroup).axis(WORD, cells),
            |binder| BoundaryTranspositionInputLaunch {
                adjacency: binder.bind(&self.adjacency, &[WORD], &[cells]),
                incoming: binder.bind(&incoming, &[CELL], &[cells]),
                nodes: self.nodes as u32,
                row_words: self.row_words as u32,
                cells: cells as u32,
            },
        );
        let mut current = device.empty(self.nodes.max(1));
        let mut next = device.empty(self.nodes.max(1));
        crate::simulation::gpu::tensor::copy(device, &self.labels, &current);
        propagate_until_stable(device, self.nodes, |changes| {
            BoundaryPropagation::launch_tiled(
                device,
                Tiling::over(NODE, self.nodes, device.workgroup)
                    .axis(WORD, cells.max(changes.groups)),
                |binder| BoundaryPropagationInputLaunch {
                    incoming: binder.bind(&incoming, &[WORD], &[cells]),
                    previous: binder.bind(&current, &[NODE], &[self.nodes]),
                    next: binder.bind(&next, &[NODE], &[self.nodes]),
                    changes: binder.bind(&changes.tensor, &[WORD], &[changes.groups]),
                    nodes: self.nodes as u32,
                    row_words: self.row_words as u32,
                },
            );
            std::mem::swap(&mut current, &mut next);
        })?;
        Ok(CapabilityClosure {
            values: current,
            nodes: self.nodes,
        })
    }

    pub fn download(&self, device: &Device) -> Result<BoundaryObservation> {
        Ok(BoundaryObservation {
            nodes: self.nodes,
            row_words: self.row_words,
            adjacency: device.read_range(&self.adjacency, 0, self.nodes * self.row_words)?,
            labels: device.read_range(&self.labels, 0, self.nodes)?,
        })
    }
}

#[cube]
fn bit(column: u32) -> u32 {
    1u32 << (column % 32)
}

#[derive(CubeType, Clone)]
struct BitRows {
    words: Words,
    row_words: u32,
}

#[cube]
impl BitRows {
    fn new(words: Words, row_words: u32) -> BitRows {
        BitRows { words, row_words }
    }

    fn index(&self, row: u32, word: u32) -> u32 {
        row * self.row_words + word
    }

    fn word(&self, row: u32, word: u32) -> u32 {
        self.words.get(self.index(row, word))
    }

    fn holds(&self, row: u32, column: u32) -> bool {
        self.word(row, column / 32) & bit(column) != 0
    }

    fn set(&mut self, row: u32, word: u32, value: u32) {
        let index = self.index(row, word);
        self.words.set(index, value);
    }
}

#[derive(CubeType, Clone)]
struct SupportEntries {
    words: Words,
    count: u32,
}

#[cube]
impl SupportEntries {
    fn field(&self, entry: u32, #[comptime] field: u32) -> u32 {
        self.words
            .get(entry * comptime!(SUPPORT_WORDS as u32) + field)
    }

    fn lower_bound(&self, row: u32, column: u32) -> u32 {
        let mut low = 0u32;
        let mut high = self.count;
        while low < high {
            let middle = (low + high) / 2;
            let entry_row = self.field(middle, 0u32);
            let before = entry_row < row || (entry_row == row && self.field(middle, 1u32) < column);
            low = select(before, middle + 1, low);
            high = select(before, high, middle);
        }
        low
    }

    fn support(&self, row: u32, word: u32) -> u32 {
        let first = word * 32;
        let mut bits = 0u32;
        for entry in self.lower_bound(row, first)..self.lower_bound(row, first + 32) {
            bits |= select(
                self.field(entry, 2u32) > 0,
                bit(self.field(entry, 1u32)),
                0u32,
            );
        }
        bits
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct PositiveSupportInput {
    pub(super) input: TileTensor<'static>,
    pub(super) output: TileTensor<'static>,
    pub(super) entries: u32,
    pub(super) row_words: u32,
    pub(super) cells: u32,
}

pub(super) struct PositiveSupport;

#[cube]
impl Kernel for PositiveSupport {
    type Input = PositiveSupportInput;

    fn execute(mut input: PositiveSupportInput, space: &Partitioning) {
        let entries = SupportEntries {
            words: Words::of(&input.input.tile(space), WORD),
            count: input.entries,
        };
        let output = input.output.tile_mut(space);
        for group in space {
            for unit in &group {
                let cell = unit.origin(CELL) as u32;
                if cell < input.cells {
                    CellMut::of(output.at(&unit))
                        .set(entries.support(cell / input.row_words, cell % input.row_words));
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct BoundaryEliminationInput {
    pub(super) adjacency: TileTensor<'static>,
    pub(super) labels: TileTensor<'static>,
    pub(super) nodes: u32,
    pub(super) row_words: u32,
    pub(super) pivot: u32,
}

pub(super) struct BoundaryElimination;

#[cube]
impl Kernel for BoundaryElimination {
    type Input = BoundaryEliminationInput;

    fn execute(mut input: BoundaryEliminationInput, space: &Partitioning) {
        let mut adjacency = BitRows::new(
            Words::of(&input.adjacency.tile_mut(space), WORD),
            input.row_words,
        );
        let labels = Words::of(&input.labels.tile(space), NODE);
        let written = input.labels.tile_mut(space);
        let pivot = input.pivot;
        for group in space {
            for unit in &group {
                let node = unit.origin(NODE) as u32;
                let eliminated = node < input.nodes && node != pivot;
                if eliminated && adjacency.holds(node, pivot) {
                    for word in 0..input.row_words {
                        let merged = adjacency.word(node, word) | adjacency.word(pivot, word);
                        adjacency.set(node, word, merged);
                    }
                }
                if eliminated && adjacency.holds(pivot, node) {
                    CellMut::of(written.at(&unit)).set(labels.get(node) | labels.get(pivot));
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct BoundaryProjectionInput {
    pub(super) input: TileTensor<'static>,
    pub(super) labels: TileTensor<'static>,
    pub(super) output: TileTensor<'static>,
    pub(super) reduced_labels: TileTensor<'static>,
    pub(super) old_stride: u32,
    pub(super) nodes: u32,
    pub(super) row_words: u32,
}

pub(super) struct BoundaryProjection;

#[cube]
impl Kernel for BoundaryProjection {
    type Input = BoundaryProjectionInput;

    fn execute(mut input: BoundaryProjectionInput, space: &Partitioning) {
        let source = BitRows::new(Words::of(&input.input.tile(space), WORD), input.old_stride);
        let labels = Words::of(&input.labels.tile(space), WORD);
        let mut target = BitRows::new(
            Words::of(&input.output.tile_mut(space), WORD),
            input.row_words,
        );
        let reduced = input.reduced_labels.tile_mut(space);
        let nodes = input.nodes;
        let partial = nodes & 31 != 0;
        for group in space {
            for unit in &group {
                let node = unit.origin(NODE) as u32;
                if node < nodes {
                    CellMut::of(reduced.at(&unit)).set(labels.get(node));
                    for word in 0..input.row_words {
                        let value = source.word(node, word);
                        let last = word + 1 == input.row_words;
                        target.set(
                            node,
                            word,
                            select(last && partial, value & (bit(nodes) - 1), value),
                        );
                    }
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct BoundaryTranspositionInput {
    pub(super) adjacency: TileTensor<'static>,
    pub(super) incoming: TileTensor<'static>,
    pub(super) nodes: u32,
    pub(super) row_words: u32,
    pub(super) cells: u32,
}

pub(super) struct BoundaryTransposition;

#[cube]
impl Kernel for BoundaryTransposition {
    type Input = BoundaryTranspositionInput;

    fn execute(mut input: BoundaryTranspositionInput, space: &Partitioning) {
        let adjacency = BitRows::new(
            Words::of(&input.adjacency.tile(space), WORD),
            input.row_words,
        );
        let incoming = input.incoming.tile_mut(space);
        for group in space {
            for unit in &group {
                let cell = unit.origin(CELL) as u32;
                if cell < input.cells {
                    let target = cell / input.row_words;
                    let first = (cell % input.row_words) * 32;
                    let mut sources = 0u32;
                    for offset in 0..32u32 {
                        let source = first + offset;
                        let present = source < input.nodes && adjacency.holds(source, target);
                        sources |= select(present, 1u32 << offset, 0u32);
                    }
                    CellMut::of(incoming.at(&unit)).set(sources);
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct BoundaryPropagationInput {
    pub(super) incoming: TileTensor<'static>,
    pub(super) previous: TileTensor<'static>,
    pub(super) next: TileTensor<'static>,
    pub(super) changes: TileTensor<'static>,
    pub(super) nodes: u32,
    pub(super) row_words: u32,
}

pub(super) struct BoundaryPropagation;

#[cube]
impl Kernel for BoundaryPropagation {
    type Input = BoundaryPropagationInput;

    fn execute(mut input: BoundaryPropagationInput, space: &Partitioning) {
        let incoming = BitRows::new(
            Words::of(&input.incoming.tile(space), WORD),
            input.row_words,
        );
        let previous = Words::of(&input.previous.tile(space), NODE);
        let next = input.next.tile_mut(space);
        let mut changes = Words::of(&input.changes.tile_mut(space), WORD);
        for group in space {
            for unit in &group {
                let node = unit.origin(NODE) as u32;
                let mut changed = 0u32;
                if node < input.nodes {
                    let current = previous.get(node);
                    let mut labels = current;
                    for word in 0..input.row_words {
                        let mut sources = SetBits::new(incoming.word(node, word));
                        while sources.any() {
                            labels |= previous.get(word * 32 + sources.next());
                        }
                    }
                    CellMut::of(next.at(&unit)).set(labels);
                    changed = u32::cast_from(labels != current);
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
