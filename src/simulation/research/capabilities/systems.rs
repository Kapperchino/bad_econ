use super::{NODE, WORD, record_change};
use crate::simulation::{
    storage::tiles::{CellMut, Words},
    system::{Kernel, Members, Partitioning},
};
use cubecl::prelude::*;
use cubecl::tile::TileTensor;

#[derive(CubeType, CubeLaunch)]
pub(super) struct ClosureInitializationInput {
    pub(super) seed: TileTensor<'static>,
    pub(super) output: TileTensor<'static>,
    pub(super) nodes: u32,
}

pub(super) struct ClosureInitialization;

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
pub(super) struct ClosurePropagationInput {
    pub(super) seed: TileTensor<'static>,
    pub(super) offsets: TileTensor<'static>,
    pub(super) sources: TileTensor<'static>,
    pub(super) previous: TileTensor<'static>,
    pub(super) next: TileTensor<'static>,
    pub(super) changes: TileTensor<'static>,
    pub(super) nodes: u32,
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

pub(super) struct ClosurePropagation;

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
