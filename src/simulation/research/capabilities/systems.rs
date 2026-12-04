use super::{initialize, propagate};
use crate::simulation::system::Kernel;
use cubecl::prelude::*;

#[derive(CubeType, CubeLaunch)]
pub(super) struct ClosureInitializationInput {
    pub(super) seed: Box<[u32]>,
    pub(super) output: Box<[u32]>,
    pub(super) nodes: u32,
}

pub(super) struct ClosureInitialization;

#[cube]
impl Kernel for ClosureInitialization {
    type Input = ClosureInitializationInput;

    fn execute(mut input: ClosureInitializationInput) {
        initialize(&input.seed, &mut input.output, input.nodes);
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct ClosurePropagationInput {
    pub(super) seed: Box<[u32]>,
    pub(super) offsets: Box<[u32]>,
    pub(super) sources: Box<[u32]>,
    pub(super) previous: Box<[u32]>,
    pub(super) next: Box<[u32]>,
    pub(super) changed: Box<[Atomic<u32>]>,
    pub(super) nodes: u32,
}

pub(super) struct ClosurePropagation;

#[cube]
impl Kernel for ClosurePropagation {
    type Input = ClosurePropagationInput;

    fn execute(mut input: ClosurePropagationInput) {
        propagate(
            &input.seed,
            &input.offsets,
            &input.sources,
            &input.previous,
            &mut input.next,
            &input.changed,
            input.nodes,
        );
    }
}
