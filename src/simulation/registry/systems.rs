use super::request::{KernelRequest, RequestKind};
use super::*;
use crate::simulation::system::Kernel;

#[derive(CubeType, CubeLaunch)]
pub(super) struct TransitionInput {
    pub state: Box<[u32]>,
    pub actors: Box<[u32]>,
    pub config: EconomyConfig,
    pub requests: Box<[u32]>,
    pub incoming: Box<[Atomic<u32>]>,
    pub day: u32,
    #[cube(comptime)]
    pub stage: Stage,
}

pub(super) struct RegistryTransitions;

#[cube]
impl Kernel for RegistryTransitions {
    type Input = TransitionInput;

    fn execute(mut input: TransitionInput) {
        transition(
            &mut EconomyView::new(&mut input.state, &input.actors, &input.config),
            &input.requests,
            &input.incoming,
            input.day,
            comptime!(input.stage),
        );
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct CapacityInput {
    pub actors: Box<[u32]>,
    pub requests: Box<[u32]>,
    pub output: Box<[u32]>,
}

pub(super) struct CapacityPatching;

#[cube]
impl Kernel for CapacityPatching {
    type Input = CapacityInput;

    fn execute(mut input: CapacityInput) {
        let index = ABSOLUTE_POS;
        if index < input.actors.len() {
            let count = input.requests.len();
            let request = KernelRequest::load(input.requests[index % count]);
            let mut value = input.actors[index];
            let field = index / count;
            let capacity = field == A::CAPACITY || (field == A::GEOGRAPHIC_CAPACITY && value > 0);
            let expanding = request.is(RequestKind::Expand);
            if capacity && expanding {
                value += request.payload();
            }
            input.output[index] = value;
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct ActorGrowthInput {
    pub actors: Box<[u32]>,
    pub additions: Box<[u32]>,
    pub output: Box<[u32]>,
}

pub(super) struct ActorGrowth;

#[cube]
impl Kernel for ActorGrowth {
    type Input = ActorGrowthInput;

    fn execute(mut input: ActorGrowthInput) {
        let index = ABSOLUTE_POS;
        if index < input.output.len() {
            let before = input.actors.len() / A::WORDS;
            let added = input.additions.len() / A::WORDS;
            let count = before + added;
            let actor = index % count;
            let field = index / count;
            input.output[index] = if actor < before {
                input.actors[field * before + actor]
            } else {
                input.additions[field * added + actor - before]
            };
        }
    }
}
