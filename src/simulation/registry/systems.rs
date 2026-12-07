use super::request::{KernelRequest, RequestKind};
use super::views::{ActorColumns, StateWords};
use super::*;
use crate::domain::MOVING_FARE;
use crate::simulation::storage::{
    flags::{FaultFlags, KernelFaults},
    layout::NO_ACTOR,
    tiles::CellMut,
};
use crate::simulation::system::{ITEM, Kernel, Partitioning, WORD};
use cubecl::tile::TileTensor;
use cubecl::tile::launch::AccumulateArg;

#[derive(CubeType, CubeLaunch)]
pub(super) struct IncomingClearInput {
    pub incoming: TileTensor<'static>,
    pub actors: u32,
}

pub(super) struct IncomingClearing;

#[cube]
impl Kernel for IncomingClearing {
    type Input = IncomingClearInput;

    fn execute(mut input: IncomingClearInput, space: &Partitioning) {
        let mut incoming = Words::of(&input.incoming.tile_mut(space), WORD);
        for group in space {
            for unit in &group {
                let actor = unit.origin(ITEM) as u32;
                if actor < input.actors {
                    incoming.set(actor, 0);
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct IncomingCountInput {
    pub requests: TileTensor<'static>,
    pub incoming: AccumulateArg<'static, u32>,
    pub actors: u32,
}

pub(super) struct IncomingCounting;

#[cube]
impl Kernel for IncomingCounting {
    type Input = IncomingCountInput;

    fn execute(mut input: IncomingCountInput, space: &Partitioning) {
        let requests = Words::of(&input.requests.tile(space), WORD);
        let mut incoming = Words::of(&input.incoming.tile_mut(space), WORD);
        for group in space {
            for unit in &group {
                let actor = unit.origin(ITEM) as u32;
                let destination =
                    KernelRequest::load(requests.get(actor)).destination(input.actors);
                if actor < input.actors && destination != NO_ACTOR {
                    incoming.set(destination, 1);
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct TransitionInput {
    pub state: TileTensor<'static>,
    pub actors: TileTensor<'static>,
    pub requests: TileTensor<'static>,
    pub incoming: TileTensor<'static>,
    pub control: Box<[u32]>,
    pub relocation: Relocation,
    pub count: u32,
}

pub(super) struct RegistryTransitions;

#[cube]
impl Kernel for RegistryTransitions {
    type Input = TransitionInput;

    fn execute(mut input: TransitionInput, space: &Partitioning) {
        let mut state = StateWords::new(
            Words::of(&input.state.tile_mut(space), WORD),
            input.relocation.state_stride,
        );
        let actors = ActorColumns::new(
            Words::of(&input.actors.tile(space), WORD),
            input.relocation.actor_stride,
        );
        let requests = Words::of(&input.requests.tile(space), WORD);
        let incoming = Words::of(&input.incoming.tile(space), WORD);
        let control: &mut [u32] = &mut input.control;
        for group in space {
            for unit in &group {
                let actor = unit.origin(ITEM) as u32;
                if actor < input.count {
                    let request = KernelRequest::load(requests.get(actor));
                    let mut faults = KernelFaults::none();
                    let received = times32(incoming.get(actor), MOVING_FARE);
                    let available =
                        plus(state.value(Field::Cash, actor), received).accumulate(&mut faults);
                    let moving_cost = select(
                        request.destination(input.count) != NO_ACTOR,
                        ticks(MOVING_FARE, 0),
                        zero(),
                    );
                    faults.insert(KernelFaults::when(
                        lt(available, moving_cost),
                        KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)),
                    ));
                    state.set(Field::Cash, actor, minus(available, moving_cost));
                    move_actor(&mut state, &actors, &requests, actor, &input.relocation);
                    if request.is(RequestKind::Expand) {
                        state.set(Field::PendingCapacity, actor, zero());
                    }
                    faults.record(control);
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct CapacityInput {
    pub actors: TileTensor<'static>,
    pub requests: TileTensor<'static>,
    pub output: TileTensor<'static>,
    pub words: u32,
    pub count: u32,
}

pub(super) struct CapacityPatching;

#[cube]
impl Kernel for CapacityPatching {
    type Input = CapacityInput;

    fn execute(mut input: CapacityInput, space: &Partitioning) {
        let actors = Words::of(&input.actors.tile(space), ITEM);
        let requests = Words::of(&input.requests.tile(space), WORD);
        let output = input.output.tile_mut(space);
        for group in space {
            for unit in &group {
                let index = unit.origin(ITEM) as u32;
                if index < input.words {
                    let request = KernelRequest::load(requests.get(index % input.count));
                    let value = actors.get(index);
                    let field = index / input.count;
                    let capacity = field == comptime!(A::CAPACITY as u32)
                        || (field == comptime!(A::GEOGRAPHIC_CAPACITY as u32) && value > 0);
                    let expanding = capacity && request.is(RequestKind::Expand);
                    CellMut::of(output.at(&unit))
                        .set(value + select(expanding, request.payload(), 0u32));
                }
            }
        }
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct ActorGrowthInput {
    pub actors: TileTensor<'static>,
    pub additions: TileTensor<'static>,
    pub output: TileTensor<'static>,
    pub words: u32,
    pub before: u32,
    pub added: u32,
}

pub(super) struct ActorGrowth;

#[cube]
impl Kernel for ActorGrowth {
    type Input = ActorGrowthInput;

    fn execute(mut input: ActorGrowthInput, space: &Partitioning) {
        let actors = Words::of(&input.actors.tile(space), WORD);
        let additions = Words::of(&input.additions.tile(space), WORD);
        let output = input.output.tile_mut(space);
        let before = input.before;
        let added = input.added;
        for group in space {
            for unit in &group {
                let index = unit.origin(ITEM) as u32;
                if index < input.words {
                    let count = before + added;
                    let actor = index % count;
                    let field = index / count;
                    let existing = actor < before;
                    let value = select(
                        existing,
                        actors.get(field * before + actor),
                        additions.get(field * added + actor - before),
                    );
                    CellMut::of(output.at(&unit)).set(value);
                }
            }
        }
    }
}
