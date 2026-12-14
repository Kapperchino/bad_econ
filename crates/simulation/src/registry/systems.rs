use super::request::{KernelRequest, RequestKind};
use super::views::{ActorColumns, StateWords};
use super::*;
use bad_econ_compute::storage::{
    flags::{FaultFlags, KernelFaults},
    layout::NO_ACTOR,
    tiles::CellMut,
};
use bad_econ_compute::system::{ITEM, Partitioning, WORD};
use bad_econ_core::{system, system::Config};
use bad_econ_domain::MOVING_FARE;
use cubecl::tile::TileTensor;
use cubecl::tile::launch::AccumulateArg;

#[derive(CubeType, CubeLaunch)]
pub(super) struct IncomingClearInput {
    pub incoming: TileTensor<'static>,
    pub actors: u32,
}

#[system(raw)]
pub(super) fn clear_incoming(input: Config<IncomingClearInput>, space: &Partitioning) {
    let mut input = input.value;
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

#[derive(CubeType, CubeLaunch)]
pub(super) struct IncomingCountInput {
    pub requests: TileTensor<'static>,
    pub incoming: AccumulateArg<'static, u32>,
    pub actors: u32,
}

#[system(raw)]
pub(super) fn count_incoming(input: Config<IncomingCountInput>, space: &Partitioning) {
    let mut input = input.value;
    let requests = Words::of(&input.requests.tile(space), WORD);
    let mut incoming = Words::of(&input.incoming.tile_mut(space), WORD);
    for group in space {
        for unit in &group {
            let actor = unit.origin(ITEM) as u32;
            let destination = KernelRequest::load(requests.get(actor)).destination(input.actors);
            if actor < input.actors && destination != NO_ACTOR {
                incoming.set(destination, 1);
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
}

#[system(raw)]
pub(super) fn apply_transitions(input: Config<TransitionInput>, space: &Partitioning) {
    let mut input = input.value;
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
            if actor < input.relocation.actors {
                let request = KernelRequest::load(requests.get(actor));
                let mut faults = KernelFaults::none();
                let received = times32(incoming.get(actor), MOVING_FARE);
                let available =
                    plus(state.value(Field::Cash, actor), received).accumulate(&mut faults);
                let moving_cost = select(
                    request.destination(input.relocation.actors) != NO_ACTOR,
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

#[derive(CubeType, CubeLaunch)]
pub(super) struct CapacityInput {
    pub actors: TileTensor<'static>,
    pub requests: TileTensor<'static>,
    pub output: TileTensor<'static>,
    pub words: u32,
    pub count: u32,
}

#[system(raw)]
pub(super) fn patch_capacities(input: Config<CapacityInput>, space: &Partitioning) {
    let mut input = input.value;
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

#[derive(CubeType, CubeLaunch)]
pub(super) struct ActorGrowthInput {
    pub actors: TileTensor<'static>,
    pub additions: TileTensor<'static>,
    pub output: TileTensor<'static>,
    pub words: u32,
    pub before: u32,
    pub added: u32,
}

#[system(raw)]
pub(super) fn append_actors(input: Config<ActorGrowthInput>, space: &Partitioning) {
    let mut input = input.value;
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
