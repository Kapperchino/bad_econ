use super::request::{KernelRequest, RequestKind};
use super::views::{ActorColumns, StateWords};
use super::*;
use bad_econ_compute::storage::{
    flags::{FaultFlags, KernelFaults},
    layout::NO_ACTOR,
};
use bad_econ_compute::system::Members;
use bad_econ_core::{system, system::Config};
use bad_econ_domain::MOVING_FARE;

#[derive(CubeType, CubeLaunch)]
pub(super) struct IncomingClearInput {
    pub incoming: Words,
    pub actors: u32,
}

#[system(threads)]
pub(super) fn clear_incoming(input: Config<IncomingClearInput>, members: Members) {
    let mut input = input.value;
    let mut incoming = input.incoming;
    let actor = members.item;
    if actor < input.actors {
        incoming.set(actor, 0);
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct IncomingCountInput {
    pub requests: Words,
    pub incoming: Box<[Atomic<u32>]>,
    pub actors: u32,
}

#[system(threads)]
pub(super) fn count_incoming(input: Config<IncomingCountInput>, members: Members) {
    let mut input = input.value;
    let requests = input.requests;
    let actor = members.item;
    let destination = KernelRequest::load(requests.get(actor)).destination(input.actors);
    if actor < input.actors && destination != NO_ACTOR {
        input.incoming[destination as usize].fetch_add(1);
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct TransitionInput {
    pub state: Words,
    pub actors: Words,
    pub requests: Words,
    pub incoming: Words,
    pub control: Box<[u32]>,
    pub relocation: Relocation,
}

#[system(threads)]
pub(super) fn apply_transitions(input: Config<TransitionInput>, members: Members) {
    let mut input = input.value;
    let mut state = StateWords::new(input.state, input.relocation.state_stride);
    let actors = ActorColumns::new(input.actors, input.relocation.actor_stride);
    let requests = input.requests;
    let incoming = input.incoming;
    let control: &mut [u32] = &mut input.control;
    let actor = members.item;
    if actor < input.relocation.actors {
        let request = KernelRequest::load(requests.get(actor));
        let mut faults = KernelFaults::none();
        let received = times32(incoming.get(actor), MOVING_FARE);
        let available = plus(state.value(Field::Cash, actor), received).accumulate(&mut faults);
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

#[derive(CubeType, CubeLaunch)]
pub(super) struct CapacityInput {
    pub actors: Words,
    pub requests: Words,
    pub output: Words,
    pub words: u32,
    pub count: u32,
}

#[system(threads)]
pub(super) fn patch_capacities(input: Config<CapacityInput>, members: Members) {
    let mut input = input.value;
    let actors = input.actors;
    let requests = input.requests;
    let mut output = input.output;
    let index = members.item;
    if index < input.words {
        let request = KernelRequest::load(requests.get(index % input.count));
        let value = actors.get(index);
        let field = index / input.count;
        let capacity = field == comptime!(A::CAPACITY as u32)
            || (field == comptime!(A::GEOGRAPHIC_CAPACITY as u32) && value > 0);
        let expanding = capacity && request.is(RequestKind::Expand);
        output.set(
            members.item,
            value + select(expanding, request.payload(), 0u32),
        );
    }
}

#[derive(CubeType, CubeLaunch)]
pub(super) struct ActorGrowthInput {
    pub actors: Words,
    pub additions: Words,
    pub output: Words,
    pub words: u32,
    pub before: u32,
    pub added: u32,
}

#[system(threads)]
pub(super) fn append_actors(input: Config<ActorGrowthInput>, members: Members) {
    let mut input = input.value;
    let actors = input.actors;
    let additions = input.additions;
    let mut output = input.output;
    let before = input.before;
    let added = input.added;
    let index = members.item;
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
        output.set(members.item, value);
    }
}
