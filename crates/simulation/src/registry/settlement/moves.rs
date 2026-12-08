use super::super::{
    PendingRecord, Relocation, move_actor,
    request::{KernelRequest, Request},
    views::{ActorColumns, StateWords},
};
use bad_econ_compute::system::{ITEM, ITEM_WORD, WORD};
use bad_econ_compute::{
    Device,
    storage::{
        flags::{FaultFlags, KernelFaults},
        layout::NO_ACTOR,
        rows::word_layout,
        tiles::{Row, Words},
        words::*,
    },
    system::{AsBufferArg, Kernel, Partitioning, System, Tiling},
};
use bad_econ_domain::{Field, MOVING_FARE};
use bad_econ_economy::buffers::DeviceEconomy;
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use cubecl::tile::TileTensor;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};

word_layout!(
    #[derive(Default)]
    struct MoveAccount {
        actor: u32 => ACTOR,
        earlier: u32 => EARLIER,
        later: u32 => LATER,
    }
);

struct Movement {
    from: usize,
    to: usize,
}

impl Movement {
    fn of(record: &PendingRecord) -> Option<Self> {
        match record.request.decode() {
            Request::Move(to) => Some(Self {
                from: record.actor as usize,
                to,
            }),
            _ => None,
        }
    }
}

pub(super) struct IndependentMoves {
    accounts: Option<CubeTensor>,
}

impl IndependentMoves {
    pub fn new(
        device: &Device,
        requests: &[PendingRecord],
        settlement: &mut BTreeSet<usize>,
    ) -> Self {
        let mut neighbors = HashMap::<usize, Vec<usize>>::new();
        for movement in requests.iter().filter_map(Movement::of) {
            neighbors
                .entry(movement.from)
                .or_default()
                .push(movement.to);
            neighbors
                .entry(movement.to)
                .or_default()
                .push(movement.from);
        }
        let mut connected = settlement.iter().copied().collect::<Vec<_>>();
        while let Some(actor) = connected.pop() {
            for &other in neighbors.get(&actor).into_iter().flatten() {
                if settlement.insert(other) {
                    connected.push(other);
                }
            }
        }

        let mut accounts = BTreeMap::<u32, MoveAccount>::new();
        for record in requests
            .iter()
            .filter(|record| !settlement.contains(&(record.actor as usize)))
        {
            match record.request.decode() {
                Request::Move(target) => {
                    accounts.entry(record.actor).or_default().actor = record.actor;
                    let target = target as u32;
                    let receiver = accounts.entry(target).or_default();
                    receiver.actor = target;
                    match record.actor.cmp(&target) {
                        Ordering::Less => receiver.earlier += 1,
                        Ordering::Equal | Ordering::Greater => receiver.later += 1,
                    }
                }
                Request::Arrive => {
                    accounts.entry(record.actor).or_default().actor = record.actor;
                }
                _ => (),
            }
        }
        let accounts = accounts.into_values().collect::<Vec<_>>();
        Self {
            accounts: (!accounts.is_empty()).then(|| device.record_tensor(&accounts)),
        }
    }

    pub fn apply(
        &self,
        gpu: DeviceEconomy<'_>,
        requests: &CubeTensor,
        control: &CubeTensor,
        day: u32,
    ) {
        if let Some(accounts) = &self.accounts {
            let count = accounts.meta.num_elements() / MoveAccount::WORDS;
            let state_words = gpu.state.meta.num_elements();
            let actor_words = gpu.actors.meta.num_elements();
            let request_words = requests.meta.num_elements();
            MovePosting::launch_tiled(
                gpu.device,
                Tiling::over(ITEM, count, gpu.device.workgroup())
                    .axis(ITEM_WORD, MoveAccount::WORDS)
                    .axis(WORD, state_words.max(actor_words).max(request_words)),
                |binder| MoveInputLaunch {
                    state: binder.bind(gpu.state, &[WORD], &[state_words]),
                    actors: binder.bind(gpu.actors, &[WORD], &[actor_words]),
                    requests: binder.bind(requests, &[WORD], &[request_words]),
                    accounts: binder.bind(
                        accounts,
                        &[ITEM, ITEM_WORD],
                        &[count, MoveAccount::WORDS],
                    ),
                    control: control.buffer_arg(),
                    relocation: Relocation::of(&gpu, day),
                    count: count as u32,
                },
            );
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct MoveInput {
    state: TileTensor<'static>,
    actors: TileTensor<'static>,
    requests: TileTensor<'static>,
    accounts: TileTensor<'static>,
    control: Box<[u32]>,
    relocation: Relocation,
    count: u32,
}

struct MovePosting;

#[cube]
impl Kernel for MovePosting {
    type Input = MoveInput;

    fn execute(mut input: MoveInput, space: &Partitioning) {
        let mut state = StateWords::new(
            Words::of(&input.state.tile_mut(space), WORD),
            input.relocation.state_stride,
        );
        let actors = ActorColumns::new(
            Words::of(&input.actors.tile(space), WORD),
            input.relocation.actor_stride,
        );
        let requests = Words::of(&input.requests.tile(space), WORD);
        let accounts = input.accounts.tile(space);
        let control: &mut [u32] = &mut input.control;
        for group in space {
            for unit in &group {
                if (unit.origin(ITEM) as u32) < input.count {
                    let account = Row::of(&accounts.at(&unit), ITEM_WORD);
                    let actor = account.number(MoveAccount::ACTOR);
                    let mut faults = KernelFaults::none();
                    let available = plus(
                        state.value(Field::Cash, actor),
                        times32(account.number(MoveAccount::EARLIER), MOVING_FARE),
                    )
                    .accumulate(&mut faults);
                    let cost = ticks(
                        select(
                            KernelRequest::load(requests.get(actor))
                                .destination(input.relocation.actors)
                                != NO_ACTOR,
                            MOVING_FARE,
                            0u32,
                        ),
                        0,
                    );
                    faults.insert(KernelFaults::when(
                        lt(available, cost),
                        KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)),
                    ));
                    let total = plus(
                        minus(available, cost),
                        times32(account.number(MoveAccount::LATER), MOVING_FARE),
                    )
                    .accumulate(&mut faults);
                    state.set(Field::Cash, actor, total);
                    move_actor(&mut state, &actors, &requests, actor, &input.relocation);
                    faults.record(control);
                }
            }
        }
    }
}
