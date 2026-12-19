use super::super::{
    PendingRecord, Relocation, move_actor,
    request::{KernelRequest, Request},
    views::{ActorColumns, StateWords},
};
use bad_econ_compute::system::Members;
use bad_econ_compute::{
    Device,
    storage::{
        flags::{FaultFlags, KernelFaults},
        layout::NO_ACTOR,
        rows::word_layout,
        segments::{Member, Segmented},
        tiles::Words,
        words::*,
    },
    system::{AsBufferArg, Tiling},
};
use bad_econ_core::{
    system,
    system::{Config, dispatch},
};
use bad_econ_domain::{Field, MOVING_FARE};
use bad_econ_economy::buffers::DeviceEconomy;
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::cmp::Ordering;

word_layout!(
    #[derive(Default)]
    struct MoveAccount {
        actor: u32 => ACTOR,
        earlier: u32 => EARLIER,
        later: u32 => LATER,
    }
);

struct MoveAccounts {
    rows: Vec<Option<MoveAccount>>,
}

impl MoveAccounts {
    fn of(&mut self, actor: u32) -> &mut MoveAccount {
        self.rows[actor as usize].get_or_insert(MoveAccount {
            actor,
            ..MoveAccount::default()
        })
    }
}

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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Settling {
    Apart,
    Together,
}

pub(super) struct SettlingRows {
    rows: Vec<Settling>,
}

impl SettlingRows {
    pub fn connected(
        actors: usize,
        requests: &[PendingRecord],
        selected: impl Iterator<Item = usize>,
    ) -> Self {
        let neighbors = Segmented::grouped(
            actors,
            requests
                .iter()
                .filter_map(Movement::of)
                .flat_map(|Movement { from, to }| {
                    [
                        Member {
                            group: from,
                            entry: to,
                        },
                        Member {
                            group: to,
                            entry: from,
                        },
                    ]
                }),
        );
        let mut settling = Self {
            rows: vec![Settling::Apart; actors],
        };
        let mut connected = selected
            .filter(|&actor| settling.join(actor) == Settling::Apart)
            .collect::<Vec<_>>();
        while let Some(actor) = connected.pop() {
            connected.extend(
                neighbors
                    .group(actor)
                    .iter()
                    .copied()
                    .filter(|&other| settling.join(other) == Settling::Apart),
            );
        }
        settling
    }

    fn join(&mut self, actor: usize) -> Settling {
        std::mem::replace(&mut self.rows[actor], Settling::Together)
    }

    pub fn rows(&self) -> Vec<usize> {
        self.rows
            .iter()
            .enumerate()
            .filter(|&(_, &settling)| settling == Settling::Together)
            .map(|(actor, _)| actor)
            .collect()
    }
}

pub(super) struct IndependentMoves {
    accounts: Option<CubeTensor>,
}

impl IndependentMoves {
    pub fn new(device: &Device, requests: &[PendingRecord], settling: &SettlingRows) -> Self {
        let mut accounts = MoveAccounts {
            rows: vec![None; settling.rows.len()],
        };
        for record in requests
            .iter()
            .filter(|record| settling.rows[record.actor as usize] == Settling::Apart)
        {
            match record.request.decode() {
                Request::Move(target) => {
                    accounts.of(record.actor);
                    let target = target as u32;
                    let receiver = accounts.of(target);
                    match record.actor.cmp(&target) {
                        Ordering::Less => receiver.earlier += 1,
                        Ordering::Equal | Ordering::Greater => receiver.later += 1,
                    }
                }
                Request::Arrive => {
                    accounts.of(record.actor);
                }
                _ => (),
            }
        }
        let accounts = accounts.rows.into_iter().flatten().collect::<Vec<_>>();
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
            dispatch::<_, MoveInput>(
                gpu.device,
                post_moves,
                Tiling::over(count, gpu.device.workgroup()),
                || MoveInputLaunch {
                    state: gpu.state.buffer_arg(),
                    actors: gpu.actors.buffer_arg(),
                    requests: requests.buffer_arg(),
                    accounts: accounts.buffer_arg(),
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
    state: Words,
    actors: Words,
    requests: Words,
    accounts: Words,
    control: Box<[u32]>,
    relocation: Relocation,
    count: u32,
}

#[system(threads)]
fn post_moves(input: Config<MoveInput>, members: Members) {
    let mut input = input.value;
    let mut state = StateWords::new(input.state, input.relocation.state_stride);
    let actors = ActorColumns::new(input.actors, input.relocation.actor_stride);
    let requests = input.requests;
    let accounts = input.accounts;
    let control: &mut [u32] = &mut input.control;
    if members.item < input.count {
        let account = accounts.window(members.item * comptime!(MoveAccount::WORDS as u32));
        let actor = account.get(comptime!(MoveAccount::ACTOR as u32));
        let mut faults = KernelFaults::none();
        let available = plus(
            state.value(Field::Cash, actor),
            times32(
                account.get(comptime!(MoveAccount::EARLIER as u32)),
                MOVING_FARE,
            ),
        )
        .accumulate(&mut faults);
        let cost = ticks(
            select(
                KernelRequest::load(requests.get(actor)).destination(input.relocation.actors)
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
            times32(
                account.get(comptime!(MoveAccount::LATER as u32)),
                MOVING_FARE,
            ),
        )
        .accumulate(&mut faults);
        state.set(Field::Cash, actor, total);
        move_actor(&mut state, &actors, &requests, actor, &input.relocation);
        faults.record(control);
    }
}
