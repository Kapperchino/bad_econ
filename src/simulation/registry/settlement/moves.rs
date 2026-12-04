use super::super::{
    MOVING_COST, PendingRecord, move_actor,
    request::{KernelRequest, RequestKind},
};
use crate::domain::Field;
use crate::simulation::{
    Device, DeviceEconomy,
    economy::configuration::EconomyConfig,
    storage::{
        flags::{FaultFlags, KernelFaults},
        rows::{RecordView, word_layout},
        state::{EconomyView, ReadLedger, ReadLedgerExpand},
        words::*,
    },
    system::{AsBufferArg, Kernel, System},
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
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
        for movement in requests
            .iter()
            .filter(|record| record.request.is(RequestKind::Move))
        {
            let from = movement.actor as usize;
            let to = movement.request.target();
            neighbors.entry(from).or_default().push(to);
            neighbors.entry(to).or_default().push(from);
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
        for record in requests.iter().filter(|record| {
            matches!(
                record.request.kind(),
                Some(RequestKind::Move | RequestKind::Arrive)
            ) && !settlement.contains(&(record.actor as usize))
        }) {
            accounts.entry(record.actor).or_default().actor = record.actor;
            if record.request.is(RequestKind::Move) {
                let target = record.request.target() as u32;
                let receiver = accounts.entry(target).or_default();
                receiver.actor = target;
                match record.actor.cmp(&target) {
                    Ordering::Less => receiver.earlier += 1,
                    Ordering::Equal | Ordering::Greater => receiver.later += 1,
                }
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
            MovePosting::launch_elements(
                gpu.device,
                accounts.meta.num_elements() / MoveAccount::WORDS,
                MoveInputLaunch {
                    state: gpu.state.buffer_arg(),
                    actors: gpu.actors.buffer_arg(),
                    config: gpu.config.launch(),
                    requests: requests.buffer_arg(),
                    accounts: accounts.buffer_arg(),
                    control: control.buffer_arg(),
                    day,
                },
            );
        }
    }
}

#[derive(CubeType, CubeLaunch)]
struct MoveInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    config: EconomyConfig,
    requests: Box<[u32]>,
    accounts: Box<[u32]>,
    control: Box<[Atomic<u32>]>,
    day: u32,
}

struct MovePosting;

#[cube]
impl Kernel for MovePosting {
    type Input = MoveInput;

    fn execute(mut input: MoveInput) {
        let base = ABSOLUTE_POS * comptime!(MoveAccount::WORDS);
        if base < input.accounts.len() {
            let control: &[Atomic<u32>] = &input.control;
            let requests: &[u32] = &input.requests;
            let account = RecordView::at(&input.accounts, base);
            let actor = account.number(MoveAccount::ACTOR);
            let earlier = account.number(MoveAccount::EARLIER);
            let later = account.number(MoveAccount::LATER);
            let mut economy = EconomyView::new(&mut input.state, &input.actors, &input.config);
            let cash = economy.ledger.value(Field::Cash, actor);
            let available = plus(cash, times32(earlier, MOVING_COST)).record(control);
            let cost = ticks(
                select(
                    KernelRequest::load(requests[actor as usize]).is(RequestKind::Move),
                    MOVING_COST,
                    0u32,
                ),
                0,
            );
            if lt(available, cost) {
                KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)).record(control);
            }
            let remaining = minus(available, cost);
            let total = plus(remaining, times32(later, MOVING_COST)).record(control);
            economy.ledger.set(Field::Cash, actor, total);
            move_actor(&mut economy, requests, actor, input.day);
        }
    }
}
