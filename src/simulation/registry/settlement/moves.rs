use super::super::{
    PendingRecord, move_actor,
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
    system::AsBufferArg,
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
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
                match record.actor < target {
                    true => receiver.earlier += 1,
                    false => receiver.later += 1,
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
            post_moves::launch(
                &gpu.device.client,
                gpu.device
                    .count(accounts.meta.num_elements() / MoveAccount::WORDS),
                CubeDim::new_1d(gpu.device.workgroup),
                gpu.state.buffer_arg(),
                gpu.actors.buffer_arg(),
                gpu.config.launch(),
                requests.buffer_arg(),
                accounts.buffer_arg(),
                control.buffer_arg(),
                day,
            );
        }
    }
}

#[cube(launch)]
fn post_moves(
    state: &mut [u32],
    actors: &[u32],
    config: &EconomyConfig,
    requests: &[u32],
    accounts: &[u32],
    control: &[Atomic<u32>],
    day: u32,
) {
    let base = ABSOLUTE_POS * comptime!(MoveAccount::WORDS);
    if base < accounts.len() {
        let account = RecordView::at(accounts, base);
        let actor = account.number(MoveAccount::ACTOR);
        let earlier = account.number(MoveAccount::EARLIER);
        let later = account.number(MoveAccount::LATER);
        let mut economy = EconomyView::new(state, actors, config);
        let cash = economy.ledger.value(Field::Cash, actor);
        let available = plus(cash, times32(earlier, 100)).record(control);
        let cost = ticks(
            select(
                KernelRequest::load(requests[actor as usize]).is(RequestKind::Move),
                100u32,
                0u32,
            ),
            0,
        );
        if lt(available, cost) {
            KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)).record(control);
        }
        let remaining = minus(available, cost);
        let total = plus(remaining, times32(later, 100)).record(control);
        economy.ledger.set(Field::Cash, actor, total);
        move_actor(&mut economy, requests, actor, day);
    }
}
