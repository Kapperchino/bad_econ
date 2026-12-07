#![allow(
    clippy::needless_borrow,
    reason = "cubecl expands a &mut field argument through into(), which cannot move the reference"
)]
use super::super::*;
use super::batch::{Evidence, record_evidence};
use crate::simulation::economy::flags;

#[derive(CubeType)]
pub(crate) struct GroupedOrders<'a> {
    proposals: &'a mut Words,
    scratch: &'a mut Words,
    parameters: &'a EconomyParameters,
}

#[cube]
impl<'a> GroupedOrders<'a> {
    pub(crate) fn new(
        proposals: &'a mut Words,
        scratch: &'a mut Words,
        parameters: &'a EconomyParameters,
    ) -> Self {
        GroupedOrders::<'a> {
            proposals,
            scratch,
            parameters,
        }
    }

    pub(crate) fn dispatch(
        &mut self,
        control: &mut [u32],
        tables: &mut MarketTables,
        economy: &mut EconomyView<'_>,
        #[comptime] stage: EconomyStage,
        id: u32,
        members: &Members,
    ) {
        match comptime!(stage) {
            EconomyStage::SettleInputTile => {
                self.settle_input_tile(control, tables, economy, members)
            }
            EconomyStage::GroupExecute => {
                let completed = self.execute(tables, control, economy, id, comptime!(stage));
                if id < self.parameters.count {
                    record_evidence(&mut self.scratch, self.parameters.count, id, completed);
                }
            }
            EconomyStage::GroupRemainder => self.fill_remainder(control, tables, economy, id),
            _ => (),
        }
    }

    pub(crate) fn execute_job(
        &mut self,
        tables: &mut MarketTables,
        control: &mut [u32],
        economy: &mut EconomyView<'_>,
        job: u32,
    ) -> u32 {
        self.execute(
            tables,
            control,
            economy,
            job,
            comptime!(EconomyStage::GroupExecute),
        )
    }

    fn execute(
        &mut self,
        tables: &mut MarketTables,
        control: &mut [u32],
        economy: &mut EconomyView<'_>,
        id: u32,
        #[comptime] stage: EconomyStage,
    ) -> u32 {
        let parameters = self.parameters;
        let range = id;
        let count = parameters.count;
        let active_count = orders::active(&*control);
        let mut completed = 0u32;
        let mut invocation = active_count;
        if id < control[RANGE_SLOTS_WORD] {
            invocation = self
                .scratch
                .get(scratch_slot(ScratchRegion::RangeStarts, count, id));
        }
        let id = invocation;
        if id < active_count {
            let sorted = SortedOrders::of(parameters);
            let key = self.scratch.get(sorted.peer(id));
            let mut first = id == 0;
            if id > 0 {
                first = self.scratch.get(sorted.peer(id - 1)) != key;
            }
            if first {
                let low = id;
                let mut cursor = low;
                let mut active = true;
                let mut event = LocalWords::new(EVENT_WORDS);
                let mut peer =
                    PeerBalances::new(tables, economy, parameters, key, &*self.proposals, control);
                let opening_stock = peer.available_stock();
                let remainder = comptime!(
                    stage == EconomyStage::GroupExecute
                        && matches!(
                            parameters.market,
                            MarketFlag::Household | MarketFlag::Input(InputMarket::Flour)
                        )
                );
                let deferred = remainder
                    && (comptime!(parameters.market == MarketFlag::Household)
                        || pricing::shop(&economy.ledger, key));
                if deferred {
                    active = !equal(opening_stock, zero());
                }
                while cursor < active_count && active {
                    active = self.scratch.get(sorted.peer(cursor)) == key;
                    if active {
                        let actor = self.scratch.get(sorted.buyer(cursor));
                        if comptime!(
                            parameters.market == MarketFlag::Payroll
                                || parameters.market == MarketFlag::Distribution
                        ) {
                            construct(
                                economy,
                                &mut self.proposals,
                                &mut event,
                                control,
                                parameters,
                                actor,
                            );
                            apply(&mut economy.ledger.words, &event, control).store(
                                &mut self.scratch,
                                scratch_slot(ScratchRegion::Statuses, count, actor),
                            );
                        } else {
                            let prior = KernelEventStatus::load(
                                &*self.scratch,
                                scratch_slot(ScratchRegion::Statuses, count, actor),
                            );
                            let status = peer.offer(
                                tables,
                                economy,
                                &mut self.proposals,
                                control,
                                parameters,
                                PeerOffer {
                                    actor,
                                    peer: key,
                                    status: prior,
                                },
                            );
                            status.store(
                                &mut self.scratch,
                                scratch_slot(ScratchRegion::Statuses, count, actor),
                            );
                        }
                        cursor += 1;
                        if deferred {
                            active = !equal(peer.available_stock(), zero());
                        }
                    }
                }
                if remainder {
                    self.scratch.set(
                        scratch_slot(ScratchRegion::FILL_CURSORS, count, key),
                        cursor,
                    );
                    cursor = low
                        + self
                            .scratch
                            .get(scratch_slot(ScratchRegion::RangeLengths, count, range));
                }
                if comptime!(parameters.market == MarketFlag::Household)
                    && lt(peer.available_stock(), opening_stock)
                {
                    control[flags::BREAD_FILLED_WORD] = 1;
                }
                completed = cursor - low;
                peer.store(economy, parameters, key);
            }
        }
        completed
    }

    fn fill_remainder(
        &mut self,
        control: &mut [u32],
        tables: &mut MarketTables,
        economy: &mut EconomyView<'_>,
        id: u32,
    ) {
        let parameters = self.parameters;
        let count = parameters.count;
        if id < orders::active(&*control) {
            let sorted = SortedOrders::of(parameters);
            let key = self.scratch.get(sorted.peer(id));
            if id
                >= self
                    .scratch
                    .get(scratch_slot(ScratchRegion::FILL_CURSORS, count, key))
            {
                let actor = self.scratch.get(sorted.buyer(id));
                let prior = KernelEventStatus::load(
                    &*self.scratch,
                    scratch_slot(ScratchRegion::Statuses, count, actor),
                );
                let mut peer =
                    PeerBalances::new(tables, economy, parameters, key, &*self.proposals, control);
                peer.offer(
                    tables,
                    economy,
                    &mut self.proposals,
                    control,
                    parameters,
                    PeerOffer {
                        actor,
                        peer: key,
                        status: prior,
                    },
                )
                .store(
                    &mut self.scratch,
                    scratch_slot(ScratchRegion::Statuses, count, actor),
                );
            }
        }
    }

    fn settle_input_tile(
        &mut self,
        control: &mut [u32],
        tables: &mut MarketTables,
        economy: &mut EconomyView<'_>,
        members: &Members,
    ) {
        let orders = orders::active(&*control);
        if control[LATCH_WORD] == 0 {
            let mut slot = members.unit;
            while slot < orders {
                actor_settlement(
                    tables,
                    economy,
                    &mut self.proposals,
                    &mut self.scratch,
                    control,
                    self.parameters,
                    slot,
                    comptime!(Posting::CheckActor),
                );
                slot += members.width;
            }
            sync_storage();
            let mut evidence = Evidence::empty();
            let mut slot = members.unit;
            while slot < orders {
                evidence.add(self.execute(
                    tables,
                    control,
                    economy,
                    slot,
                    comptime!(EconomyStage::SettleInputTile),
                ));
                slot += members.width;
            }
            evidence.commit(control, members);
            sync_storage();
            if members.unit == 0 {
                control[LATCH_WORD] = KernelFaults::load(&*control).bits();
            }
            sync_storage();
            if control[LATCH_WORD] == 0 {
                let mut slot = members.unit;
                while slot < orders {
                    actor_settlement(
                        tables,
                        economy,
                        &mut self.proposals,
                        &mut self.scratch,
                        control,
                        self.parameters,
                        slot,
                        comptime!(Posting::ApplyActor),
                    );
                    slot += members.width;
                }
            }
        }
    }
}
