use super::super::*;
use crate::simulation::parallel::{
    search::{Midpoint, SortedProbe, SortedProbeExpand, partition_point},
    sort::{BitonicStep, BitonicStepExpand, MergeRun, bitonic_network},
};

#[cube]
fn rotated_precedes(
    other_key: u32,
    other_item: u32,
    key: u32,
    item: u32,
    count: u32,
    rotation: u32,
) -> bool {
    let priority = (item + count - rotation) % max(count, 1);
    let other_priority = (other_item + count - rotation) % max(count, 1);
    other_key < key || (other_key == key && other_priority < priority)
}

#[derive(CubeType)]
struct RotatedLanes {
    keys: Shared<[u32]>,
    items: Shared<[u32]>,
    key: u32,
    item: u32,
    count: u32,
    rotation: u32,
    lane: usize,
}

#[cube]
impl BitonicStep for RotatedLanes {
    fn exchange(&mut self, width: u32, stride: u32, members: &Members) {
        let other = (members.unit ^ stride) as usize;
        let other_key = self.keys[other];
        let other_item = self.items[other];
        let precedes = rotated_precedes(
            other_key,
            other_item,
            self.key,
            self.item,
            self.count,
            self.rotation,
        );
        let lower = (members.unit & width == 0) == (members.unit & stride == 0);
        if precedes == lower {
            self.key = other_key;
            self.item = other_item;
        }
        sync_cube();
        self.keys[self.lane] = self.key;
        self.items[self.lane] = self.item;
    }
}

#[derive(CubeType)]
struct RotatedOrder<'a> {
    scratch: &'a Words,
    source: u32,
    count: u32,
    rotation: u32,
    key: u32,
    item: u32,
}

#[cube]
impl<'a> SortedProbe for RotatedOrder<'a> {
    fn precedes(&self, index: u32) -> bool {
        let sorted = SortedOrders::new(self.source, self.count);
        let other_key = self.scratch.get(sorted.peer(index));
        let other_item = self.scratch.get(sorted.buyer(index));
        let rotation = self.rotation % max(self.count, 1);
        rotated_precedes(
            other_key, other_item, self.key, self.item, self.count, rotation,
        )
    }
}

#[cube]
fn rotated_rank<'a>(
    scratch: &'a Words,
    source: u32,
    count: u32,
    rotation: u32,
    key: u32,
    item: u32,
    run: &MergeRun,
) -> u32 {
    let order = RotatedOrder::<'a> {
        scratch,
        source,
        count,
        rotation,
        key,
        item,
    };
    partition_point::<RotatedOrder<'a>>(&order, run.start, run.stop, comptime!(Midpoint::Sum))
}

#[derive(CubeType)]
pub(in crate::simulation::economy) struct GroupedOrders<'a> {
    proposals: &'a mut Words,
    scratch: &'a mut Words,
    control: &'a [Atomic<u32>],
    parameters: &'a EconomyParameters,
}

#[cube]
impl<'a> GroupedOrders<'a> {
    pub(in crate::simulation::economy) fn new(
        proposals: &'a mut Words,
        scratch: &'a mut Words,
        control: &'a [Atomic<u32>],
        parameters: &'a EconomyParameters,
    ) -> Self {
        GroupedOrders::<'a> {
            proposals,
            scratch,
            control,
            parameters,
        }
    }

    pub(in crate::simulation::economy) fn dispatch(
        &mut self,
        economy: &mut EconomyView<'_>,
        #[comptime] stage: EconomyStage,
        id: u32,
        members: &Members,
    ) {
        match comptime!(stage) {
            EconomyStage::GroupInitialize => self.initialize(id, members),
            EconomyStage::GroupSort => self.sort(id, members),
            EconomyStage::GroupMerge => self.merge(id),
            EconomyStage::SettleInputTile => self.settle_input_tile(economy, members),
            EconomyStage::GroupExecute => self.execute(economy, id, comptime!(stage)),
            EconomyStage::GroupRemainder => self.fill_remainder(economy, id),
            _ => (),
        }
    }

    fn initialize(&mut self, id: u32, members: &Members) {
        let control = self.control;
        let parameters = self.parameters;
        let count = parameters.count;
        let mut peer = no_actor();
        if id < count {
            peer = self
                .proposals
                .get(proposal_word(parameters.offset + id, ProposalLayout::ACTOR));
            KernelEventStatus::new(comptime!(EventStatus::Inactive)).store(
                &mut self.scratch,
                scratch_slot(ScratchRegion::Statuses, count, id),
            );
        }
        let prefix = parallel::prefix_sum::<u32>(u32::cast_from(peer != NO_ACTOR), members);
        let mut first = Shared::<u32>::new();
        if members.unit == 0 {
            *first = control[CONSTRUCTED_EVENTS_WORD].fetch_add(prefix.total);
        }
        sync_cube();
        if peer != NO_ACTOR {
            let slot = *first + prefix.inclusive - 1;
            self.scratch
                .set(scratch_slot(ScratchRegion::Peers, count, slot), peer);
            self.scratch
                .set(scratch_slot(ScratchRegion::Buyers, count, slot), id);
        }
    }

    fn sort(&mut self, id: u32, members: &Members) {
        let control = self.control;
        let parameters = self.parameters;
        let count = parameters.count;
        let active = orders::active(control, parameters);
        let lane = members.unit as usize;
        let mut keys = Shared::<[u32]>::new_slice(256usize);
        let mut items = Shared::<[u32]>::new_slice(256usize);
        let mut key = no_actor();
        let mut item = 0u32;
        if id < active {
            key = self
                .scratch
                .get(scratch_slot(ScratchRegion::Peers, count, id));
            item = self
                .scratch
                .get(scratch_slot(ScratchRegion::Buyers, count, id));
        }
        keys[lane] = key;
        items[lane] = item;
        sync_cube();
        let mut lanes = RotatedLanes {
            keys,
            items,
            key,
            item,
            count,
            rotation: parameters.settlement_rotation % max(count, 1),
            lane,
        };
        bitonic_network::<RotatedLanes>(&mut lanes, members.width, members);
        if id < active {
            self.scratch
                .set(scratch_slot(ScratchRegion::Peers, count, id), lanes.key);
            self.scratch
                .set(scratch_slot(ScratchRegion::Buyers, count, id), lanes.item);
        }
    }

    fn merge(&mut self, id: u32) {
        let control = self.control;
        let parameters = self.parameters;
        let count = parameters.count;
        let active = orders::active(control, parameters);
        if id < active {
            let source = parameters.sort_source;
            let destination = alternate_source(source, count);
            let run = MergeRun::new(id, parameters.sort_width, active);
            let sorted = SortedOrders::new(source, count);
            let key = self.scratch.get(sorted.peer(id));
            let item = self.scratch.get(sorted.buyer(id));
            let low = rotated_rank(
                &*self.scratch,
                source,
                count,
                parameters.settlement_rotation,
                key,
                item,
                &run,
            );
            let merged = SortedOrders::new(destination, count);
            let target = run.target(low);
            self.scratch.set(merged.peer(target), key);
            self.scratch.set(merged.buyer(target), item);
        }
    }

    fn execute(&mut self, economy: &mut EconomyView<'_>, id: u32, #[comptime] stage: EconomyStage) {
        let control = self.control;
        let parameters = self.parameters;
        let range = id;
        let count = parameters.count;
        let active_count = orders::active(control, parameters);
        let mut invocation = id;
        if comptime!(parameters.discovery == Discovery::Indexed) {
            invocation = active_count;
            if id < control[RANGE_SLOTS_WORD].load() {
                invocation = self
                    .scratch
                    .get(scratch_slot(ScratchRegion::RangeStarts, count, id));
            }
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
                    PeerBalances::new(economy, parameters, key, &*self.proposals, control);
                let opening_stock = peer.available_stock();
                let remainder = comptime!(
                    stage == EconomyStage::GroupExecute
                        && parameters.discovery == Discovery::Indexed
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
                                comptime!(EventStorage::Local),
                            );
                            apply::<LocalWords>(&mut economy.ledger.words, &event, control, 0)
                                .store(
                                    &mut self.scratch,
                                    scratch_slot(ScratchRegion::Statuses, count, actor),
                                );
                        } else {
                            let prior = KernelEventStatus::load(
                                &mut self.scratch,
                                scratch_slot(ScratchRegion::Statuses, count, actor),
                            );
                            let status = peer.offer(
                                economy,
                                &mut self.proposals,
                                control,
                                parameters,
                                PeerOffer {
                                    actor: actor + parameters.offset,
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
                    control[orders::BREAD_FILLED_WORD].store(1);
                }
                control[PROGRESS_WORD].fetch_max(cursor - low);
                control[COMPLETED_WORD].fetch_add(cursor - low);
                peer.store(economy, parameters, key);
            }
        }
    }

    fn fill_remainder(&mut self, economy: &mut EconomyView<'_>, id: u32) {
        let control = self.control;
        let parameters = self.parameters;
        let count = parameters.count;
        if id < orders::active(control, parameters) {
            let sorted = SortedOrders::of(parameters);
            let key = self.scratch.get(sorted.peer(id));
            if id
                >= self
                    .scratch
                    .get(scratch_slot(ScratchRegion::FILL_CURSORS, count, key))
            {
                let actor = self.scratch.get(sorted.buyer(id));
                let prior = KernelEventStatus::load(
                    &mut self.scratch,
                    scratch_slot(ScratchRegion::Statuses, count, actor),
                );
                let mut peer =
                    PeerBalances::new(economy, parameters, key, &*self.proposals, control);
                peer.offer(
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

    fn settle_input_tile(&mut self, economy: &mut EconomyView<'_>, members: &Members) {
        let orders = orders::active(self.control, self.parameters);
        if self.control[LATCH_WORD].load() == 0 {
            let mut slot = members.unit;
            while slot < orders {
                actor_settlement(
                    economy,
                    &mut self.proposals,
                    &mut self.scratch,
                    self.control,
                    self.parameters,
                    slot,
                    comptime!(Posting::CheckActor),
                );
                slot += members.width;
            }
            sync_storage();
            let mut slot = members.unit;
            while slot < orders {
                self.execute(economy, slot, comptime!(EconomyStage::SettleInputTile));
                slot += members.width;
            }
            sync_storage();
            if members.unit == 0 {
                self.control[LATCH_WORD]
                    .store(self.control[crate::simulation::storage::flags::FAULT_WORD].load());
            }
            sync_storage();
            if self.control[LATCH_WORD].load() == 0 {
                let mut slot = members.unit;
                while slot < orders {
                    actor_settlement(
                        economy,
                        &mut self.proposals,
                        &mut self.scratch,
                        self.control,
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
