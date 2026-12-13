use super::booking::BookingQueue;
use super::*;
use crate::scratch::{TailSlot, block_slot, tail_slot};
use bad_econ_core::{system, system::Config};
use bad_econ_world::host::{Books, Control};

const QUEUE_RUN: u32 = 16;

#[system(threads)]
pub(super) fn queue_freight_bookings(
    books: Books,
    control: Control,
    market: Config<FreightMarket>,
    members: Members,
) {
    let mut settlement = FreightSettlement::open(books, control, market);
    if settlement.enabled() {
        QueueScatter::new(&settlement).run(&members);
    }
    match comptime!(settlement.market.fusion) {
        DispatchFusion::Fused => {
            if QueueScatter::new(&settlement).writer(&members) {
                queue_bookings(
                    &mut settlement.market.progress,
                    &settlement.control.words,
                    members.width,
                    settlement.market.share_chunks,
                    comptime!(settlement.market.execution),
                );
            }
        }
        DispatchFusion::Deferred => {}
    }
}

#[derive(CubeType)]
pub struct Staging {
    scratch: Words,
    progress: Box<[u32]>,
    actors: u32,
    count: u32,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[cube]
impl Staging {
    pub(super) fn of(input: &FreightSettlement) -> Staging {
        Staging {
            scratch: input.market.scratch.clone(),
            progress: input.market.progress.clone(),
            actors: input.books.config.actors,
            count: input.market.parameters.count,
            scan: comptime!(input.market.parameters.scan),
        }
    }

    pub(super) fn group_sum(&self, value: u32, members: &Members) -> u32 {
        parallel::scan_prefix(value, comptime!(self.scan), members).total
    }

    fn slot(&self, item: u32) -> u32 {
        scratch_slot(ScratchRegion::StagingA, self.count, item)
    }

    fn staged(&self, item: u32, domain: u32) -> u32 {
        let mut value = max_word();
        if item < domain {
            value = self.scratch.get(self.slot(item));
        }
        value
    }

    fn stage(&mut self, item: u32, value: u32) {
        let slot = self.slot(item);
        self.scratch.set(slot, value);
    }

    fn block_total(&self, block: u32) -> u32 {
        self.scratch.get(block_slot(0u32, self.count, block))
    }

    fn set_block_total(&mut self, block: u32, total: u32) {
        self.scratch.set(block_slot(0u32, self.count, block), total);
    }

    fn blocks_before(&self, block: u32, members: &Members) -> u32 {
        let mut before = 0u32;
        let mut previous = members.unit;
        while previous < block {
            before += self.block_total(previous);
            previous += members.width;
        }
        before
    }

    pub(super) fn tail(&self, #[comptime] slot: TailSlot) -> u32 {
        self.scratch.get(tail_slot(self.actors, slot))
    }

    pub(super) fn set_tail(&mut self, #[comptime] slot: TailSlot, value: u32) {
        self.scratch.set(tail_slot(self.actors, slot), value);
    }

    pub(super) fn emission(&self, group: u32) -> u32 {
        self.scratch.get(self.emission_slot(group))
    }

    pub(super) fn set_emission(&mut self, group: u32, total: u32) {
        let slot = self.emission_slot(group);
        self.scratch.set(slot, total);
    }

    fn emission_slot(&self, group: u32) -> u32 {
        scratch_slot(ScratchRegion::StagingB, self.count, group)
    }

    pub(super) fn count_queue(&mut self, item: u32, value: u32, limit: u32, members: &Members) {
        if members.item == 0 {
            self.set_tail(
                comptime!(Wave::Initial.origin()),
                self.progress[comptime!(Wave::Initial.progress())],
            );
        }
        if item < limit {
            self.stage(item, value);
        }
        let present = u32::cast_from(item < limit && value != u32::MAX);
        let total = self.group_sum(present, members);
        if members.unit == 0 {
            self.set_block_total(members.group, total);
        }
    }
}

#[derive(CubeType)]
pub(super) struct RetryQueue {
    staging: Staging,
    queue: BookingQueue,
    progress: Box<[u32]>,
    #[cube(comptime)]
    role: RetryRole,
}

#[cube]
impl RetryQueue {
    pub(super) fn of(input: &FreightSettlement, #[comptime] role: RetryRole) -> RetryQueue {
        RetryQueue {
            staging: Staging::of(input),
            queue: BookingQueue::of(input),
            progress: input.market.progress.clone(),
            role,
        }
    }

    pub(super) fn open(&mut self) {
        if comptime!(self.role == RetryRole::Stage) {
            self.staging.set_tail(
                comptime!(Wave::Retry.origin()),
                self.progress[comptime!(Wave::Retry.progress())],
            );
        }
    }

    pub(super) fn stage(&mut self, slot: u32, queued: u32) -> u32 {
        let mut staged = 0u32;
        if comptime!(self.role == RetryRole::Stage) {
            self.staging.stage(slot, queued);
            staged = u32::cast_from(queued != u32::MAX);
        }
        staged
    }

    pub(super) fn count(&mut self, retries: u32, members: &Members) {
        if comptime!(self.role == RetryRole::Stage) {
            let total = self.staging.group_sum(retries, members);
            if members.unit == 0 {
                self.staging.set_block_total(members.group, total);
            }
        }
    }

    pub(super) fn scatter(&mut self, chunk: u32, span: u32, chunks: u32, members: &Members) {
        if comptime!(self.role == RetryRole::Scatter) {
            let active = self.queue.active();
            let start = min(chunk * span, active);
            let end = min(start + span, active);
            let before = self.staging.blocks_before(chunk, members);
            let origin = self.staging.tail(comptime!(Wave::Retry.origin()));
            let mut base = origin + self.staging.group_sum(before, members);
            let mut step = start;
            while step < end {
                let slot = step + members.unit;
                let value = self.staging.staged(slot, end);
                let present = u32::cast_from(value != u32::MAX);
                let prefix = parallel::scan_prefix(present, comptime!(self.staging.scan), members);
                if present != 0 {
                    self.queue
                        .enqueue(comptime!(Wave::Retry), base + prefix.inclusive - 1, value);
                }
                base += prefix.total;
                step += members.width;
                sync_cube();
            }
            let writer = members.unit == 0 && chunk + 1 == chunks;
            if writer {
                self.progress[comptime!(Wave::Retry.progress())] = base;
            }
        }
    }
}

#[derive(CubeType)]
pub struct QueueScatter<'a> {
    parameters: &'a FreightParameters,
    control: Box<[u32]>,
    progress: Box<[u32]>,
    staging: Staging,
    queue: BookingQueue,
    #[cube(comptime)]
    fusion: DispatchFusion,
}

#[cube]
impl<'a> QueueScatter<'a> {
    pub(super) fn new(input: &'a FreightSettlement) -> Self {
        QueueScatter::<'a> {
            parameters: &input.market.parameters,
            control: input.control.words.clone(),
            progress: input.market.progress.clone(),
            staging: Staging::of(input),
            queue: BookingQueue::of(input),
            fusion: comptime!(input.market.fusion),
        }
    }

    fn domain(&self) -> u32 {
        self.parameters.active(&self.control)
    }

    fn initialized_groups(&self) -> u32 {
        match comptime!(self.fusion) {
            DispatchFusion::Deferred => u32::MAX.runtime(),
            DispatchFusion::Fused => {
                let base = comptime!(DispatchSlot::Initialize.progress_word() as u32);
                self.progress
                    [(base + comptime!(crate::dispatch::DispatchGroups::X as u32)) as usize]
                    * self.progress
                        [(base + comptime!(crate::dispatch::DispatchGroups::Y as u32)) as usize]
            }
        }
    }

    pub(super) fn run(&mut self, members: &Members) {
        if members.group < self.initialized_groups() {
            self.scatter(members.group, members);
        }
    }

    pub(super) fn writer(&self, members: &Members) -> bool {
        let span = members.width * QUEUE_RUN;
        let last = max(ceildiv(self.domain(), span), 1) - 1;
        members.unit == 0 && members.group == select(self.initialized_groups() > 0, last, 0u32)
    }

    fn scatter(&mut self, chunk: u32, members: &Members) {
        let domain = self.domain();
        let span = members.width * QUEUE_RUN;
        let start = min(chunk * span, domain);
        let end = min(start + span, domain);
        if start < end {
            self.scatter_range(start, end, domain, members);
        }
    }

    fn scatter_range(&mut self, start: u32, end: u32, domain: u32, members: &Members) {
        let before = self.staging.blocks_before(start / members.width, members);
        let origin = self.staging.tail(comptime!(Wave::Initial.origin()));
        let base = origin + self.staging.group_sum(before, members);
        let first = start + members.unit * QUEUE_RUN;
        let mut present = 0u32;
        #[unroll]
        for offset in 0..QUEUE_RUN {
            present += u32::cast_from(self.staging.staged(first + offset, end) != u32::MAX);
        }
        let prefix = parallel::scan_prefix(present, comptime!(self.parameters.scan), members);
        let mut slot = base + prefix.inclusive - present;
        #[unroll]
        for offset in 0..QUEUE_RUN {
            let value = self.staging.staged(first + offset, end);
            if value != u32::MAX {
                self.queue.enqueue(comptime!(Wave::Initial), slot, value);
                slot += 1;
            }
        }
        let writer = members.unit == 0 && end == domain;
        if writer {
            self.progress[comptime!(Wave::Initial.progress())] = base + prefix.total;
        }
    }
}
