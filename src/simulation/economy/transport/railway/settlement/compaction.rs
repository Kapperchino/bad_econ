use super::owners::ShareTotal;
use super::*;
use crate::simulation::storage::scratch::{block_slot, tail_slot};

const QUEUE_RUN: u32 = 16;
const CLAIM_ORIGIN: u32 = 34;

#[cube]
impl FreightSettlementTiles {
    pub(super) fn group_sum(&self, value: u32, members: &Members) -> u32 {
        parallel::scan_prefix(value, comptime!(self.parameters.scan), members).total
    }

    fn staging_slot(&self, item: u32) -> u32 {
        scratch_slot(ScratchRegion::StagingA, self.parameters.count, item)
    }

    fn staged_queue(&self, item: u32, domain: u32) -> u32 {
        let mut value = max_word();
        if item < domain {
            value = self.scratch.get(self.staging_slot(item));
        }
        value
    }

    fn queue_domain(&self, #[comptime] wave: Wave) -> u32 {
        match comptime!(wave) {
            Wave::Initial => self.parameters.active(&self.control),
            Wave::Retry => self.progress[comptime!(Wave::Initial.progress())],
        }
    }

    pub(super) fn count_queue(
        &mut self,
        #[comptime] wave: Wave,
        item: u32,
        value: u32,
        members: &Members,
    ) {
        let limit = self.queue_domain(wave);
        if members.item == 0 {
            self.scratch.set(
                tail_slot(self.config.actors, comptime!(wave.origin())),
                self.progress[comptime!(wave.progress())],
            );
        }
        if item < limit {
            let slot = self.staging_slot(item);
            self.scratch.set(slot, value);
        }
        let present = u32::cast_from(item < limit && value != u32::MAX);
        let total = self.group_sum(present, members);
        if members.unit == 0 {
            self.scratch.set(
                block_slot(0u32, self.parameters.count, members.group),
                total,
            );
        }
    }

    pub(super) fn queue_stage(&mut self, #[comptime] wave: Wave, members: &Members) {
        if members.group < self.initialized_groups() {
            self.queue_scatter(wave, members.group, members);
        }
    }

    fn initialized_groups(&self) -> u32 {
        match comptime!(self.fusion) {
            DispatchFusion::Deferred => u32::MAX.runtime(),
            DispatchFusion::Fused => {
                let base = comptime!((LEDGER_DISPATCH + INITIALIZE_DISPATCH) as u32);
                self.progress[(base + comptime!(orders::DispatchGroups::X as u32)) as usize]
                    * self.progress[(base + comptime!(orders::DispatchGroups::Y as u32)) as usize]
            }
        }
    }

    pub(super) fn queue_writer(&self, #[comptime] wave: Wave, members: &Members) -> bool {
        let span = members.width * QUEUE_RUN;
        let last = max(ceildiv(self.queue_domain(wave), span), 1) - 1;
        members.unit == 0 && members.group == select(self.initialized_groups() > 0, last, 0u32)
    }

    pub(super) fn queue_scatter(&mut self, #[comptime] wave: Wave, chunk: u32, members: &Members) {
        let domain = self.queue_domain(wave);
        let span = members.width * QUEUE_RUN;
        let start = min(chunk * span, domain);
        let end = min(start + span, domain);
        if start < end {
            self.scatter_queue(wave, start, end, domain, members);
        }
    }

    fn scatter_queue(
        &mut self,
        #[comptime] wave: Wave,
        start: u32,
        end: u32,
        domain: u32,
        members: &Members,
    ) {
        let count = self.parameters.count;
        let blocks = start / members.width;
        let mut before = 0u32;
        let mut block = members.unit;
        while block < blocks {
            before += self.scratch.get(block_slot(0u32, count, block));
            block += members.width;
        }
        let origin = self
            .scratch
            .get(tail_slot(self.config.actors, comptime!(wave.origin())));
        let base = origin + self.group_sum(before, members);
        let first = start + members.unit * QUEUE_RUN;
        let mut present = 0u32;
        #[unroll]
        for offset in 0..QUEUE_RUN {
            present += u32::cast_from(self.staged_queue(first + offset, end) != u32::MAX);
        }
        let prefix = parallel::scan_prefix(present, comptime!(self.parameters.scan), members);
        let mut slot = base + prefix.inclusive - present;
        #[unroll]
        for offset in 0..QUEUE_RUN {
            let value = self.staged_queue(first + offset, end);
            if value != u32::MAX {
                let word = self.queue_word(wave, slot);
                self.queue.set(word, value);
                slot += 1;
            }
        }
        let writer = members.unit == 0 && end == domain;
        if writer {
            self.progress[comptime!(wave.progress())] = base + prefix.total;
        }
    }

    pub(super) fn open_retries(&mut self) {
        if comptime!(self.stage.stages_retries(self.execution)) {
            self.scratch.set(
                tail_slot(self.config.actors, comptime!(Wave::Retry.origin())),
                self.progress[comptime!(Wave::Retry.progress())],
            );
        }
    }

    pub(super) fn stage_retry(&mut self, slot: u32, queued: u32) -> u32 {
        let mut staged = 0u32;
        if comptime!(self.stage.stages_retries(self.execution)) {
            let at = self.staging_slot(slot);
            self.scratch.set(at, queued);
            staged = u32::cast_from(queued != u32::MAX);
        }
        staged
    }

    pub(super) fn count_retries(&mut self, retries: u32, members: &Members) {
        if comptime!(self.stage.stages_retries(self.execution)) {
            let total = self.group_sum(retries, members);
            if members.unit == 0 {
                self.scratch.set(
                    block_slot(0u32, self.parameters.count, members.group),
                    total,
                );
            }
        }
    }

    pub(super) fn scatter_retries(&mut self, chunk: u32, members: &Members) {
        if comptime!(self.stage == KernelStage::FoldQueue) {
            let count = self.parameters.count;
            let active = self.active_bookings();
            let span = self.share_span();
            let start = min(chunk * span, active);
            let end = min(start + span, active);
            let mut before = 0u32;
            let mut previous = members.unit;
            while previous < chunk {
                before += self.scratch.get(block_slot(0u32, count, previous));
                previous += members.width;
            }
            let origin = self.scratch.get(tail_slot(
                self.config.actors,
                comptime!(Wave::Retry.origin()),
            ));
            let mut base = origin + self.group_sum(before, members);
            let mut step = start;
            while step < end {
                let slot = step + members.unit;
                let value = self.staged_queue(slot, end);
                let present = u32::cast_from(value != u32::MAX);
                let prefix =
                    parallel::scan_prefix(present, comptime!(self.parameters.scan), members);
                if present != 0 {
                    let word = self.queue_word(comptime!(Wave::Retry), base + prefix.inclusive - 1);
                    self.queue.set(word, value);
                }
                base += prefix.total;
                step += members.width;
                sync_cube();
            }
            let writer = members.unit == 0 && chunk + 1 == self.used_chunks();
            if writer {
                self.progress[comptime!(Wave::Retry.progress())] = base;
            }
        }
    }

    pub(super) fn publish_claim_count(&mut self, count: u64, members: &Members) {
        let total = parallel::reduce::<u64>(count, comptime!(Reduction::Sum), members);
        if members.unit == 0 {
            let parameters_count = self.parameters.count;
            self.scratch.set(
                block_slot(0u32, parameters_count, members.group),
                u32::cast_from(total),
            );
            self.scratch.set(
                block_slot(1u32, parameters_count, members.group),
                u32::cast_from(total >> 32),
            );
        }
    }

    pub(super) fn total_claims(&mut self, members: &Members) {
        if members.group == 0 {
            let count = self.parameters.count;
            let active = self.parameters.active(&self.control);
            let layout = FreightParticipants::new(
                &self.config,
                &self.spatial,
                self.parameters.good,
                active,
                comptime!(self.resource_selection),
            );
            let resources = layout.sellers + layout.carriers + self.config.railway.region_count;
            let groups = ceildiv(max(resources, 1), members.width);
            let mut total = 0u64;
            let mut group = members.unit;
            while group < groups {
                total += u64::cast_from(self.scratch.get(block_slot(0u32, count, group)))
                    | (u64::cast_from(self.scratch.get(block_slot(1u32, count, group))) << 32);
                group += members.width;
            }
            let total = parallel::reduce::<u64>(total, comptime!(Reduction::Sum), members);
            if members.unit == 0 {
                let mut claims = ShareTotal::empty();
                claims.add(ticks(u32::cast_from(total), u32::cast_from(total >> 32)));
                WordBalance::at(&self.progress, CLAIM_COUNT).accrue(&claims, &self.control);
            }
        }
    }

    fn booking_emissions(&mut self, invocation: u32) -> u32 {
        let mut emitted = 0u32;
        if invocation < self.active_bookings() {
            let priority = self.booking_priority(invocation);
            let buyer = self.booking_buyer(priority);
            let state = self.booking_state(buyer);
            if state == code_word::<BookingState>(BookingState::Ready) {
                let booking = self.ready_booking(buyer, priority);
                emitted = self.claim_emissions(&booking);
            }
        }
        emitted
    }

    pub(super) fn count_emissions(&mut self, invocation: u32, members: &Members) {
        if members.item == 0 {
            self.scratch.set(
                tail_slot(self.config.actors, CLAIM_ORIGIN),
                self.progress[CLAIM_CURSOR],
            );
        }
        let emitted = self.booking_emissions(invocation);
        let total = self.group_sum(emitted, members);
        if members.unit == 0 {
            let slot = self.emission_slot(members.group);
            self.scratch.set(slot, total);
        }
    }

    fn emission_slot(&self, group: u32) -> u32 {
        scratch_slot(ScratchRegion::StagingB, self.parameters.count, group)
    }

    pub(super) fn emit_booking(&mut self, invocation: u32, members: &Members) {
        let mut before = 0u32;
        let mut block = members.unit;
        while block < members.group {
            before += self.scratch.get(self.emission_slot(block));
            block += members.width;
        }
        let origin = self
            .scratch
            .get(tail_slot(self.config.actors, CLAIM_ORIGIN));
        let base = origin + self.group_sum(before, members);
        let emitted = self.booking_emissions(invocation);
        let prefix = parallel::scan_prefix(emitted, comptime!(self.parameters.scan), members);
        if emitted > 0 {
            let priority = self.booking_priority(invocation);
            let buyer = self.booking_buyer(priority);
            let booking = self.ready_booking(buyer, priority);
            self.emit_claims(&booking, base + prefix.inclusive - emitted);
        }
        let last = ceildiv(self.active_bookings(), members.width);
        if members.unit == 0 && members.group + 1 == last {
            self.progress[CLAIM_CURSOR] = base + prefix.total;
        }
    }
}
