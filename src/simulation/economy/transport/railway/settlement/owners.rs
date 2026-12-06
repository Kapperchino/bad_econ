use super::super::routing::{RouteCursor, TrackAccess};
use super::capacity::{RegionCursor, WordBalance};
use super::*;
use crate::simulation::storage::tiles::{SharedWords, SharedWordsExpand};

const SHARE_SPAN: u32 = 8;

#[cube]
fn share_span(active: u32, chunks: u32) -> u32 {
    max(ceildiv(active, chunks), SHARE_SPAN)
}

#[cube]
pub(super) fn used_share_chunks(active: u32, chunks: u32) -> u32 {
    ceildiv(active, share_span(active, chunks))
}

#[cube]
pub(super) fn units(config: &EconomyConfig, path: &FreightRoute) -> u32 {
    let mut cursor = RegionCursor::new(path);
    let mut record = cursor.next(config);
    let mut total = 0u32;
    while record < config.railway.region_count {
        total += 1;
        record = cursor.next(config);
    }
    total
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct ShareTotal {
    pub(super) value: Ticks,
    pub(super) overflow: u32,
}

#[cube]
impl ShareTotal {
    pub(super) fn empty() -> ShareTotal {
        ShareTotal {
            value: zero(),
            overflow: 0,
        }
    }

    pub(super) fn add(&mut self, amount: Ticks) {
        let sum = plus(self.value, amount);
        self.value = sum.value;
        self.overflow |= u32::cast_from(!sum.faults.is_empty());
    }

    fn merge(&mut self, other: &ShareTotal) {
        self.add(other.value);
        self.overflow |= other.overflow;
    }

    fn load(words: &Words, offset: u32) -> ShareTotal {
        ShareTotal {
            value: ticks(words.get(offset), words.get(offset + 1)),
            overflow: words.get(offset + 2),
        }
    }

    fn store(&self, words: &mut Words, offset: u32) {
        words.set(offset, self.value.extract(LOW_WORD));
        words.set(offset + 1, self.value.extract(HIGH_WORD));
        words.set(offset + 2, self.overflow);
    }
}

#[cube]
pub(super) fn accrue_demand(words: &[u32], index: usize, overflow: usize, total: &ShareTotal) {
    let balance = WordBalance::at(words, index);
    let sum = plus(balance.load(), total.value);
    balance.store(sum.value);
    words.store_word(
        overflow,
        words[overflow] | total.overflow | u32::cast_from(!sum.faults.is_empty()),
    );
}

#[derive(CubeType)]
struct ShareLane {
    chunk: u32,
    unit: u32,
    width: u32,
}

#[cube]
impl ShareLane {
    fn owns(&self, key: u32) -> bool {
        key % self.width == self.unit
    }
}

#[derive(CubeType)]
struct ShareTotals {
    primary: ShareTotal,
    secondary: ShareTotal,
    count: u32,
}

#[derive(CubeType)]
struct SellerCommit {
    due: ShareTotal,
    refund: ShareTotal,
    used: ShareTotal,
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShareKey { Region = 0, Company = 1, Idle = 2 }
}

impl ShareKey {
    const REGION: u32 = Self::Region as u32;
    const COMPANY: u32 = Self::Company as u32;
}

#[cube]
impl FreightSettlementTiles {
    fn share_keys(&self) -> u32 {
        self.config.railway.region_count + self.config.railway.company_count
    }

    fn share_word(&self, chunk: u32, key: u32, #[comptime] word: usize) -> u32 {
        self.share_start
            + (chunk * self.share_keys() + key) * ShareWords::WORDS as u32
            + word as u32
    }

    fn share(&mut self, lane: &ShareLane, key: u32, #[comptime] word: usize, amount: Ticks) {
        if lane.owns(key) {
            let offset = self.share_word(lane.chunk, key, word);
            let mut total = ShareTotal::load(&self.queue, offset);
            total.add(amount);
            total.store(&mut self.queue, offset);
        }
    }

    fn count_share(&mut self, lane: &ShareLane, key: u32) {
        if lane.owns(key) {
            let offset = self.share_word(lane.chunk, key, ShareWords::COUNT);
            let count = self.queue.get(offset);
            self.queue.set(offset, count + 1);
        }
    }

    fn clear_shares(&mut self, lane: &ShareLane) {
        let keys = self.share_keys();
        let mut key = lane.unit;
        while key < keys {
            let offset = self.share_word(lane.chunk, key, 0usize);
            for word in 0..ShareWords::WORDS as u32 {
                self.queue.set(offset + word, 0u32);
            }
            key += lane.width;
        }
    }

    fn slot_buyer(&self, slot: u32) -> u32 {
        self.booking_buyer(self.booking_priority(slot))
    }

    fn region_shares(
        &mut self,
        lane: &ShareLane,
        path: &FreightRoute,
        #[comptime] word: usize,
        amount: Ticks,
    ) {
        let mut cursor = RegionCursor::new(path);
        let mut record = cursor.next(&self.config);
        while record < self.config.railway.region_count {
            self.share(lane, record, word, amount);
            record = cursor.next(&self.config);
        }
    }

    fn claim_shares(&mut self, lane: &ShareLane, buyer: u32) {
        let request = FreightRequest::new(&self.actors, &self.config, buyer, self.seller(buyer));
        let amount = self.quantity(buyer);
        let preferred = self.record_word(buyer, BookingWords::PREFERRED);
        if preferred < self.config.railway.company_count {
            let path = request.candidate(&self.config, preferred);
            self.region_shares(lane, &path, ShareWords::PRIMARY, amount);
        }
        let claimed = self.booking_state(buyer) == code_word::<BookingState>(BookingState::Ready)
            && !equal(amount, zero());
        if claimed {
            let path =
                request.candidate(&self.config, self.record_word(buyer, BookingWords::CARRIER));
            let mut cursor = RegionCursor::new(&path);
            let mut record = cursor.next(&self.config);
            while record < self.config.railway.region_count {
                self.share(lane, record, ShareWords::SECONDARY, amount);
                self.count_share(lane, record);
                record = cursor.next(&self.config);
            }
        }
    }

    fn toll_share(
        &mut self,
        lane: &ShareLane,
        carrier: u32,
        access: &TrackAccess,
        quantity: Ticks,
    ) {
        let key = self.config.railway.region_count + access.owner;
        let fee = self
            .config
            .railway
            .access_fare(access.owner, carrier, access.units);
        if fee > 0 && lane.owns(key) {
            let toll = times(quantity, fee).record(&self.control);
            self.share(lane, key, ShareWords::SECONDARY, toll);
        }
    }

    fn toll_shares(&mut self, lane: &ShareLane, path: &FreightRoute, quantity: Ticks) {
        let mut cursor = RouteCursor::new(path);
        let mut access = TrackAccess::new();
        while cursor.has_next(&self.config.railway) {
            if cursor.advance(&self.config.railway) {
                if cursor.owner != access.owner {
                    self.toll_share(lane, path.carrier, &access, quantity);
                    access.start_on(cursor.owner);
                }
                for entry in 0..cursor.length {
                    let record = cursor.record(&self.config.railway, entry);
                    access.visit(self.config.railway.region(record, RegionRecord::REGION));
                }
            }
        }
        self.toll_share(lane, path.carrier, &access, quantity);
    }

    fn commit_shares(&mut self, lane: &ShareLane, buyer: u32) {
        if self.record_word(buyer, BookingWords::COMMITTED) == 1 {
            let request =
                FreightRequest::new(&self.actors, &self.config, buyer, self.seller(buyer));
            let path =
                request.candidate(&self.config, self.record_word(buyer, BookingWords::CARRIER));
            let amount = self.quantity(buyer);
            let regions = self.config.railway.region_count;
            let mut cursor = RegionCursor::new(&path);
            let mut record = cursor.next(&self.config);
            while record < regions {
                self.share(lane, record, ShareWords::PRIMARY, amount);
                let owner = self.config.railway.region(record, RegionRecord::COMPANY);
                self.share(lane, regions + owner, ShareWords::PRIMARY, amount);
                record = cursor.next(&self.config);
            }
            let carrier = regions + path.carrier;
            if lane.owns(carrier) {
                let total = times(amount, units(&self.config, &path)).value;
                let rate = self
                    .config
                    .railway
                    .company(path.carrier, CompanyRecord::FREIGHT_RATE);
                let revenue = times(total, rate).record(&self.control);
                self.share(lane, carrier, ShareWords::SECONDARY, revenue);
            }
            self.toll_shares(lane, &path, amount);
        }
    }

    pub(super) fn chunk_bookings(&mut self, #[comptime] phase: SharePhase, members: &Members) {
        let chunks = self.used_chunks();
        if members.item == 0 {
            self.open_retries();
        }
        if members.group < chunks {
            let active = self.active_bookings();
            let span = self.share_span();
            let start = min(members.group * span, active);
            let end = min(start + span, active);
            let mut retries = 0u32;
            let mut shared = 0u32;
            let mut slot = start + members.unit;
            while slot < end {
                let queued = self.process_booking(slot);
                retries += self.stage_retry(slot, queued);
                shared += u32::cast_from(self.shares_booking(phase, self.slot_buyer(slot)));
                slot += members.width;
            }
            self.count_retries(retries, members);
            let tally = self.group_sum(shared, members);
            if members.unit == 0 {
                self.progress
                    .store_word(self.tally_word(members.group), tally);
            }
            if tally > 0 {
                sync_storage();
                sync_cube();
                let lane = ShareLane {
                    chunk: members.group,
                    unit: members.unit,
                    width: members.width,
                };
                self.clear_shares(&lane);
                for slot in start..end {
                    let buyer = self.slot_buyer(slot);
                    match comptime!(phase) {
                        SharePhase::Claims => self.claim_shares(&lane, buyer),
                        SharePhase::Commit => self.commit_shares(&lane, buyer),
                    }
                }
            }
        }
    }

    fn shares_booking(&self, #[comptime] phase: SharePhase, buyer: u32) -> bool {
        match comptime!(phase) {
            SharePhase::Claims => {
                self.record_word(buyer, BookingWords::PREFERRED) < self.config.railway.company_count
                    || self.booking_state(buyer) == code_word::<BookingState>(BookingState::Ready)
            }
            SharePhase::Commit => self.record_word(buyer, BookingWords::COMMITTED) == 1,
        }
    }

    fn tally_word(&self, chunk: u32) -> usize {
        (comptime!(LEDGER_TALLY as u32) + chunk) as usize
    }

    fn chunk_tally(&self, chunk: u32) -> u32 {
        self.progress[self.tally_word(chunk)]
    }

    pub(super) fn shared_bookings(&self, members: &Members) -> u32 {
        let chunks = self.used_chunks();
        let mut total = 0u32;
        let mut chunk = members.unit;
        while chunk < chunks {
            total += self.chunk_tally(chunk);
            chunk += members.width;
        }
        self.group_sum(total, members)
    }

    pub(super) fn retry_writer(&self, members: &Members) -> bool {
        let keys = ceildiv(max(self.share_keys(), 1), members.width);
        let chunk = max(members.group, keys) - keys;
        members.unit == 0 && members.group >= keys && chunk + 1 == max(self.used_chunks(), 1)
    }

    pub(super) fn fold_chunks(&mut self, #[comptime] phase: SharePhase, members: &Members) {
        let keys = ceildiv(max(self.share_keys(), 1), members.width);
        let shared = self.shared_bookings(members) > 0;
        let chunk = max(members.group, keys) - keys;
        let sellers = members.group >= keys && chunk < self.used_chunks();
        if shared && members.group < keys {
            self.fold_shares(phase, members.item);
        }
        if shared && sellers {
            self.chunk_sellers(phase, chunk, members);
        }
        if sellers {
            self.scatter_retries(chunk, members);
        }
    }

    fn chunk_sellers(&mut self, #[comptime] phase: SharePhase, chunk: u32, members: &Members) {
        let active = self.active_bookings();
        let span = self.share_span();
        let start = min(chunk * span, active);
        let end = min(start + span, active);
        let mut slot = start + members.unit;
        while slot < end {
            self.seller_totals(phase, slot);
            slot += members.width;
        }
    }

    fn share_totals(&self, key: u32) -> ShareTotals {
        let mut totals = ShareTotals {
            primary: ShareTotal::empty(),
            secondary: ShareTotal::empty(),
            count: 0u32,
        };
        let chunks = self.used_chunks();
        let mut chunk = 0u32;
        while chunk < chunks {
            if self.chunk_tally(chunk) > 0 {
                totals.primary.merge(&ShareTotal::load(
                    &self.queue,
                    self.share_word(chunk, key, ShareWords::PRIMARY),
                ));
                totals.secondary.merge(&ShareTotal::load(
                    &self.queue,
                    self.share_word(chunk, key, ShareWords::SECONDARY),
                ));
                totals.count += self
                    .queue
                    .get(self.share_word(chunk, key, ShareWords::COUNT));
            }
            chunk += 1;
        }
        totals
    }

    fn settle_region(&self, #[comptime] phase: SharePhase, record: u32, totals: &ShareTotals) {
        let base = (self.config.actors + record) as usize * RESOURCE_WORDS;
        match comptime!(phase) {
            SharePhase::Claims => {
                accrue_demand(
                    &self.resources,
                    base + ResourceWords::PREFERRED,
                    base + ResourceWords::PREFERRED_OVERFLOW,
                    &totals.primary,
                );
                accrue_demand(
                    &self.resources,
                    base + ResourceWords::REQUESTED,
                    base + ResourceWords::REQUEST_OVERFLOW,
                    &totals.secondary,
                );
                let claims = self.resources[base + ResourceWords::CLAIMS];
                self.resources
                    .store_word(base + ResourceWords::CLAIMS, claims + totals.count);
            }
            SharePhase::Commit => {
                WordBalance::at(&self.resources, base + ResourceWords::CONSUMED)
                    .accrue(&totals.primary, &self.control);
            }
        }
    }

    fn settle_company(&self, #[comptime] phase: SharePhase, company: u32, totals: &ShareTotals) {
        if comptime!(phase == SharePhase::Commit) {
            let firm = self.config.railway.company(company, CompanyRecord::FIRM);
            let base = firm as usize * ACCOUNT_WORDS;
            WordBalance::at(&self.accounts, base + AccountWords::SOLD)
                .accrue(&totals.primary, &self.control);
            WordBalance::at(&self.accounts, base + AccountWords::REVENUE)
                .accrue(&totals.secondary, &self.control);
        }
    }

    pub(super) fn fold_shares(&mut self, #[comptime] phase: SharePhase, key: u32) {
        let regions = self.config.railway.region_count;
        let kind = select(
            key < regions,
            code_word::<ShareKey>(ShareKey::Region),
            select(
                key < self.share_keys(),
                code_word::<ShareKey>(ShareKey::Company),
                code_word::<ShareKey>(ShareKey::Idle),
            ),
        );
        match kind {
            ShareKey::REGION => {
                let totals = self.share_totals(key);
                self.settle_region(phase, key, &totals);
            }
            ShareKey::COMPANY => {
                let totals = self.share_totals(key);
                self.settle_company(phase, key - regions, &totals);
            }
            _ => {}
        }
    }

    pub(super) fn share_span(&self) -> u32 {
        share_span(self.active_bookings(), self.share_chunks)
    }

    pub(super) fn used_chunks(&self) -> u32 {
        used_share_chunks(self.active_bookings(), self.share_chunks)
    }

    fn slot_seller(&self, slot: u32) -> u32 {
        self.seller(self.slot_buyer(slot))
    }

    fn seller_run(&self, slot: u32, seller: u32, active: u32) -> bool {
        slot < active && self.slot_seller(min(slot, active - 1)) == seller
    }

    fn seller_head(&self, slot: u32, seller: u32) -> bool {
        slot == 0 || self.slot_seller(max(slot, 1) - 1) != seller
    }

    fn claim_run(&self, start: u32, seller: u32, active: u32) -> ShareTotals {
        let mut totals = ShareTotals {
            primary: ShareTotal::empty(),
            secondary: ShareTotal::empty(),
            count: 0u32,
        };
        let mut slot = start;
        while self.seller_run(slot, seller, active) {
            let claim = self.record_amount(self.slot_buyer(slot), BookingWords::CLAIM);
            totals.primary.add(claim);
            totals.count += u32::cast_from(!equal(claim, zero()));
            slot += 1;
        }
        totals
    }

    fn commit_run(&self, start: u32, seller: u32, active: u32) -> SellerCommit {
        let mut totals = SellerCommit {
            due: ShareTotal::empty(),
            refund: ShareTotal::empty(),
            used: ShareTotal::empty(),
        };
        let mut slot = start;
        while self.seller_run(slot, seller, active) {
            let buyer = self.slot_buyer(slot);
            totals.due.add(self.record_amount(buyer, BookingWords::DUE));
            totals
                .refund
                .add(self.record_amount(buyer, BookingWords::REFUND));
            totals
                .used
                .add(self.record_amount(buyer, BookingWords::USED));
            slot += 1;
        }
        totals
    }

    fn settle_seller(&self, #[comptime] phase: SharePhase, slot: u32, seller: u32, active: u32) {
        let resource = seller as usize * RESOURCE_WORDS;
        let account = seller as usize * ACCOUNT_WORDS;
        match comptime!(phase) {
            SharePhase::Claims => {
                let totals = self.claim_run(slot, seller, active);
                accrue_demand(
                    &self.resources,
                    resource + ResourceWords::REQUESTED,
                    resource + ResourceWords::REQUEST_OVERFLOW,
                    &totals.primary,
                );
                let claims = self.resources[resource + ResourceWords::CLAIMS];
                self.resources
                    .store_word(resource + ResourceWords::CLAIMS, claims + totals.count);
            }
            SharePhase::Commit => {
                let totals = self.commit_run(slot, seller, active);
                WordBalance::at(&self.resources, resource + ResourceWords::CONSUMED)
                    .accrue(&totals.due, &self.control);
                WordBalance::at(&self.accounts, account + AccountWords::COST)
                    .accrue(&totals.due, &self.control);
                WordBalance::at(&self.accounts, account + AccountWords::REFUND)
                    .accrue(&totals.refund, &self.control);
                WordBalance::at(&self.accounts, account + AccountWords::USED)
                    .accrue(&totals.used, &self.control);
            }
        }
    }

    pub(super) fn seller_totals(&mut self, #[comptime] phase: SharePhase, slot: u32) {
        let active = self.active_bookings();
        if slot < active {
            let seller = self.slot_seller(slot);
            if self.seller_head(slot, seller) {
                self.settle_seller(phase, slot, seller, active);
            }
        }
    }
}
