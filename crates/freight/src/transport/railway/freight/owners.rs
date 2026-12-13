use super::booking::{BookingQueue, Bookings};
use super::capacity::WordBalance;
use super::capacity::{AccountTable, ResourceTable};
use super::compaction::RetryQueue;
use super::*;
use bad_econ_core::{system, system::Config};
use bad_econ_world::host::{Books, Control};

const SHARE_SPAN: u32 = 8;

#[system(threads)]
pub(super) fn fold_freight_claims(
    books: Books,
    control: Control,
    market: Config<FreightMarket>,
    members: Members,
) {
    let settlement = FreightSettlement::open(books, control, market);
    if settlement.enabled() {
        ShareFold::new(&settlement, SharePhase::Claims).run(SharePhase::Claims, &members);
    }
}

#[system(threads)]
pub(super) fn fold_freight_commits(
    books: Books,
    control: Control,
    market: Config<FreightMarket>,
    members: Members,
) {
    let settlement = FreightSettlement::open(books, control, market);
    if settlement.enabled() {
        ShareFold::new(&settlement, SharePhase::Commit).run(SharePhase::Commit, &members);
    }
}

#[cube]
fn share_span(active: u32, chunks: u32) -> u32 {
    max(ceildiv(active, chunks), SHARE_SPAN)
}

#[cube]
pub(super) fn used_share_chunks(active: u32, chunks: u32) -> u32 {
    ceildiv(active, share_span(active, chunks))
}

#[derive(CubeType, Clone, Copy)]
pub struct ShareTotal {
    pub(super) value: Ticks,
    pub(super) overflow: u32,
}

#[cube]
impl ShareTotal {
    pub fn empty() -> ShareTotal {
        ShareTotal {
            value: zero(),
            overflow: 0,
        }
    }

    pub fn add(&mut self, amount: Ticks) {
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
pub fn accrue_demand(words: &mut [u32], index: usize, overflow: usize, total: &ShareTotal) {
    let mut balance = WordBalance::at(words, index);
    let sum = plus(balance.load(), total.value);
    balance.store(sum.value);
    words[overflow] = words[overflow] | total.overflow | u32::cast_from(!sum.faults.is_empty());
}

#[derive(CubeType)]
pub(super) struct ShareLane {
    pub(super) chunk: u32,
    pub(super) unit: u32,
    pub(super) width: u32,
}

#[cube]
impl ShareLane {
    pub(super) fn owns(&self, key: u32) -> bool {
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
enum ShareKey { Region = 0 => REGION, Company = 1 => COMPANY, Idle = 2 }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum RegionShare {
    Preferred,
    Claimed,
}

impl RegionShare {
    pub(super) const fn word(self) -> usize {
        match self {
            Self::Preferred => ShareWords::PRIMARY,
            Self::Claimed => ShareWords::SECONDARY,
        }
    }
}

#[derive(CubeType)]
pub struct ShareTable {
    queue: Words,
    progress: Box<[u32]>,
    start: u32,
    keys: u32,
    chunks: u32,
    #[cube(comptime)]
    scan: parallel::ScanMode,
}

#[cube]
impl ShareTable {
    pub(super) fn of(input: &FreightSettlement) -> ShareTable {
        ShareTable {
            queue: input.market.queue.clone(),
            progress: input.market.progress.clone(),
            start: input.market.share_start,
            keys: input.books.config.transport.rail.region_count
                + input.books.config.transport.rail.company_count,
            chunks: input.market.share_chunks,
            scan: comptime!(input.market.parameters.scan),
        }
    }

    pub(super) fn group_sum(&self, value: u32, members: &Members) -> u32 {
        parallel::scan_prefix(value, comptime!(self.scan), members).total
    }

    pub(super) fn span(&self, active: u32) -> u32 {
        share_span(active, self.chunks)
    }

    pub(super) fn used_chunks(&self, active: u32) -> u32 {
        used_share_chunks(active, self.chunks)
    }

    fn word(&self, chunk: u32, key: u32, #[comptime] word: usize) -> u32 {
        self.start + (chunk * self.keys + key) * ShareWords::WORDS as u32 + word as u32
    }

    pub(super) fn add(
        &mut self,
        lane: &ShareLane,
        key: u32,
        #[comptime] word: usize,
        amount: Ticks,
    ) {
        if lane.owns(key) {
            let offset = self.word(lane.chunk, key, word);
            let mut total = ShareTotal::load(&self.queue, offset);
            total.add(amount);
            total.store(&mut self.queue, offset);
        }
    }

    pub(super) fn count(&mut self, lane: &ShareLane, key: u32) {
        if lane.owns(key) {
            let offset = self.word(lane.chunk, key, ShareWords::COUNT);
            let count = self.queue.get(offset);
            self.queue.set(offset, count + 1);
        }
    }

    pub(super) fn clear(&mut self, lane: &ShareLane) {
        let mut key = lane.unit;
        while key < self.keys {
            let offset = self.word(lane.chunk, key, 0usize);
            for word in 0..ShareWords::WORDS as u32 {
                self.queue.set(offset + word, 0u32);
            }
            key += lane.width;
        }
    }

    fn tally_word(&self, chunk: u32) -> usize {
        (comptime!(FreightProgress::TALLIES as u32) + chunk) as usize
    }

    fn tally(&self, chunk: u32) -> u32 {
        self.progress[self.tally_word(chunk)]
    }

    pub(super) fn set_tally(&mut self, chunk: u32, tally: u32) {
        let word = self.tally_word(chunk);
        self.progress[word] = tally;
    }

    pub(super) fn shared(&self, active: u32, members: &Members) -> u32 {
        let chunks = self.used_chunks(active);
        let mut total = 0u32;
        let mut chunk = members.unit;
        while chunk < chunks {
            total += self.tally(chunk);
            chunk += members.width;
        }
        self.group_sum(total, members)
    }

    fn totals(&self, key: u32, active: u32) -> ShareTotals {
        let mut totals = ShareTotals {
            primary: ShareTotal::empty(),
            secondary: ShareTotal::empty(),
            count: 0u32,
        };
        let chunks = self.used_chunks(active);
        let mut chunk = 0u32;
        while chunk < chunks {
            if self.tally(chunk) > 0 {
                totals.primary.merge(&ShareTotal::load(
                    &self.queue,
                    self.word(chunk, key, ShareWords::PRIMARY),
                ));
                totals.secondary.merge(&ShareTotal::load(
                    &self.queue,
                    self.word(chunk, key, ShareWords::SECONDARY),
                ));
                totals.count += self.queue.get(self.word(chunk, key, ShareWords::COUNT));
            }
            chunk += 1;
        }
        totals
    }
}

#[derive(CubeType)]
pub struct ShareFold<'a> {
    config: &'a EconomyConfig,
    control: Box<[u32]>,
    queue: BookingQueue,
    retries: RetryQueue,
    bookings: Bookings,
    resources: ResourceTable,
    accounts: AccountTable,
    shares: ShareTable,
}

#[cube]
impl<'a> ShareFold<'a> {
    pub(super) fn new(input: &'a FreightSettlement, #[comptime] phase: SharePhase) -> Self {
        ShareFold::<'a> {
            config: &input.books.config,
            control: input.control.words.clone(),
            queue: BookingQueue::of(input),
            retries: RetryQueue::of(
                input,
                comptime!(RetryRole::folding(phase, input.market.execution)),
            ),
            bookings: Bookings::of(input),
            resources: ResourceTable::of(input),
            accounts: AccountTable::of(input),
            shares: ShareTable::of(input),
        }
    }

    pub(super) fn run(&mut self, #[comptime] phase: SharePhase, members: &Members) {
        let active = self.queue.active();
        let keys = ceildiv(max(self.shares.keys, 1), members.width);
        let shared = self.shares.shared(active, members) > 0;
        let chunk = max(members.group, keys) - keys;
        let chunks = self.shares.used_chunks(active);
        let sellers = members.group >= keys && chunk < chunks;
        if shared && members.group < keys {
            self.fold(phase, members.item, active);
        }
        if shared && sellers {
            self.chunk_sellers(phase, chunk, active, members);
        }
        if sellers {
            let span = self.shares.span(active);
            self.retries.scatter(chunk, span, chunks, members);
        }
    }

    fn fold(&mut self, #[comptime] phase: SharePhase, key: u32, active: u32) {
        let regions = self.config.transport.rail.region_count;
        let kind = select(
            key < regions,
            code_word::<ShareKey>(ShareKey::Region),
            select(
                key < self.shares.keys,
                code_word::<ShareKey>(ShareKey::Company),
                code_word::<ShareKey>(ShareKey::Idle),
            ),
        );
        match kind {
            ShareKey::REGION => {
                let totals = self.shares.totals(key, active);
                self.settle_region(phase, key, &totals);
            }
            ShareKey::COMPANY => {
                let totals = self.shares.totals(key, active);
                self.settle_company(phase, key - regions, &totals);
            }
            _ => {}
        }
    }

    fn settle_region(&mut self, #[comptime] phase: SharePhase, record: u32, totals: &ShareTotals) {
        let resource = self.config.actors + record;
        match comptime!(phase) {
            SharePhase::Claims => {
                self.resources.accrue_preferred(resource, &totals.primary);
                self.resources.accrue_requested(resource, &totals.secondary);
                self.resources.add_claims(resource, totals.count);
            }
            SharePhase::Commit => {
                self.resources
                    .accrue_consumed(resource, &totals.primary, &mut self.control);
            }
        }
    }

    fn settle_company(
        &mut self,
        #[comptime] phase: SharePhase,
        company: u32,
        totals: &ShareTotals,
    ) {
        if comptime!(phase == SharePhase::Commit) {
            let firm =
                rail_network::company(&self.config.transport.rail, company, CompanyRecord::FIRM);
            self.accounts.accrue(
                firm,
                comptime!(AccountWords::SOLD),
                &totals.primary,
                &mut self.control,
            );
            self.accounts.accrue(
                firm,
                comptime!(AccountWords::REVENUE),
                &totals.secondary,
                &mut self.control,
            );
        }
    }

    fn chunk_sellers(
        &mut self,
        #[comptime] phase: SharePhase,
        chunk: u32,
        active: u32,
        members: &Members,
    ) {
        let span = self.shares.span(active);
        let start = min(chunk * span, active);
        let end = min(start + span, active);
        let mut slot = start + members.unit;
        while slot < end {
            self.seller_totals(phase, slot, active);
            slot += members.width;
        }
    }

    fn slot_seller(&self, slot: u32) -> u32 {
        self.bookings.orders.seller(self.queue.slot_buyer(slot))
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
            let claim = self
                .bookings
                .records
                .amount(self.queue.slot_buyer(slot), BookingWords::CLAIM);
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
            let buyer = self.queue.slot_buyer(slot);
            totals
                .due
                .add(self.bookings.records.amount(buyer, BookingWords::DUE));
            totals
                .refund
                .add(self.bookings.records.amount(buyer, BookingWords::REFUND));
            totals
                .used
                .add(self.bookings.records.amount(buyer, BookingWords::USED));
            slot += 1;
        }
        totals
    }

    fn settle_seller(
        &mut self,
        #[comptime] phase: SharePhase,
        slot: u32,
        seller: u32,
        active: u32,
    ) {
        match comptime!(phase) {
            SharePhase::Claims => {
                let totals = self.claim_run(slot, seller, active);
                self.resources.accrue_requested(seller, &totals.primary);
                self.resources.add_claims(seller, totals.count);
            }
            SharePhase::Commit => {
                let totals = self.commit_run(slot, seller, active);
                self.resources
                    .accrue_consumed(seller, &totals.due, &mut self.control);
                self.accounts.accrue(
                    seller,
                    comptime!(AccountWords::COST),
                    &totals.due,
                    &mut self.control,
                );
                self.accounts.accrue(
                    seller,
                    comptime!(AccountWords::REFUND),
                    &totals.refund,
                    &mut self.control,
                );
                self.accounts.accrue(
                    seller,
                    comptime!(AccountWords::USED),
                    &totals.used,
                    &mut self.control,
                );
            }
        }
    }

    fn seller_totals(&mut self, #[comptime] phase: SharePhase, slot: u32, active: u32) {
        if slot < active {
            let seller = self.slot_seller(slot);
            if self.seller_head(slot, seller) {
                self.settle_seller(phase, slot, seller, active);
            }
        }
    }
}
