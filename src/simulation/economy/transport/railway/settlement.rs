use super::*;
use crate::simulation::DeviceEconomy;
use crate::simulation::economy::parameters::{
    Discovery, MarketClock, MarketClockLayout, clock_word,
};
use crate::simulation::system::{Kernel, Partitioning};

use crate::domain::codes::word_codes;
use crate::domain::railway::{
    FREIGHT_ACCOUNT_WORDS, FREIGHT_BOOKING_WORDS, FREIGHT_CLAIM_WORDS, FREIGHT_DISPATCH_WORDS,
    FREIGHT_FUSED_WORDS, FREIGHT_PROGRESS_WORDS, FREIGHT_QUEUE_WORDS, FREIGHT_RESOURCE_WORDS,
    FREIGHT_SHARE_WORDS, FREIGHT_TALLY_WORDS,
};
use crate::ledger::TickLayout;
use crate::simulation::storage::rows::word_layout;

word_layout!(pub(super) struct ResourceWords {
    balance: TickLayout => BALANCE,
    requested: TickLayout => REQUESTED,
    consumed: TickLayout => CONSUMED,
    preferred: TickLayout => PREFERRED,
    request_overflow: u32 => REQUEST_OVERFLOW,
    preferred_overflow: u32 => PREFERRED_OVERFLOW,
    claims: u32 => CLAIMS,
});

word_layout!(pub(super) struct AccountWords {
    cost: TickLayout => COST,
    revenue: TickLayout => REVENUE,
    used: TickLayout => USED,
    sold: TickLayout => SOLD,
    refund: TickLayout => REFUND,
    denied: u32 => DENIED,
});

word_layout!(pub(super) struct ClaimWords {
    resource: u32 => RESOURCE,
    priority: u32 => PRIORITY,
    buyer: u32 => BUYER,
    amount: TickLayout => AMOUNT,
});

word_layout!(pub(super) struct BookingWords {
    state: u32 => STATE,
    carrier: u32 => CARRIER,
    preferred: u32 => PREFERRED,
    claim: TickLayout => CLAIM,
    committed: u32 => COMMITTED,
    due: TickLayout => DUE,
    refund: TickLayout => REFUND,
    used: TickLayout => USED,
});

word_layout!(pub(super) struct ShareWords {
    primary: TickLayout => PRIMARY,
    primary_overflow: u32 => PRIMARY_OVERFLOW,
    secondary: TickLayout => SECONDARY,
    secondary_overflow: u32 => SECONDARY_OVERFLOW,
    count: u32 => COUNT,
});

word_layout!(pub(super) struct ProgressWords {
    initial: u32 => INITIAL,
    retry: u32 => RETRY,
    claims: TickLayout => CLAIM_COUNT,
    cursor: u32 => CLAIM_CURSOR,
});

const RESOURCE_WORDS: usize = ResourceWords::WORDS;
const LEDGER_DISPATCH: usize = FREIGHT_PROGRESS_WORDS;
const LEDGER_TALLY: usize = LEDGER_DISPATCH + FREIGHT_DISPATCH_WORDS + FREIGHT_FUSED_WORDS;
const ACCOUNT_WORDS: usize = AccountWords::WORDS;
const CLAIM_COUNT: usize = ProgressWords::CLAIM_COUNT;
const CLAIM_CURSOR: usize = ProgressWords::CLAIM_CURSOR;

const _: () = assert!(
    ResourceWords::WORDS == FREIGHT_RESOURCE_WORDS
        && AccountWords::WORDS == FREIGHT_ACCOUNT_WORDS
        && ClaimWords::WORDS == FREIGHT_CLAIM_WORDS
        && BookingWords::WORDS == FREIGHT_BOOKING_WORDS
        && ShareWords::WORDS == FREIGHT_SHARE_WORDS
        && ShareWords::PRIMARY_OVERFLOW == ShareWords::PRIMARY + 2
        && ShareWords::SECONDARY_OVERFLOW == ShareWords::SECONDARY + 2
        && ProgressWords::WORDS == FREIGHT_PROGRESS_WORDS
        && DispatchSlot::ALL.len() * DispatchSlot::WORDS == FREIGHT_DISPATCH_WORDS
        && FusedSlot::ALL.len() * DispatchSlot::WORDS == FREIGHT_FUSED_WORDS
);

enumerated! {
    #[derive(Clone, Copy)]
    enum DispatchSlot {
        Resource,
        Initialize,
        Booking,
        BlockSort,
        RetryResource,
        ClaimActive,
        ClaimResource,
        MergeSort,
    }
}

impl DispatchSlot {
    const WORDS: usize = 3;

    const fn word(self) -> usize {
        self as usize * Self::WORDS
    }
}

enumerated! {
    #[derive(Clone, Copy)]
    enum FusedSlot {
        ClaimTotal,
        QueueScatter,
        ShareChunks,
    }
}

impl FusedSlot {
    const fn word(self) -> usize {
        FREIGHT_DISPATCH_WORDS + self as usize * DispatchSlot::WORDS
    }
}

const CLAIM_TOTAL_DISPATCH: usize = FusedSlot::ClaimTotal.word();
const QUEUE_SCATTER_DISPATCH: usize = FusedSlot::QueueScatter.word();
const SHARE_DISPATCH: usize = FusedSlot::ShareChunks.word();

const RESOURCE_DISPATCH: usize = DispatchSlot::Resource.word();
const INITIALIZE_DISPATCH: usize = DispatchSlot::Initialize.word();
const BOOKING_DISPATCH: usize = DispatchSlot::Booking.word();
const BLOCK_SORT_DISPATCH: usize = DispatchSlot::BlockSort.word();
const RETRY_RESOURCE_DISPATCH: usize = DispatchSlot::RetryResource.word();
const CLAIM_ACTIVE_DISPATCH: usize = DispatchSlot::ClaimActive.word();
const CLAIM_RESOURCE_DISPATCH: usize = DispatchSlot::ClaimResource.word();
const MERGE_SORT_DISPATCH: usize = DispatchSlot::MergeSort.word();

mod booking;
mod capacity;
mod claims;
mod compaction;
mod dispatch;
mod owners;
mod storage;

#[cfg(test)]
mod tests;

use super::layout::{CompanyRecord, ROAD, RegionRecord, RouteCell};
use crate::simulation::storage::codes::code_word;
use capacity::{CapacityRequest, RegionCursor, WordBalance};
#[cfg(test)]
pub use dispatch::launch;
use dispatch::{
    AdmissionTerms, AdmissionTermsLaunch, FreightParticipants, SettleFreight, admit_bookings,
    admit_claims, queue_bookings,
};
pub use dispatch::{FreightLaunch, ResourceSelection, launch_buffered};
#[cfg(test)]
pub use storage::prepare_claims;
pub use storage::{
    Buffers, ClaimPreparation, ClaimStorage, ClaimWork, WaveBookings, prepare_market_claims,
    reserve_active_market, reserve_claims_for_replay, reserve_market_claims,
};
#[cfg(test)]
use storage::{ClaimAllocation, claim_work};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    Snapshot,
    Initialize,
    Queue,
    Reset,
    Propose,
    CountClaims,
    AdmitClaims,
    EmitClaims,
    SortClaims,
    #[cfg(test)]
    ClaimOffsets,
    Resolve,
    Commit,
    Release,
    Accounts,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum KernelStage {
    Snapshot,
    Initialize,
    Reset,
    Propose,
    CountClaims,
    ClaimTotal,
    EmitClaims,
    #[cfg_attr(not(test), expect(dead_code))]
    ClaimOffsets,
    Resolve,
    Commit,
    Release,
    Accounts,
    Queue(Wave),
    Fold(SharePhase),
    FoldQueue,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DispatchFusion {
    Deferred,
    Fused,
}

impl DispatchFusion {
    pub fn of(execution: Execution, storage: ClaimStorage) -> Self {
        match (execution, storage) {
            (Execution::Buffered(_), ClaimStorage::Allocated) => Self::Fused,
            _ => Self::Deferred,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SharePhase {
    Claims,
    Commit,
}

impl KernelStage {
    fn stages_retries(self, execution: Execution) -> bool {
        self == Self::Commit && execution.wave() == Wave::Initial
    }

    fn followups(self, wave: Wave) -> &'static [KernelStage] {
        match (self, wave) {
            (Self::Initialize, _) => &[Self::Queue(Wave::Initial)],
            (Self::Propose, _) => &[Self::Fold(SharePhase::Claims)],
            (Self::Commit, Wave::Initial) => &[Self::FoldQueue],
            (Self::Commit, Wave::Retry) => &[Self::Fold(SharePhase::Commit)],
            (Self::CountClaims, _) => &[Self::ClaimTotal],
            _ => &[],
        }
    }
}

#[derive(Clone, Copy)]
enum StageRoute {
    Kernel(KernelStage),
    Queue,
    AdmitClaims,
    SortClaims,
}

impl From<Stage> for StageRoute {
    fn from(stage: Stage) -> Self {
        match stage {
            Stage::Snapshot => Self::Kernel(KernelStage::Snapshot),
            Stage::Initialize => Self::Kernel(KernelStage::Initialize),
            Stage::Queue => Self::Queue,
            Stage::Reset => Self::Kernel(KernelStage::Reset),
            Stage::Propose => Self::Kernel(KernelStage::Propose),
            Stage::CountClaims => Self::Kernel(KernelStage::CountClaims),
            Stage::AdmitClaims => Self::AdmitClaims,
            Stage::EmitClaims => Self::Kernel(KernelStage::EmitClaims),
            Stage::SortClaims => Self::SortClaims,
            #[cfg(test)]
            Stage::ClaimOffsets => Self::Kernel(KernelStage::ClaimOffsets),
            Stage::Resolve => Self::Kernel(KernelStage::Resolve),
            Stage::Commit => Self::Kernel(KernelStage::Commit),
            Stage::Release => Self::Kernel(KernelStage::Release),
            Stage::Accounts => Self::Kernel(KernelStage::Accounts),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Execution {
    Immediate(Wave),
    Buffered(Wave),
}

impl Execution {
    pub fn wave(self) -> Wave {
        match self {
            Self::Immediate(wave) | Self::Buffered(wave) => wave,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Wave {
    Initial,
    Retry,
}

impl Wave {
    pub(super) const fn progress(self) -> usize {
        match self {
            Self::Initial => ProgressWords::INITIAL,
            Self::Retry => ProgressWords::RETRY,
        }
    }

    pub(super) const fn origin(self) -> u32 {
        match self {
            Self::Initial => 32,
            Self::Retry => 33,
        }
    }

    pub fn next(self, claims: ClaimWork) -> Option<Self> {
        match (self, claims) {
            (Self::Initial, ClaimWork::Ready) => Some(Self::Retry),
            _ => None,
        }
    }
}

#[cube]
fn execution_enabled(progress: &[u32], control: &[u32], #[comptime] execution: Execution) -> bool {
    match comptime!(execution) {
        Execution::Immediate(_) => true,
        Execution::Buffered(Wave::Initial) => KernelFaults::load(control).is_empty(),
        Execution::Buffered(Wave::Retry) => {
            progress[comptime!(Wave::Retry.progress())] > 0
                && KernelFaults::load(control).is_empty()
        }
    }
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BookingState { Pending = 0, Ready = 1, Complete = 2, Retrying = 3 }
}

#[derive(CubeType, CubeLaunch)]
struct FreightParameters {
    #[cube(comptime)]
    clock: MarketClock,
    #[cube(comptime)]
    discovery: Discovery,
    #[cube(comptime)]
    scan: parallel::ScanMode,
    good: u32,
    day: u32,
    count: u32,
    offset: u32,
    sort_count: u32,
    sort_source: u32,
}

impl From<&EconomyParameters> for FreightParametersLaunch {
    fn from(parameters: &EconomyParameters) -> Self {
        Self {
            clock: parameters.clock,
            discovery: parameters.discovery,
            scan: parameters.scan,
            good: parameters.good,
            day: parameters.day,
            count: parameters.count,
            offset: parameters.offset,
            sort_count: parameters.sort_count,
            sort_source: parameters.sort_source,
        }
    }
}

#[cube]
impl FreightParameters {
    fn refresh(&mut self, config: &EconomyConfig) {
        if comptime!(self.clock == MarketClock::Device) {
            self.day = clock_word(config, MarketClockLayout::DAY);
            self.good = clock_word(config, MarketClockLayout::GOOD);
        }
    }

    fn active(&self, control: &[u32]) -> u32 {
        orders::active_count(control, comptime!(self.discovery), self.sort_count)
    }
}

#[derive(CubeType, CubeLaunch)]
struct FreightSettlementInput {
    state: Box<[u32]>,
    actors: Box<[u32]>,
    spatial: Box<[u32]>,
    config: EconomySettings,
    proposals: Box<[u32]>,
    scratch: Box<[u32]>,
    control: Box<[u32]>,
    resources: Box<[u32]>,
    accounts: Box<[u32]>,
    bookings: Box<[u32]>,
    queue: Box<[u32]>,
    claims: Box<[u32]>,
    claim_source: u32,
    claim_offsets: u32,
    progress: Box<[u32]>,
    share_start: u32,
    share_chunks: u32,
    terms: AdmissionTerms,
    parameters: FreightParameters,
    #[cube(comptime)]
    stage: KernelStage,
    #[cube(comptime)]
    fusion: DispatchFusion,
    #[cube(comptime)]
    resource_selection: ResourceSelection,
    #[cube(comptime)]
    execution: Execution,
}

#[derive(CubeType)]
struct FreightSettlementTiles {
    state: Words,
    actors: ActorTable,
    spatial: Words,
    config: EconomyConfig,
    proposals: Words,
    scratch: Words,
    control: Box<[u32]>,
    resources: Box<[u32]>,
    accounts: Box<[u32]>,
    bookings: Words,
    queue: Words,
    claims: Words,
    claim_source: u32,
    claim_offsets: u32,
    progress: Box<[u32]>,
    share_start: u32,
    share_chunks: u32,
    terms: AdmissionTerms,
    parameters: FreightParameters,
    #[cube(comptime)]
    stage: KernelStage,
    #[cube(comptime)]
    fusion: DispatchFusion,
    #[cube(comptime)]
    resource_selection: ResourceSelection,
    #[cube(comptime)]
    execution: Execution,
}

#[cube]
impl FreightSettlementTiles {
    fn of(input: FreightSettlementInput) -> FreightSettlementTiles {
        FreightSettlementTiles {
            state: Words::buffer(&input.state),
            actors: ActorTable::buffer(&input.actors),
            spatial: Words::buffer(&input.spatial),
            config: EconomyConfig::of(input.config),
            proposals: Words::buffer(&input.proposals),
            scratch: Words::buffer(&input.scratch),
            control: input.control,
            resources: input.resources,
            accounts: input.accounts,
            bookings: Words::buffer(&input.bookings),
            queue: Words::buffer(&input.queue),
            claims: Words::buffer(&input.claims),
            claim_source: input.claim_source,
            claim_offsets: input.claim_offsets,
            progress: input.progress,
            share_start: input.share_start,
            share_chunks: input.share_chunks,
            terms: input.terms,
            parameters: input.parameters,
            stage: comptime!(input.stage),
            fusion: comptime!(input.fusion),
            resource_selection: comptime!(input.resource_selection),
            execution: comptime!(input.execution),
        }
    }
}

#[cube]
impl Kernel for SettleFreight {
    type Input = FreightSettlementInput;

    fn execute(input: FreightSettlementInput, space: &Partitioning) {
        let mut input = FreightSettlementTiles::of(input);
        input.parameters.refresh(&input.config);
        for group in space {
            for unit in &group {
                let members = Members::of(space, &unit);
                if execution_enabled(&input.progress, &input.control, comptime!(input.execution)) {
                    input.settle_freight(members.item, &members);
                }
                input.settle_fused(&members);
            }
        }
    }
}

#[cube]
impl FreightSettlementTiles {
    fn tally_claims(&mut self, invocation: u32, members: &Members) {
        let shared = self.shared_bookings(members) > 0;
        if shared && self.claims_counted() {
            self.total_claims(members);
        }
        if shared {
            self.count_emissions(invocation, members);
        }
    }

    fn claims_counted(&self) -> bool {
        match comptime!(self.fusion) {
            DispatchFusion::Deferred => true.runtime(),
            DispatchFusion::Fused => self.active_bookings() > 0,
        }
    }

    fn settle_fused(&mut self, members: &Members) {
        match comptime!((self.stage, self.fusion)) {
            (KernelStage::ClaimTotal, DispatchFusion::Fused) => {
                if members.item == 0 {
                    admit_bookings(
                        &self.progress,
                        &self.control,
                        &self.terms,
                        comptime!(self.execution),
                    );
                }
            }
            (KernelStage::Queue(Wave::Initial), DispatchFusion::Fused) => {
                if self.queue_writer(comptime!(Wave::Initial), members) {
                    queue_bookings(
                        &self.progress,
                        &self.control,
                        members.width,
                        self.share_chunks,
                        comptime!(self.execution),
                    );
                }
            }
            (KernelStage::FoldQueue, DispatchFusion::Fused) => {
                if self.retry_writer(members) {
                    queue_bookings(
                        &self.progress,
                        &self.control,
                        members.width,
                        self.share_chunks,
                        comptime!(Execution::Buffered(Wave::Retry)),
                    );
                }
            }
            _ => {}
        }
    }

    fn settle_freight(&mut self, invocation: u32, members: &Members) {
        match comptime!(self.stage) {
            KernelStage::Snapshot => {
                let id = self.resource(invocation);
                let actors = self.config.actors;
                let base = id as usize * RESOURCE_WORDS + ResourceWords::BALANCE;
                if invocation == 0 {
                    self.progress[comptime!(Wave::Initial.progress())] = 0;
                    self.progress[comptime!(Wave::Retry.progress())] = 0;
                }
                if id < actors {
                    WordBalance::at(&self.resources, base)
                        .store(Ledger::new(&self.state, &self.config).value(Field::Cash, id));
                }
            }
            KernelStage::Initialize => {
                let id = self.resource(invocation);
                let actors = self.config.actors;
                let resources = actors + self.config.railway.region_count;
                let base = id as usize * RESOURCE_WORDS + ResourceWords::BALANCE;
                self.reset_resource(id);
                if id < actors {
                    let cash = Ledger::new(&self.state, &self.config).value(Field::Cash, id);
                    let available = minimum(cash, self.budget(id));
                    WordBalance::at(&self.resources, base).store(available);
                    for field in 0..ACCOUNT_WORDS {
                        self.accounts[id as usize * ACCOUNT_WORDS + field] = 0;
                    }
                }
                let queued = self.initialize_booking(invocation);
                if id >= actors && id < resources {
                    let capacity = RegionalCapacity::new(&self.config.railway, id - actors);
                    let stock = capacity.value(
                        &Ledger::new(&self.state, &self.config),
                        comptime!(RailCapacityField::Available),
                    );
                    WordBalance::at(&self.resources, base).store(stock);
                }
                self.count_queue(comptime!(Wave::Initial), invocation, queued, members);
            }
            KernelStage::Reset => self.reset_resource(self.resource(invocation)),
            KernelStage::Propose => self.chunk_bookings(comptime!(SharePhase::Claims), members),
            KernelStage::Commit => self.chunk_bookings(comptime!(SharePhase::Commit), members),
            KernelStage::EmitClaims => self.emit_booking(invocation, members),
            KernelStage::CountClaims => {
                let id = self.resource(invocation);
                let resources = self.config.actors + self.config.railway.region_count;
                let base = id as usize * RESOURCE_WORDS;
                let mut count = 0u64;
                if id < resources {
                    count = u64::cast_from(select(
                        self.contested(id),
                        self.resources[base + ResourceWords::CLAIMS],
                        0,
                    ));
                }
                self.publish_claim_count(count, members);
            }
            KernelStage::ClaimTotal => self.tally_claims(invocation, members),
            KernelStage::Queue(wave) => self.queue_stage(wave, members),
            KernelStage::Fold(phase) => self.fold_chunks(phase, members),
            KernelStage::FoldQueue => self.fold_chunks(comptime!(SharePhase::Commit), members),
            KernelStage::ClaimOffsets => self.store_claim_offset(invocation),
            KernelStage::Resolve => {
                let id = self.resource(invocation);
                let resources = self.config.actors + self.config.railway.region_count;
                if id < resources {
                    self.resolve_claims(id);
                }
            }
            KernelStage::Release => {
                let id = self.resource(invocation);
                self.release_resource(id);
            }
            KernelStage::Accounts => {
                let id = self.resource(invocation);
                self.settle_account(id);
            }
        }
    }
}
