use super::*;
use crate::buffers::DeviceEconomy;
use crate::parameters::{MarketClock, MarketClockLayout, clock_word};
use bad_econ_domain::enumerated;
pub use bad_econ_world::transport::rail::FreightBuffers;

use crate::scratch::TailSlot;
use bad_econ_compute::storage::rows::word_layout;
use bad_econ_domain::codes::word_codes;
use bad_econ_domain::ledger::TickLayout;

pub const FREIGHT_RESOURCE_WORDS: usize = 11;
pub const FREIGHT_ACCOUNT_WORDS: usize = 11;
pub const FREIGHT_BOOKING_WORDS: usize = 12;
pub const FREIGHT_QUEUE_WORDS: usize = 2;
pub const FREIGHT_CLAIM_WORDS: usize = 5;
pub const FREIGHT_CLAIM_SORT_WORDS: usize = 2;
pub const FREIGHT_DISPATCH_WORDS: usize = 24;
pub const FREIGHT_PROGRESS_WORDS: usize = 5;
pub const FREIGHT_FUSED_WORDS: usize = 9;
pub(crate) const FREIGHT_SHARE_WORDS: usize = 7;
const FREIGHT_SHARE_BUDGET: usize = 1 << 22;
const FREIGHT_SHARE_CHUNKS: usize = 64;
pub const FREIGHT_TALLY_WORDS: usize = FREIGHT_SHARE_CHUNKS;

pub(crate) fn freight_share_chunks(keys: usize) -> usize {
    (FREIGHT_SHARE_BUDGET / (keys.max(1) * FREIGHT_SHARE_WORDS)).clamp(1, FREIGHT_SHARE_CHUNKS)
}

pub fn freight_share_words(keys: usize) -> usize {
    freight_share_chunks(keys) * keys.max(1) * FREIGHT_SHARE_WORDS
}

word_layout!(pub struct ResourceWords {
    balance: TickLayout => BALANCE,
    requested: TickLayout => REQUESTED,
    consumed: TickLayout => CONSUMED,
    preferred: TickLayout => PREFERRED,
    request_overflow: u32 => REQUEST_OVERFLOW,
    preferred_overflow: u32 => PREFERRED_OVERFLOW,
    claims: u32 => CLAIMS,
});

word_layout!(pub struct AccountWords {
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

pub const DISPATCH_WORDS: usize = DispatchSlot::ALL.len() * DispatchSlot::WORDS;

word_layout!(pub(super) struct FreightProgress {
    counters: ProgressWords => COUNTERS,
    dispatches: [u32; DISPATCH_WORDS] => DISPATCHES,
    tallies: [u32; FREIGHT_TALLY_WORDS] => TALLIES,
});

pub const RESOURCE_WORDS: usize = ResourceWords::WORDS;
const CLAIM_TALLIES: usize = FreightProgress::WORDS;
pub const ACCOUNT_WORDS: usize = AccountWords::WORDS;
pub const CLAIM_COUNT: usize = ProgressWords::CLAIM_COUNT;
pub const CLAIM_CURSOR: usize = ProgressWords::CLAIM_CURSOR;

const _: () = assert!(
    ResourceWords::WORDS == FREIGHT_RESOURCE_WORDS
        && AccountWords::WORDS == FREIGHT_ACCOUNT_WORDS
        && ClaimWords::WORDS == FREIGHT_CLAIM_WORDS
        && BookingWords::WORDS == FREIGHT_BOOKING_WORDS
        && ShareWords::WORDS == FREIGHT_SHARE_WORDS
        && ShareWords::PRIMARY_OVERFLOW == ShareWords::PRIMARY + 2
        && ShareWords::SECONDARY_OVERFLOW == ShareWords::SECONDARY + 2
        && ProgressWords::WORDS == FREIGHT_PROGRESS_WORDS
        && FreightProgress::COUNTERS == 0
        && DISPATCH_WORDS == FREIGHT_DISPATCH_WORDS + FREIGHT_FUSED_WORDS
);

enumerated! {
    #[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
    pub enum DispatchSlot {
        Resource,
        Initialize,
        Booking,
        BlockSort,
        RetryResource,
        ClaimActive,
        ClaimResource,
        MergeSort,
        ClaimTotal,
        QueueScatter,
        ShareChunks,
    }
}

impl DispatchSlot {
    const WORDS: usize = 3;

    pub const fn word(self) -> usize {
        self as usize * Self::WORDS
    }

    const fn progress_word(self) -> usize {
        FreightProgress::DISPATCHES + self.word()
    }
}

pub mod booking;
pub mod capacity;
pub mod claims;
pub mod compaction;
pub mod dispatch;
pub mod owners;
pub mod storage;
pub mod trade;

use super::CompanyRecord;
use super::layout::{ROAD, RegionRecord, RouteCell};
use bad_econ_compute::storage::codes::code_word;
use booking::BookingRound;
use capacity::{AccountSettlement, BalanceSnapshot, Initialization, Release, WordBalance};
use claims::{ClaimCount, ClaimEmission, Resolution};
use compaction::QueueScatter;
#[cfg(any(test, feature = "testing"))]
pub use dispatch::launch;
use dispatch::{
    AdmissionTerms, AdmissionTermsLaunch, FreightParticipants, admit_bookings, admit_claims,
    queue_bookings,
};
pub use dispatch::{FreightLaunch, ResourceSelection, launch_buffered};
use owners::ShareFold;
pub use storage::{
    ClaimPreparation, ClaimStorage, ClaimWork, admission_terms, freight_buffers,
    prepare_market_claims, reserve_active_market, reserve_claims_for_replay, reserve_market_claims,
    share_start, updated_buffers,
};
#[cfg(any(test, feature = "testing"))]
pub use storage::{claim_tensors, prepare_claims};
pub use trade::FreightTrade;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    Snapshot,
    Initialize,
    Queue,
    Propose,
    CountClaims,
    AdmitClaims,
    EmitClaims,
    SortClaims,
    Resolve,
    Commit,
    Release,
    Accounts,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelStage {
    Snapshot,
    Initialize,
    Propose,
    CountClaims,
    ClaimTotal,
    EmitClaims,
    Resolve,
    Commit,
    Release,
    Accounts,
    Queue,
    Fold(SharePhase),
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
pub enum SharePhase {
    Claims,
    Commit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum RetryRole {
    Stage,
    Scatter,
    Idle,
}

impl KernelStage {
    fn retry_role(self, execution: Execution) -> RetryRole {
        match (self, execution.wave()) {
            (Self::Commit, Wave::Initial) => RetryRole::Stage,
            (Self::Fold(SharePhase::Commit), Wave::Initial) => RetryRole::Scatter,
            _ => RetryRole::Idle,
        }
    }

    fn followups(self) -> &'static [KernelStage] {
        match self {
            Self::Initialize => &[Self::Queue],
            Self::Propose => &[Self::Fold(SharePhase::Claims)],
            Self::Commit => &[Self::Fold(SharePhase::Commit)],
            Self::CountClaims => &[Self::ClaimTotal],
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
            Stage::Propose => Self::Kernel(KernelStage::Propose),
            Stage::CountClaims => Self::Kernel(KernelStage::CountClaims),
            Stage::AdmitClaims => Self::AdmitClaims,
            Stage::EmitClaims => Self::Kernel(KernelStage::EmitClaims),
            Stage::SortClaims => Self::SortClaims,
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

    pub(super) const fn origin(self) -> TailSlot {
        match self {
            Self::Initial => TailSlot::InitialQueue,
            Self::Retry => TailSlot::RetryQueue,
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
pub enum BookingState { Pending = 0, Ready = 1, Complete = 2, Retrying = 3 }
}

#[derive(CubeType, CubeLaunch)]
pub struct FreightParameters {
    #[cube(comptime)]
    clock: MarketClock,
    #[cube(comptime)]
    scan: parallel::ScanMode,
    good: u32,
    day: u32,
    count: u32,
    sort_source: u32,
}

impl From<&EconomyParameters> for FreightParametersLaunch {
    fn from(parameters: &EconomyParameters) -> Self {
        Self {
            clock: parameters.clock,
            scan: parameters.scan,
            good: parameters.good,
            day: parameters.day,
            count: parameters.count,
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
        crate::dispatch::active(control)
    }
}

#[derive(CubeType, CubeLaunch)]
pub struct FreightSettlementInput {
    pub state: Words,
    pub actors: ActorTable,
    pub spatial: Words,
    pub config: EconomyConfig,
    pub proposals: Words,
    pub scratch: Words,
    pub control: Box<[u32]>,
    pub resources: Box<[u32]>,
    pub accounts: Box<[u32]>,
    pub bookings: Words,
    pub queue: Words,
    pub claims: Words,
    pub claim_source: u32,
    pub claim_capacity: u32,
    pub progress: Box<[u32]>,
    pub share_start: u32,
    pub share_chunks: u32,
    pub terms: AdmissionTerms,
    pub parameters: FreightParameters,
    #[cube(comptime)]
    pub stage: KernelStage,
    #[cube(comptime)]
    pub fusion: DispatchFusion,
    #[cube(comptime)]
    pub resource_selection: ResourceSelection,
    #[cube(comptime)]
    pub execution: Execution,
}

impl<'a> From<&'a mut FreightSettlementInputExpand> for &'a FreightSettlementInputExpand {
    fn from(input: &'a mut FreightSettlementInputExpand) -> Self {
        input
    }
}

#[cube]
impl FreightSettlementInput {
    fn settle_fused(&mut self, members: &Members) {
        match comptime!((self.stage, self.fusion, self.execution.wave())) {
            (KernelStage::ClaimTotal, DispatchFusion::Fused, _) => {
                if members.item == 0 {
                    admit_bookings(
                        &mut self.progress,
                        &mut self.control,
                        &self.terms,
                        comptime!(self.execution),
                    );
                }
            }
            (KernelStage::Queue, DispatchFusion::Fused, _) => {
                if QueueScatter::new(self).writer(members) {
                    queue_bookings(
                        &mut self.progress,
                        &self.control,
                        members.width,
                        self.share_chunks,
                        comptime!(self.execution),
                    );
                }
            }
            (KernelStage::Release, DispatchFusion::Fused, Wave::Initial) => {
                if members.item == 0 {
                    queue_bookings(
                        &mut self.progress,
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

    fn settle_freight(&self, invocation: u32, members: &Members) {
        match comptime!(self.stage) {
            KernelStage::Snapshot => BalanceSnapshot::new(self).run(invocation),
            KernelStage::Initialize => Initialization::new(self).run(invocation, members),
            KernelStage::Propose => {
                BookingRound::new(self).run(comptime!(SharePhase::Claims), members)
            }
            KernelStage::Commit => {
                BookingRound::new(self).run(comptime!(SharePhase::Commit), members)
            }
            KernelStage::EmitClaims => ClaimEmission::new(self).emit(invocation, members),
            KernelStage::CountClaims => ClaimCount::new(self).run(invocation, members),
            KernelStage::ClaimTotal => ClaimEmission::new(self).tally(invocation, members),
            KernelStage::Queue => QueueScatter::new(self).run(members),
            KernelStage::Fold(phase) => ShareFold::new(self).run(phase, members),
            KernelStage::Resolve => Resolution::new(self).run(invocation),
            KernelStage::Release => Release::new(self).run(invocation),
            KernelStage::Accounts => AccountSettlement::new(self).run(invocation),
        }
    }
}
