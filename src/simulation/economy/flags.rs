use crate::domain::codes::{WordCode, word_codes};
use crate::domain::{Good, Market};
use crate::ledger::{AuthorizationFlags, Decision, TickLayout};
use crate::simulation::economy::layout::SummaryLayout;
use crate::simulation::storage::flags::{
    CONTROL_WORDS, ControlLayout, FAULT_WORD, FaultWords, KernelFaults,
};
use crate::simulation::storage::rows::word_layout;
use crate::simulation::storage::tiles::Words;
use crate::simulation::storage::words::{Ticks, equal, lt};
use anyhow::{Result, anyhow};
use cubecl::prelude::*;

word_layout!(
    pub(in crate::simulation) struct MarketControlLayout {
        counters: ControlLayout => COUNTERS,
        latch: u32 => LATCH,
        range_slots: u32 => RANGE_SLOTS,
        searches: u32 => SEARCHES,
        preparation_actors: u32 => PREPARATION_ACTORS,
        wide_orders: u32 => WIDE_ORDERS,
        empty_orders: u32 => EMPTY_ORDERS,
        claim_capacity: TickLayout => CLAIM_CAPACITY,
        minimum_quote: u32 => MINIMUM_QUOTE,
        grain_firms: u32 => GRAIN_FIRMS,
        unmatched: u32 => UNMATCHED,
        bread_filled: u32 => BREAD_FILLED,
    }
);
pub(in crate::simulation) const LATCH_WORD: usize = MarketControlLayout::LATCH;
pub(in crate::simulation) const RANGE_SLOTS_WORD: usize = MarketControlLayout::RANGE_SLOTS;
pub(in crate::simulation) const SEARCHES_WORD: usize = MarketControlLayout::SEARCHES;
pub(in crate::simulation) const PREPARATION_ACTORS_WORD: usize =
    MarketControlLayout::PREPARATION_ACTORS;
pub(in crate::simulation) const WIDE_ORDERS_WORD: usize = MarketControlLayout::WIDE_ORDERS;
pub(in crate::simulation) const INPUT_RAIL_WORD: usize = WIDE_ORDERS_WORD;
pub(in crate::simulation) const EMPTY_ORDERS_WORD: usize = MarketControlLayout::EMPTY_ORDERS;
pub(in crate::simulation) const CLAIM_CAPACITY_LOW_WORD: usize =
    MarketControlLayout::CLAIM_CAPACITY + TickLayout::LOW;
pub(in crate::simulation) const CLAIM_CAPACITY_HIGH_WORD: usize =
    MarketControlLayout::CLAIM_CAPACITY + TickLayout::HIGH;
pub(in crate::simulation) const MINIMUM_QUOTE_WORD: usize = MarketControlLayout::MINIMUM_QUOTE;
pub(in crate::simulation) const GRAIN_FIRMS_WORD: usize = MarketControlLayout::GRAIN_FIRMS;
pub(in crate::simulation) const UNMATCHED_WORD: usize = MarketControlLayout::UNMATCHED;
pub(in crate::simulation) const BREAD_INDEX_WORD: usize = UNMATCHED_WORD;
pub(in crate::simulation) const BREAD_FILLED_WORD: usize = MarketControlLayout::BREAD_FILLED;
const _: () = assert!(
    MarketControlLayout::COUNTERS == 0
        && LATCH_WORD == CONTROL_WORDS
        && MarketControlLayout::WORDS <= SummaryLayout::WEALTH_START + SummaryLayout::WEALTH_BINS
);

word_layout!(
    pub(in crate::simulation) struct FeedbackHeader {
        events: u32 => EVENTS,
        faults: FaultWords => FAULTS,
        source: u32 => SOURCE,
        latched_faults: u32 => LATCHED_FAULTS,
    }
);
pub(in crate::simulation) const FEEDBACK_EVENTS_WORD: usize = FeedbackHeader::EVENTS;
pub(in crate::simulation) const FEEDBACK_SOURCE_WORD: usize = FeedbackHeader::SOURCE;
pub(in crate::simulation) const FEEDBACK_LATCHED_FAULTS_WORD: usize =
    FeedbackHeader::LATCHED_FAULTS;
const _: () =
    assert!(FeedbackHeader::FAULTS == FAULT_WORD && FeedbackHeader::WORDS == CONTROL_WORDS);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InputMarket {
    Grain,
    Flour,
    Construction,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConsumerMarket {
    Fuel,
    Luxury,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MarketFlag {
    Labor,
    Input(InputMarket),
    Consumer(ConsumerMarket),
    Household,
    Payroll,
    Distribution,
}
impl From<Market> for MarketFlag {
    fn from(market: Market) -> Self {
        match market {
            Market::Labor => Self::Labor,
            Market::Input(Good::Grain) => Self::Input(InputMarket::Grain),
            Market::Input(Good::Flour) => Self::Input(InputMarket::Flour),
            Market::Input(Good::Construction) => Self::Input(InputMarket::Construction),
            Market::Input(_) => Self::Input(InputMarket::Other),
            Market::Consumer(Good::Coal | Good::Wood) => Self::Consumer(ConsumerMarket::Fuel),
            Market::Consumer(Good::LuxuryClothes | Good::LuxuryFurniture) => {
                Self::Consumer(ConsumerMarket::Luxury)
            }
            Market::Consumer(_) => Self::Consumer(ConsumerMarket::Other),
            Market::Household => Self::Household,
            Market::Payroll => Self::Payroll,
            Market::Distribution => Self::Distribution,
        }
    }
}

word_codes! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum EventStatus {
        Inactive = 1,
        Pending = 2,
        Accepted = 4,
        Rejected = 8,
        Faulted = 16,
    }
}
impl EventStatus {
    pub fn decision(self) -> Result<Option<Decision>> {
        match self {
            Self::Inactive => Ok(None),
            Self::Accepted => Ok(Some(Decision::Accepted)),
            Self::Rejected => Ok(Some(Decision::Rejected)),
            Self::Pending | Self::Faulted => Err(anyhow!("unfinished event: {self:?}")),
        }
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct KernelEventStatus {
    bits: u32,
}
#[cube]
impl KernelEventStatus {
    pub fn new(#[comptime] status: EventStatus) -> KernelEventStatus {
        KernelEventStatus {
            bits: comptime!(status.word()),
        }
    }
    pub fn load(statuses: &Words, index: u32) -> KernelEventStatus {
        KernelEventStatus {
            bits: statuses.get(index),
        }
    }
    pub fn store(&self, statuses: &mut Words, index: u32) {
        statuses.set(index, self.bits);
    }
    pub fn contains(&self, #[comptime] status: EventStatus) -> bool {
        self.bits & comptime!(status.word()) != 0
    }
    pub fn set(&mut self, #[comptime] status: EventStatus) {
        self.bits = comptime!(status.word());
    }
    pub fn replace(&mut self, status: KernelEventStatus) {
        self.bits = status.bits;
    }
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct KernelAuthorization {
    bits: u32,
}
#[cube]
impl KernelAuthorization {
    pub fn new(#[comptime] flags: AuthorizationFlags) -> KernelAuthorization {
        KernelAuthorization {
            bits: comptime!(flags.bits()),
        }
    }
    pub fn load(bits: u32) -> KernelAuthorization {
        KernelAuthorization { bits }
    }
    pub fn bits(&self) -> u32 {
        self.bits
    }
    pub fn permits(&self, balance: Ticks, guard: Ticks) -> bool {
        let known = self.bits & comptime!(!AuthorizationFlags::all().bits()) == 0;
        let exact = self.bits & comptime!(AuthorizationFlags::EQUAL.bits()) != 0;
        let minimum = self.bits & comptime!(AuthorizationFlags::AT_LEAST.bits()) != 0;
        known && (!exact || equal(balance, guard)) && (!minimum || !lt(balance, guard))
    }
}

#[cube]
impl KernelEventStatus {
    pub fn decide(valid: bool, faults: KernelFaults, control: &mut [u32]) -> KernelEventStatus {
        let mut status = KernelEventStatus::new(comptime!(EventStatus::Rejected));
        if valid {
            status.set(comptime!(EventStatus::Accepted));
        }
        if !faults.is_empty() {
            faults.record(control);
            status.set(comptime!(EventStatus::Faulted));
        }
        status
    }

    pub fn decide_after(
        prior: &KernelEventStatus,
        valid: bool,
        faults: KernelFaults,
        control: &mut [u32],
    ) -> KernelEventStatus {
        let mut status = KernelEventStatus::decide(valid, faults, control);
        if prior.contains(comptime!(EventStatus::Faulted)) {
            status.set(comptime!(EventStatus::Faulted));
        }
        status
    }
}
