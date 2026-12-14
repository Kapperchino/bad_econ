use crate::layout::SummaryLayout;
use anyhow::{Result, anyhow};
use bad_econ_compute::storage::flags::{ControlLayout, KernelFaults, LATCH_WORD};
use bad_econ_compute::storage::rows::word_layout;
use bad_econ_compute::storage::tiles::Words;
use bad_econ_compute::storage::words::{Ticks, equal, lt};
use bad_econ_domain::codes::{WordCode, word_codes};
use bad_econ_domain::ledger::{AuthorizationFlags, Decision, TickLayout};
use bad_econ_domain::{Good, Market};
use cubecl::prelude::*;

word_layout!(
    pub(crate) struct MarketControlLayout {
        counters: ControlLayout => COUNTERS,
        latch: u32 => LATCH,
        range_slots: u32 => RANGE_SLOTS,
        searches: u32 => SEARCHES,
        preparation_actors: u32 => PREPARATION_ACTORS,
        claim_capacity: TickLayout => CLAIM_CAPACITY,
    }
);
pub const RANGE_SLOTS_WORD: usize = MarketControlLayout::RANGE_SLOTS;
pub const SEARCHES_WORD: usize = MarketControlLayout::SEARCHES;
pub const PREPARATION_ACTORS_WORD: usize = MarketControlLayout::PREPARATION_ACTORS;
pub const CLAIM_CAPACITY_LOW_WORD: usize = MarketControlLayout::CLAIM_CAPACITY + TickLayout::LOW;
pub const CLAIM_CAPACITY_HIGH_WORD: usize = MarketControlLayout::CLAIM_CAPACITY + TickLayout::HIGH;
const _: () = assert!(
    MarketControlLayout::COUNTERS == 0
        && MarketControlLayout::LATCH == LATCH_WORD
        && MarketControlLayout::WORDS <= SummaryLayout::WEALTH_START + SummaryLayout::WEALTH_BINS
);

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
