pub mod clearing;
pub mod context;
pub mod feedback;
mod markets;
mod preparation;
pub mod provision;
pub mod round;
mod settlement;
pub mod submission;

use crate::market::producer_bids::BidRound;
pub use crate::market::work::MarketWork;
pub use crate::{
    buffers::PhaseBuffers,
    flags,
    market::{demand::ConsumerReserves, orders, search},
    parameters::{EconomyParameters, MarketClock},
    policy::MATCHING_ROUNDS,
    subsystem::Trace,
    transport::{BookingProgress, RouteAvailability},
};
use anyhow::Result;
use bad_econ_compute::gpu::control::ControlWords;
pub use bad_econ_domain::{ActorRows, Good, Market, Phase, StoreNetwork, food::FoodIncome};

pub(crate) use clearing::MarketClearing;
pub(crate) use context::MarketContext;
pub(crate) use feedback::{FeedbackJournal, FeedbackStages};
pub use markets::{Markets, MarketsRef};
pub use provision::ProvisionMarket;
pub use round::MarketRound;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MarketReplay {
    Reusable,
    RegistryGrowth,
}

impl MarketReplay {
    fn clock(self, market: Market) -> MarketClock {
        match (self, market) {
            (Self::Reusable, _) => MarketClock::Device,
            (
                Self::RegistryGrowth,
                Market::Consumer(
                    Good::Bread
                    | Good::Coal
                    | Good::Wood
                    | Good::LuxuryClothes
                    | Good::LuxuryFurniture,
                )
                | Market::Input(Good::Grain | Good::Flour | Good::Bread | Good::Construction),
            ) => MarketClock::Scalars,
            (Self::RegistryGrowth, Market::Consumer(_) | Market::Input(_)) => MarketClock::Device,
            (Self::RegistryGrowth, _) => MarketClock::Scalars,
        }
    }
}

pub enum MatchingState {
    Searching,
    DeviceInput {
        capacity: usize,
    },
    BreadOrders {
        capacity: usize,
        queue: CheckoutQueue,
    },
    Exhausted,
}

impl From<BookingProgress> for MatchingState {
    fn from(progress: BookingProgress) -> Self {
        match progress {
            BookingProgress::Searching => Self::Searching,
            BookingProgress::Exhausted => Self::Exhausted,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CheckoutQueue {
    Bitmap,
    Tile,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Provisioning {
    Standard,
    Minimum,
    Choice,
    Nonfuel { reserves: ConsumerReserves },
}

impl Provisioning {
    pub(super) fn rounds(self, standard: usize) -> usize {
        match self {
            Self::Standard | Self::Nonfuel { .. } => standard,
            Self::Minimum => MATCHING_ROUNDS - 1,
            Self::Choice => 1,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MarketScale {
    Small,
    Large(LargeTier),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LargeTier {
    Batchable,
    Regional,
}

impl MarketScale {
    const LARGE: usize = 4096;
    pub const REGIONAL: usize = search::road::CANDIDATE_BUYERS;

    pub fn of(actors: usize) -> Self {
        match actors {
            ..Self::LARGE => Self::Small,
            Self::LARGE..Self::REGIONAL => Self::Large(LargeTier::Batchable),
            _ => Self::Large(LargeTier::Regional),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatchingRound(usize);

impl MatchingRound {
    pub const FIRST: Self = Self(0);
    pub(crate) const LAST: Self = Self(MATCHING_ROUNDS - 1);

    pub const fn new(index: usize) -> Self {
        Self(index)
    }

    const fn index(self) -> usize {
        self.0
    }

    const fn next(self) -> Self {
        self.after(1)
    }

    const fn after(self, rounds: usize) -> Self {
        Self(self.0 + rounds)
    }

    fn parameter(self, provisioning: Provisioning) -> u32 {
        match provisioning {
            Provisioning::Standard | Provisioning::Nonfuel { .. } => self.0 as u32,
            Provisioning::Minimum => Self::FIRST.0 as u32,
            Provisioning::Choice => Self::LAST.0 as u32,
        }
    }
}

#[derive(Clone, Copy)]
pub struct MarketTurn {
    pub market: Market,
    pub phase: Phase,
    pub trace: Trace,
    pub round: MatchingRound,
    pub provisioning: Provisioning,
}

impl MarketTurn {
    pub fn standard(market: Market, phase: Phase, trace: Trace, round: MatchingRound) -> Self {
        Self {
            market,
            phase,
            trace,
            round,
            provisioning: Provisioning::Standard,
        }
    }

    fn provision(
        market: Market,
        trace: Trace,
        round: MatchingRound,
        provisioning: Provisioning,
    ) -> Self {
        Self {
            market,
            phase: Phase::ProvisionPurchase,
            trace,
            round,
            provisioning,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CheckoutPool {
    Pooled,
    Separate,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BreadIndex {
    Complete,
    Partial,
}

impl BreadIndex {
    fn read(words: &ControlWords) -> Result<Self> {
        Ok(match words.word(flags::BREAD_INDEX_WORD)? {
            1 => Self::Complete,
            _ => Self::Partial,
        })
    }
}

#[derive(Clone, Copy)]
enum CheckoutBatch {
    Pooled,
    Single,
}

impl CheckoutBatch {
    fn first_word(self) -> usize {
        match self {
            Self::Pooled => flags::SEARCHES_WORD,
            Self::Single => flags::BREAD_FILLED_WORD,
        }
    }
}

#[derive(Clone, Copy)]
struct InputOrders {
    count: usize,
    routing: RouteAvailability,
}

#[derive(Clone, Copy)]
pub(crate) enum BidRequest {
    Open(MarketTurn),
    Continue(EconomyParameters),
}

impl BidRequest {
    fn round(self) -> BidRound {
        match self {
            Self::Open(_) => BidRound::Open,
            Self::Continue(_) => BidRound::Continue,
        }
    }
}
