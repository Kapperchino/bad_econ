mod clearing;
mod context;
mod feedback;
mod freight;
mod preparation;
mod provision;
mod round;
mod settlement;
mod submission;
#[cfg(test)]
mod tests;

use crate::simulation::economy::market::producer_bids::BidRound;
use crate::{
    domain::{ActorRows, Good, Market, Phase, StoreNetwork, food::FoodIncome},
    simulation::{
        Device, Trace,
        economy::{
            buffers::PhaseBuffers,
            flags::{self},
            market::{demand::ConsumerReserves, orders, search},
            parameters::{EconomyParameters, MarketClock},
            policy::MATCHING_ROUNDS,
            transport::railway::RouteAvailability,
        },
        gpu::control::ControlWords,
    },
};
use anyhow::Result;

pub(crate) use clearing::MarketClearing;
pub(crate) use context::MarketContext;
pub(crate) use feedback::{FeedbackJournal, FeedbackStages};
pub(super) use freight::{FreightActivity, FreightExecution};
pub(crate) use provision::ProvisionMarket;
use round::MarketRound;

pub(crate) struct MarketWork {
    pub(crate) work: PhaseBuffers,
    pub(crate) searches: orders::SearchBuffers,
}

impl MarketWork {
    pub(crate) fn new(work: PhaseBuffers, searches: orders::SearchBuffers) -> Self {
        Self { work, searches }
    }

    pub(crate) fn resized(
        &mut self,
        device: &Device,
        rows: &ActorRows,
        actors: usize,
        stores: StoreNetwork,
    ) -> Self {
        let searches = self.searches.resized(device, rows);
        Self {
            work: self.work.resized(device, actors, stores),
            searches,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MarketReplay {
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

pub(crate) enum MatchingState {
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CheckoutQueue {
    Bitmap,
    Tile,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Provisioning {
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
enum MarketScale {
    Small,
    Large(LargeTier),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LargeTier {
    Batchable,
    Regional,
}

impl MarketScale {
    const LARGE: usize = 4096;
    const REGIONAL: usize = search::road::CANDIDATE_BUYERS;

    fn of(actors: usize) -> Self {
        match actors {
            ..Self::LARGE => Self::Small,
            Self::LARGE..Self::REGIONAL => Self::Large(LargeTier::Batchable),
            _ => Self::Large(LargeTier::Regional),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MatchingRound(usize);

impl MatchingRound {
    pub(crate) const FIRST: Self = Self(0);
    pub(crate) const LAST: Self = Self(MATCHING_ROUNDS - 1);

    pub(crate) const fn new(index: usize) -> Self {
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
pub(crate) struct MarketTurn {
    pub(crate) market: Market,
    pub(crate) phase: Phase,
    pub(crate) trace: Trace,
    pub(crate) round: MatchingRound,
    pub(crate) provisioning: Provisioning,
}

impl MarketTurn {
    pub(crate) fn standard(
        market: Market,
        phase: Phase,
        trace: Trace,
        round: MatchingRound,
    ) -> Self {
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
enum MarketFreight {
    Railed,
    Unrailed,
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
