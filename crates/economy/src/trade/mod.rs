pub mod clearing;
pub mod context;
mod joint;
mod markets;
pub mod provision;

pub use crate::{flags, parameters::EconomyParameters, policy::MATCHING_ROUNDS, subsystem::Trace};
pub use bad_econ_domain::{ActorRows, Good, Market, Phase, StoreNetwork, food::FoodIncome};

pub(crate) use clearing::MarketClearing;
pub(crate) use context::MarketContext;
pub use markets::{Markets, MarketsRef};
pub use provision::ProvisionMarket;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Provisioning {
    Standard,
    Minimum,
    Choice,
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

    fn parameter(self, provisioning: Provisioning) -> u32 {
        match provisioning {
            Provisioning::Standard => self.0 as u32,
            Provisioning::Minimum => Self::FIRST.0 as u32,
            Provisioning::Choice => Self::LAST.0 as u32,
        }
    }
}

#[derive(Clone, Copy)]
pub struct MarketTurn {
    pub market: Market,
    pub phase: Phase,
    pub round: MatchingRound,
    pub provisioning: Provisioning,
}

impl MarketTurn {
    pub fn standard(market: Market, phase: Phase, round: MatchingRound) -> Self {
        Self {
            market,
            phase,
            round,
            provisioning: Provisioning::Standard,
        }
    }

    fn provision(market: Market, round: MatchingRound, provisioning: Provisioning) -> Self {
        Self {
            market,
            phase: Phase::ProvisionPurchase,
            round,
            provisioning,
        }
    }
}
