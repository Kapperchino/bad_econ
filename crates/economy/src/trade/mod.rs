mod joint;
mod markets;
pub mod provision;

use crate::policy::MATCHING_ROUNDS;
use bad_econ_domain::{Market, Phase};

pub use markets::Markets;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Provisioning {
    Standard,
    Minimum,
    Choice,
}

#[derive(Clone, Copy)]
struct MatchingRound(usize);

impl MatchingRound {
    const FIRST: Self = Self(0);
    const LAST: Self = Self(MATCHING_ROUNDS - 1);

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
struct MarketTurn {
    market: Market,
    phase: Phase,
    round: MatchingRound,
    provisioning: Provisioning,
}

impl MarketTurn {
    fn standard(market: Market, phase: Phase, round: MatchingRound) -> Self {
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
