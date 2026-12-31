use crate::flags::{InputMarket, MarketFlag};
use bad_econ_core::model::prelude::*;
use bad_econ_core::parameters;
use bad_econ_domain::Good;

#[parameters]
pub struct EconomyParameters {
    day: u32,
    matching_round: u32,
    settlement_rotation: u32,
    market_lot: u32,
    #[fixed]
    market: MarketFlag,
    good: u32,
}

impl EconomyParameters {
    pub fn new(market: MarketFlag) -> Self {
        Self {
            day: 0,
            matching_round: 0,
            settlement_rotation: 0,
            market_lot: 0,
            market,
            good: 0,
        }
    }
}

#[calculation]
impl EconomyParameters {
    pub fn early_round(&self) -> bool {
        self.matching_round + 1 < super::policy::MATCHING_ROUNDS as u32
    }

    pub fn traded_good(&self) -> u32 {
        match const { self.market } {
            MarketFlag::Input(InputMarket::Grain) => const { Good::Grain as u32 },
            MarketFlag::Input(InputMarket::Flour) => const { Good::Flour as u32 },
            MarketFlag::Input(InputMarket::Construction) => const { Good::Construction as u32 },
            MarketFlag::Input(InputMarket::Other) | MarketFlag::Consumer(_) => self.good,
            MarketFlag::Household => const { Good::Bread as u32 },
            _ => 0u32,
        }
    }
}
