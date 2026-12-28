use crate::flags::{InputMarket, MarketFlag};
use bad_econ_core::parameters;
use bad_econ_domain::Good;
use cubecl::prelude::*;

#[parameters]
pub struct EconomyParameters {
    day: u32,
    matching_round: u32,
    settlement_rotation: u32,
    market_lot: u32,
    #[cube(comptime)]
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

#[cube]
impl EconomyParameters {
    pub fn early_round(&self) -> bool {
        self.matching_round + 1 < super::policy::MATCHING_ROUNDS as u32
    }

    pub fn traded_good(&self) -> u32 {
        match comptime!(self.market) {
            MarketFlag::Input(InputMarket::Grain) => u32::new(Good::Grain as i64),
            MarketFlag::Input(InputMarket::Flour) => u32::new(Good::Flour as i64),
            MarketFlag::Input(InputMarket::Construction) => u32::new(Good::Construction as i64),
            MarketFlag::Input(InputMarket::Other) | MarketFlag::Consumer(_) => self.good,
            MarketFlag::Household => u32::new(Good::Bread as i64),
            _ => u32::new(0),
        }
    }
}
