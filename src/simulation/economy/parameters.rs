use super::configuration::scalar_launch;
use crate::domain::{Good, Phase};
use crate::simulation::storage::tiles::Words;
use crate::simulation::{
    parallel::ScanMode,
    storage::{
        flags::{InputMarket, MarketFlag},
        rows::word_layout,
    },
};
use cubecl::prelude::*;

word_layout!(
    pub(in crate::simulation) struct MarketClockLayout {
        day: u32 => DAY,
        settlement_rotation: u32 => SETTLEMENT_ROTATION,
        good: u32 => GOOD,
        heating: u32 => HEATING,
        matching_round: u32 => MATCHING_ROUND,
    }
);

impl MarketClockLayout {
    pub const START: usize = Good::COUNT;
    pub const END: usize = Self::START + Self::WORDS;
}

#[cube]
fn clock_index(#[comptime] word: usize) -> u32 {
    comptime!((MarketClockLayout::START + word) as u32)
}

#[cube]
pub(in crate::simulation) fn clock_word(
    config: &crate::simulation::economy::configuration::EconomyConfig,
    #[comptime] word: usize,
) -> u32 {
    config.market_table.get(clock_index(word))
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum Discovery {
    #[cfg(test)]
    Linear,
    #[cfg(test)]
    Original,
    Indexed,
}

impl Discovery {
    pub fn indexed(self) -> bool {
        match self {
            #[cfg(test)]
            Self::Linear => false,
            _ => true,
        }
    }
}

scalar_launch! {
    #[derive(CubeType, CubeLaunch, Clone, Copy)]
    pub struct EconomyParameters => EconomyParametersLaunch {
        #[cube(comptime)]
        pub clock: MarketClock,
        #[cube(comptime)]
        pub commercial_metrics: super::configuration::Feature,
        #[cube(comptime)]
        pub scan: ScanMode,
        #[cube(comptime)]
        pub empty_orders: EmptyOrderMode,
        pub day: u32,
        pub matching_round: u32,
        pub settlement_rotation: u32,
        #[cube(comptime)]
        pub phase: Phase,
        #[cube(comptime)]
        pub market: MarketFlag,
        pub good: u32,
        #[cube(comptime)]
        pub discovery: Discovery,
        pub offset: u32,
        pub count: u32,
        pub status_start: u32,
        pub sort_source: u32,
        pub sort_width: u32,
        pub sort_count: u32,
    }
}

#[cube]
impl EconomyParameters {
    pub fn write_clock(&self, clock: &mut Words, heating: u32) {
        clock.set(clock_index(MarketClockLayout::DAY), self.day);
        clock.set(
            clock_index(MarketClockLayout::SETTLEMENT_ROTATION),
            self.settlement_rotation,
        );
        clock.set(clock_index(MarketClockLayout::GOOD), self.good);
        clock.set(clock_index(MarketClockLayout::HEATING), heating);
        clock.set(
            clock_index(MarketClockLayout::MATCHING_ROUND),
            self.matching_round,
        );
    }

    pub fn refresh(&mut self, config: &mut super::configuration::EconomyConfig) {
        if comptime!(self.clock == MarketClock::Device) {
            self.day = clock_word(&*config, MarketClockLayout::DAY);
            self.settlement_rotation = clock_word(&*config, MarketClockLayout::SETTLEMENT_ROTATION);
            self.good = clock_word(&*config, MarketClockLayout::GOOD);
            self.matching_round = clock_word(&*config, MarketClockLayout::MATCHING_ROUND);
            config.heating_per_person = clock_word(&*config, MarketClockLayout::HEATING);
        }
    }

    pub fn early_round(&self) -> bool {
        self.matching_round + 1 < super::policy::MATCHING_ROUNDS as u32
    }

    pub fn supplier_limit(&self) -> u32 {
        select(
            comptime!(self.market == MarketFlag::Input(InputMarket::Grain)),
            super::policy::GRAIN_MARKET_QUOTES,
            super::policy::DISCOVERY_CANDIDATES,
        )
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

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum MarketClock {
    Scalars,
    Device,
}

#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
pub enum EmptyOrderMode {
    #[default]
    Settle,
    FeedbackOnly,
}

scalar_launch! {
    #[derive(CubeType, CubeLaunch, Clone, Copy, Default)]
    pub struct SchedulerParameters => SchedulerParametersLaunch {
        pub count: u32,
        pub width: u32,
        pub source: u32,
        pub status_offset: u32,
    }
}
