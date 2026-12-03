use crate::domain::{Good, Phase};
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
fn clock_index(#[comptime] word: usize) -> usize {
    comptime!(MarketClockLayout::START + word)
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

#[derive(CubeType, CubeLaunch, Clone, Copy)]
pub struct EconomyParameters {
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
impl EconomyParameters {
    pub fn launch(self) -> EconomyParametersLaunch {
        EconomyParametersLaunch {
            clock: self.clock,
            commercial_metrics: self.commercial_metrics,
            scan: self.scan,
            empty_orders: self.empty_orders,
            day: self.day,
            matching_round: self.matching_round,
            settlement_rotation: self.settlement_rotation,
            phase: self.phase,
            market: self.market,
            good: self.good,
            discovery: self.discovery,
            offset: self.offset,
            count: self.count,
            status_start: self.status_start,
            sort_source: self.sort_source,
            sort_width: self.sort_width,
            sort_count: self.sort_count,
        }
    }
}

#[cube]
impl EconomyParameters {
    pub fn write_clock(&self, clock: &mut [u32], heating: u32) {
        clock[clock_index(MarketClockLayout::DAY)] = self.day;
        clock[clock_index(MarketClockLayout::SETTLEMENT_ROTATION)] = self.settlement_rotation;
        clock[clock_index(MarketClockLayout::GOOD)] = self.good;
        clock[clock_index(MarketClockLayout::HEATING)] = heating;
        clock[clock_index(MarketClockLayout::MATCHING_ROUND)] = self.matching_round;
    }

    pub fn refresh(&mut self, config: &mut super::configuration::EconomyConfig) {
        if comptime!(self.clock == MarketClock::Device) {
            self.day = config.market_table[clock_index(MarketClockLayout::DAY)];
            self.settlement_rotation =
                config.market_table[clock_index(MarketClockLayout::SETTLEMENT_ROTATION)];
            self.good = config.market_table[clock_index(MarketClockLayout::GOOD)];
            self.matching_round =
                config.market_table[clock_index(MarketClockLayout::MATCHING_ROUND)];
            config.heating_per_person =
                config.market_table[clock_index(MarketClockLayout::HEATING)];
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

#[derive(CubeType, CubeLaunch, Clone, Copy, Default)]
pub struct SchedulerParameters {
    pub count: u32,
    pub width: u32,
    pub source: u32,
    pub status_offset: u32,
}
impl SchedulerParameters {
    pub fn launch(self) -> SchedulerParametersLaunch {
        SchedulerParametersLaunch {
            count: self.count,
            width: self.width,
            source: self.source,
            status_offset: self.status_offset,
        }
    }
}
