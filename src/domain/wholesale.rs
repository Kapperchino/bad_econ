use super::Good;
use crate::arithmetic::PRICE_TABLE;

pub(crate) const SIDE: usize = 16;
pub(crate) const REGIONS: usize = SIDE * SIDE;
pub(crate) const LOWEST_ASKS: usize = Good::COUNT * REGIONS;
pub(crate) const REGIONAL_ASKS: usize = LOWEST_ASKS + Good::COUNT;
pub(crate) const LIVE_HEADS: usize = REGIONAL_ASKS + Good::COUNT * REGIONS;
pub(crate) const WAREHOUSE_BOUNDS: usize = LIVE_HEADS + Good::COUNT * REGIONS;
pub(crate) const BOUND_WORDS: usize = 8;
pub(crate) const OFFER_COUNTS: usize = WAREHOUSE_BOUNDS + BOUND_WORDS * Good::COUNT * REGIONS;
pub(crate) const OFFER_REGIONS: usize = OFFER_COUNTS + Good::COUNT;
pub(crate) const ORIGIN_FLAGS: usize = OFFER_REGIONS + Good::COUNT * REGIONS;
pub(crate) const ORIGIN_IDS: usize = ORIGIN_FLAGS + REGIONS;
pub(crate) const ORIGINS: usize = ORIGIN_IDS + REGIONS;
pub(crate) const ORIGIN_COUNT: usize = ORIGINS + REGIONS;
pub(crate) const CSR_COUNTS: usize = ORIGIN_COUNT + 1;
pub(crate) const CSR_STARTS: usize = CSR_COUNTS + LOWEST_ASKS;
pub(crate) const FIRM_REGIONS: usize = CSR_STARTS + LOWEST_ASKS;
pub(crate) const REGIONS_PER_WORD: usize = size_of::<u32>();
pub(crate) const ROW_HEADER: usize = 3;
pub(crate) const QUOTE_WORDS: usize = 4;
pub(crate) const TRIP_FARES: usize = PRICE_TABLE.len();

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum WarehouseLayout {
    Linked,
    Contiguous,
}

pub(crate) fn words(firms: usize) -> usize {
    let regions = firms.min(REGIONS);
    FIRM_REGIONS
        + 3 * firms
        + Good::COUNT * regions * (ROW_HEADER + regions.div_ceil(REGIONS_PER_WORD))
        + 3 * Good::COUNT * firms
}

pub(crate) fn fare_words(radius: u32) -> usize {
    radius as usize + 1 + REGIONS * REGIONS
}

pub(crate) fn quote_words(firms: usize) -> usize {
    QUOTE_WORDS * firms.next_multiple_of(256)
}

#[cfg(feature = "compute")]
pub(crate) fn price_table(config: &super::ScenarioConfig) -> Vec<u32> {
    let side = SIDE as u32;
    let mut table = Vec::with_capacity(TRIP_FARES + fare_words(config.search_radius));
    table.extend(PRICE_TABLE);
    table.extend((0..=config.search_radius).map(|distance| {
        distance.div_ceil(config.shipment_speed)
            * crate::domain::railway::CART_BILLABLE_MINUTES_PER_UNIT_DAY
            * config.wage
    }));
    let gap = |a: u32, b: u32| {
        let first = (a.max(b) * config.map_size).div_ceil(side);
        let last = ((a.min(b) + 1) * config.map_size).div_ceil(side) - 1;
        first.saturating_sub(last)
    };
    for origin in 0..REGIONS as u32 {
        for source in 0..REGIONS as u32 {
            let distance = gap(origin % side, source % side) + gap(origin / side, source / side);
            table.push(if distance <= config.search_radius {
                table[TRIP_FARES + distance.max(1) as usize]
            } else {
                u32::MAX
            });
        }
    }
    table
}
