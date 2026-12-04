use super::Good;
use crate::arithmetic::PRICE_TABLE;
use bytemuck::{Pod, Zeroable};
use std::mem::offset_of;

pub(crate) const SIDE: usize = 16;
pub(crate) const REGIONS: usize = SIDE * SIDE;
pub(crate) const BOUND_WORDS: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RegionDirectory {
    listing_heads: [[u32; REGIONS]; Good::COUNT],
    lowest_asks: [u32; Good::COUNT],
    regional_asks: [[u32; REGIONS]; Good::COUNT],
    live_heads: [[u32; REGIONS]; Good::COUNT],
    warehouse_bounds: [[[u32; BOUND_WORDS]; REGIONS]; Good::COUNT],
    offer_counts: [u32; Good::COUNT],
    offer_regions: [[u32; REGIONS]; Good::COUNT],
    origin_flags: [u32; REGIONS],
    origin_ids: [u32; REGIONS],
    origins: [u32; REGIONS],
    origin_count: u32,
    csr_counts: [[u32; REGIONS]; Good::COUNT],
    csr_starts: [[u32; REGIONS]; Good::COUNT],
}

const fn directory_word(bytes: usize) -> usize {
    bytes / size_of::<u32>()
}

pub(crate) const LOWEST_ASKS: usize = directory_word(offset_of!(RegionDirectory, lowest_asks));
pub(crate) const REGIONAL_ASKS: usize = directory_word(offset_of!(RegionDirectory, regional_asks));
pub(crate) const LIVE_HEADS: usize = directory_word(offset_of!(RegionDirectory, live_heads));
pub(crate) const WAREHOUSE_BOUNDS: usize =
    directory_word(offset_of!(RegionDirectory, warehouse_bounds));
pub(crate) const OFFER_COUNTS: usize = directory_word(offset_of!(RegionDirectory, offer_counts));
pub(crate) const OFFER_REGIONS: usize = directory_word(offset_of!(RegionDirectory, offer_regions));
pub(crate) const ORIGIN_FLAGS: usize = directory_word(offset_of!(RegionDirectory, origin_flags));
pub(crate) const ORIGIN_IDS: usize = directory_word(offset_of!(RegionDirectory, origin_ids));
pub(crate) const ORIGINS: usize = directory_word(offset_of!(RegionDirectory, origins));
pub(crate) const ORIGIN_COUNT: usize = directory_word(offset_of!(RegionDirectory, origin_count));
pub(crate) const CSR_COUNTS: usize = directory_word(offset_of!(RegionDirectory, csr_counts));
pub(crate) const CSR_STARTS: usize = directory_word(offset_of!(RegionDirectory, csr_starts));
pub(crate) const FIRM_REGIONS: usize = directory_word(size_of::<RegionDirectory>());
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn region_directory_matches_its_word_chain() {
        let cells = Good::COUNT * REGIONS;
        assert_eq!(LOWEST_ASKS, cells);
        assert_eq!(REGIONAL_ASKS, LOWEST_ASKS + Good::COUNT);
        assert_eq!(LIVE_HEADS, REGIONAL_ASKS + cells);
        assert_eq!(WAREHOUSE_BOUNDS, LIVE_HEADS + cells);
        assert_eq!(OFFER_COUNTS, WAREHOUSE_BOUNDS + BOUND_WORDS * cells);
        assert_eq!(OFFER_REGIONS, OFFER_COUNTS + Good::COUNT);
        assert_eq!(ORIGIN_FLAGS, OFFER_REGIONS + cells);
        assert_eq!(ORIGIN_IDS, ORIGIN_FLAGS + REGIONS);
        assert_eq!(ORIGINS, ORIGIN_IDS + REGIONS);
        assert_eq!(ORIGIN_COUNT, ORIGINS + REGIONS);
        assert_eq!(CSR_COUNTS, ORIGIN_COUNT + 1);
        assert_eq!(CSR_STARTS, CSR_COUNTS + cells);
        assert_eq!(FIRM_REGIONS, CSR_STARTS + cells);
    }
}
