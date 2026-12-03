use super::Good;
use bytemuck::{Pod, Zeroable};
use std::mem::offset_of;

pub(crate) const RECOVERY_DAYS: u32 = 7;
pub(crate) const PORTFOLIO_SLOTS: usize = 32;
pub(crate) const RELATIONSHIPS_PER_GOOD: u32 = 4;
pub(crate) const RELATIONSHIP_WORDS: usize = 7;
const LEGACY_RELATIONSHIP_WORDS: usize = 5;
pub(crate) const PORTFOLIO_HEADER: usize = 4;
pub(crate) const FLOW_WORDS: usize = 5;
pub(crate) const HOUSEHOLD_FLOW_WORDS: usize = 2 * FLOW_WORDS;

const fn words(bytes: usize) -> usize {
    bytes / size_of::<u32>()
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LegacyPortfolio {
    header: [u32; PORTFOLIO_HEADER],
    relationships: [[u32; LEGACY_RELATIONSHIP_WORDS]; PORTFOLIO_SLOTS],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Portfolio {
    header: [u32; PORTFOLIO_HEADER],
    relationships: [[u32; RELATIONSHIP_WORDS]; PORTFOLIO_SLOTS],
    turnover: [u32; 2],
    referral_expense: [u32; 2],
    requested_units: [u32; 2],
    requested_orders: [u32; 2],
    expected_fees: [u32; 2],
    forecast_units: u32,
    forecast_orders: u32,
    quiet_days: u32,
    failed_good: u32,
    failed_peer: u32,
    failed_day: u32,
    supply_shortfalls: [u32; Good::COUNT],
    supplier_flow: [[u32; FLOW_WORDS]; Good::COUNT],
}

pub(crate) const LEGACY_PORTFOLIO_WORDS: usize = words(size_of::<LegacyPortfolio>());
pub(crate) const V37_PORTFOLIO_WORDS: usize = words(offset_of!(Portfolio, turnover));
pub(crate) const TURNOVER: usize = words(offset_of!(Portfolio, turnover));
pub(crate) const REFERRAL_EXPENSE: usize = words(offset_of!(Portfolio, referral_expense));
pub(crate) const V38_PORTFOLIO_WORDS: usize = words(offset_of!(Portfolio, requested_units));
pub(crate) const REQUESTED_UNITS: usize = words(offset_of!(Portfolio, requested_units));
pub(crate) const REQUESTED_ORDERS: usize = words(offset_of!(Portfolio, requested_orders));
pub(crate) const EXPECTED_FEES: usize = words(offset_of!(Portfolio, expected_fees));
pub(crate) const FORECAST_UNITS: usize = words(offset_of!(Portfolio, forecast_units));
pub(crate) const FORECAST_ORDERS: usize = words(offset_of!(Portfolio, forecast_orders));
pub(crate) const QUIET_DAYS: usize = words(offset_of!(Portfolio, quiet_days));
pub(crate) const FAILED_GOOD: usize = words(offset_of!(Portfolio, failed_good));
pub(crate) const FAILED_PEER: usize = words(offset_of!(Portfolio, failed_peer));
pub(crate) const FAILED_DAY: usize = words(offset_of!(Portfolio, failed_day));
pub(crate) const SUPPLY_SHORTFALLS: usize = words(offset_of!(Portfolio, supply_shortfalls));
pub(crate) const V39_PORTFOLIO_WORDS: usize = words(offset_of!(Portfolio, supplier_flow));
pub(crate) const SUPPLIER_FLOW: usize = words(offset_of!(Portfolio, supplier_flow));
pub(crate) const PORTFOLIO_WORDS: usize = words(size_of::<Portfolio>());

pub(crate) mod listings {
    use bytemuck::{Pod, Zeroable};
    #[cfg(test)]
    use std::mem::offset_of;

    pub(crate) const DIRECT_LISTINGS: usize = 4;
    pub(crate) const LISTING_WORDS: usize = 5;
    pub(crate) const STORED_LISTINGS: usize = 4 * DIRECT_LISTINGS;
    pub(crate) const CUSTOMER_ZONES: usize = 4;
    pub(crate) const SUPPLIER_DEPS: usize = 6;
    const PARTNERS: usize = 4;
    const PARTNER_WORDS: usize = 3;
    const ZONE_DEPENDENCY_WORDS: usize = 6;

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct RouteBook {
        listings: [[u32; LISTING_WORDS]; STORED_LISTINGS],
        dependencies: [u32; PARTNERS * PARTNER_WORDS],
        partner_dependencies: [[u32; PARTNER_WORDS]; PARTNERS],
        site_dependencies: [[u32; SUPPLIER_DEPS]; DIRECT_LISTINGS],
        zone_dependencies: [[u32; ZONE_DEPENDENCY_WORDS]; CUSTOMER_ZONES],
        mask: u32,
    }

    const fn words(bytes: usize) -> usize {
        bytes / size_of::<u32>()
    }

    #[cfg(test)]
    pub(crate) const DEPENDENCIES: usize = words(offset_of!(RouteBook, dependencies));
    #[cfg(test)]
    pub(crate) const PARTNER_DEPS: usize = words(offset_of!(RouteBook, partner_dependencies));
    #[cfg(test)]
    pub(crate) const SITE_DEPS: usize = words(offset_of!(RouteBook, site_dependencies));
    #[cfg(test)]
    pub(crate) const ZONE_DEPS: usize = words(offset_of!(RouteBook, zone_dependencies));
    #[cfg(test)]
    pub(crate) const CACHE_MASK: usize = words(offset_of!(RouteBook, mask));
    pub(crate) const CACHE_WORDS: usize = words(size_of::<RouteBook>());
}

pub(crate) fn migrate(values: &[u64], actors: usize, first_firm: usize, base: usize) -> Vec<u32> {
    let mut history = vec![0; (actors - first_firm) * PORTFOLIO_WORDS];
    for buyer in first_firm..actors {
        let row = (buyer - first_firm) * PORTFOLIO_WORDS + PORTFOLIO_HEADER;
        for index in 0..Good::COUNT {
            let key = values[(base + index) * actors + buyer];
            let volume = values[(base + Good::COUNT + index) * actors + buyer];
            if volume > 0 {
                let slot = row + index * RELATIONSHIP_WORDS;
                history[slot..slot + RELATIONSHIP_WORDS].copy_from_slice(&[
                    index as u32 + 1,
                    key as u32,
                    (key >> 32) as u32,
                    volume as u32,
                    (volume >> 32) as u32,
                    0,
                    0,
                ]);
            }
        }
    }
    history
}

pub(crate) fn migrate_portfolio(history: &[u32], row_words: usize) -> Vec<u32> {
    let mut migrated = Vec::with_capacity(history.len() / row_words * PORTFOLIO_WORDS);
    for row in history.chunks_exact(row_words) {
        let end = migrated.len() + PORTFOLIO_WORDS;
        migrated.extend_from_slice(&row[..PORTFOLIO_HEADER]);
        match row_words {
            LEGACY_PORTFOLIO_WORDS => {
                for relationship in row[PORTFOLIO_HEADER..].chunks_exact(LEGACY_RELATIONSHIP_WORDS)
                {
                    migrated.extend_from_slice(relationship);
                    migrated.extend([0, 0]);
                }
            }
            _ => migrated.extend_from_slice(&row[PORTFOLIO_HEADER..]),
        }
        migrated.resize(end, 0);
    }
    migrated
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portfolio_records_keep_their_persisted_word_offsets() {
        assert_eq!(
            [
                LEGACY_PORTFOLIO_WORDS,
                V37_PORTFOLIO_WORDS,
                TURNOVER,
                REFERRAL_EXPENSE,
                V38_PORTFOLIO_WORDS,
                REQUESTED_UNITS,
                REQUESTED_ORDERS,
                EXPECTED_FEES,
                FORECAST_UNITS,
                FORECAST_ORDERS,
                QUIET_DAYS,
                FAILED_GOOD,
                FAILED_PEER,
                FAILED_DAY,
                SUPPLY_SHORTFALLS,
                V39_PORTFOLIO_WORDS,
                SUPPLIER_FLOW,
                PORTFOLIO_WORDS,
            ],
            [
                164, 228, 228, 230, 232, 232, 234, 236, 238, 239, 240, 241, 242, 243, 244, 266,
                266, 376,
            ]
        );
        assert_eq!(
            [
                listings::DEPENDENCIES,
                listings::PARTNER_DEPS,
                listings::SITE_DEPS,
                listings::ZONE_DEPS,
                listings::CACHE_MASK,
                listings::CACHE_WORDS,
            ],
            [80, 92, 104, 128, 152, 153]
        );
    }
}
