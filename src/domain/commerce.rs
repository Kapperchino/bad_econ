use super::Good;

pub(crate) const RECOVERY_DAYS: u32 = 7;
pub(crate) const PORTFOLIO_SLOTS: usize = 32;
pub(crate) const RELATIONSHIPS_PER_GOOD: u32 = 4;
pub(crate) const RELATIONSHIP_WORDS: usize = 7;
const LEGACY_RELATIONSHIP_WORDS: usize = 5;
pub(crate) const LEGACY_PORTFOLIO_WORDS: usize =
    PORTFOLIO_HEADER + PORTFOLIO_SLOTS * LEGACY_RELATIONSHIP_WORDS;
pub(crate) const PORTFOLIO_HEADER: usize = 4;
pub(crate) const V37_PORTFOLIO_WORDS: usize =
    PORTFOLIO_HEADER + PORTFOLIO_SLOTS * RELATIONSHIP_WORDS;
pub(crate) const TURNOVER: usize = V37_PORTFOLIO_WORDS;
pub(crate) const REFERRAL_EXPENSE: usize = TURNOVER + 2;
pub(crate) const V38_PORTFOLIO_WORDS: usize = REFERRAL_EXPENSE + 2;
pub(crate) const REQUESTED_UNITS: usize = V38_PORTFOLIO_WORDS;
pub(crate) const REQUESTED_ORDERS: usize = REQUESTED_UNITS + 2;
pub(crate) const EXPECTED_FEES: usize = REQUESTED_ORDERS + 2;
pub(crate) const FORECAST_UNITS: usize = EXPECTED_FEES + 2;
pub(crate) const FORECAST_ORDERS: usize = FORECAST_UNITS + 1;
pub(crate) const QUIET_DAYS: usize = FORECAST_ORDERS + 1;
pub(crate) const FAILED_GOOD: usize = QUIET_DAYS + 1;
pub(crate) const FAILED_PEER: usize = FAILED_GOOD + 1;
pub(crate) const FAILED_DAY: usize = FAILED_PEER + 1;
pub(crate) const SUPPLY_SHORTFALLS: usize = FAILED_DAY + 1;
pub(crate) const V39_PORTFOLIO_WORDS: usize = SUPPLY_SHORTFALLS + Good::COUNT;
pub(crate) const SUPPLIER_FLOW: usize = V39_PORTFOLIO_WORDS;
pub(crate) const FLOW_WORDS: usize = 5;
pub(crate) const HOUSEHOLD_FLOW_WORDS: usize = 2 * FLOW_WORDS;
pub(crate) const PORTFOLIO_WORDS: usize = SUPPLIER_FLOW + FLOW_WORDS * Good::COUNT;

pub(crate) mod listings {
    pub(crate) const DIRECT_LISTINGS: usize = 4;
    pub(crate) const LISTING_WORDS: usize = 5;
    pub(crate) const STORED_LISTINGS: usize = 4 * DIRECT_LISTINGS;
    pub(crate) const CUSTOMER_ZONES: usize = 4;
    pub(crate) const DEPENDENCIES: usize = STORED_LISTINGS * LISTING_WORDS;
    pub(crate) const PARTNER_DEPS: usize = DEPENDENCIES + 12;
    pub(crate) const SITE_DEPS: usize = PARTNER_DEPS + 4 * 3;
    pub(crate) const SUPPLIER_DEPS: usize = 6;
    pub(crate) const ZONE_DEPS: usize = SITE_DEPS + DIRECT_LISTINGS * SUPPLIER_DEPS;
    pub(crate) const CACHE_MASK: usize = ZONE_DEPS + CUSTOMER_ZONES * 6;
    pub(crate) const CACHE_WORDS: usize = CACHE_MASK + 1;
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
