use super::Good;
use bytemuck::{Pod, Zeroable};
use std::mem::offset_of;

pub(crate) const RECOVERY_DAYS: u32 = 7;
pub(crate) const PORTFOLIO_SLOTS: usize = 32;
pub(crate) const RELATIONSHIPS_PER_GOOD: u32 = 4;
pub(crate) const RELATIONSHIP_WORDS: usize = 7;
pub(crate) const FLOW_WORDS: usize = 5;
pub(crate) const HOUSEHOLD_FLOW_WORDS: usize = 2 * FLOW_WORDS;

const fn words(bytes: usize) -> usize {
    bytes / size_of::<u32>()
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Portfolio {
    commission_rate: u32,
    previous_orders: u32,
    settled_orders: u32,
    repeat_orders: u32,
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

pub(crate) const COMMISSION_RATE: usize = words(offset_of!(Portfolio, commission_rate));
pub(crate) const PREVIOUS_ORDERS: usize = words(offset_of!(Portfolio, previous_orders));
pub(crate) const SETTLED_ORDERS: usize = words(offset_of!(Portfolio, settled_orders));
pub(crate) const REPEAT_ORDERS: usize = words(offset_of!(Portfolio, repeat_orders));
pub(crate) const PORTFOLIO_HEADER: usize = words(offset_of!(Portfolio, relationships));
pub(crate) const TURNOVER: usize = words(offset_of!(Portfolio, turnover));
pub(crate) const REFERRAL_EXPENSE: usize = words(offset_of!(Portfolio, referral_expense));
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
pub(crate) const SUPPLIER_FLOW: usize = words(offset_of!(Portfolio, supplier_flow));
pub(crate) const PORTFOLIO_WORDS: usize = words(size_of::<Portfolio>());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portfolio_records_keep_their_persisted_word_offsets() {
        assert_eq!(
            [
                COMMISSION_RATE,
                PREVIOUS_ORDERS,
                SETTLED_ORDERS,
                REPEAT_ORDERS,
                PORTFOLIO_HEADER,
            ],
            [0, 1, 2, 3, 4]
        );
        assert_eq!(
            [
                TURNOVER,
                REFERRAL_EXPENSE,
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
                SUPPLIER_FLOW,
                PORTFOLIO_WORDS,
            ],
            [
                228, 230, 232, 234, 236, 238, 239, 240, 241, 242, 243, 244, 266, 376,
            ]
        );
    }
}
