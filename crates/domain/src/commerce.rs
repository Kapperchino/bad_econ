use bytemuck::{Pod, Zeroable};
use std::mem::offset_of;

pub const PORTFOLIO_SLOTS: usize = 32;
pub const RELATIONSHIPS_PER_GOOD: u32 = 4;
pub const RELATIONSHIP_WORDS: usize = 7;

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
}

pub const COMMISSION_RATE: usize = words(offset_of!(Portfolio, commission_rate));
pub const PREVIOUS_ORDERS: usize = words(offset_of!(Portfolio, previous_orders));
pub const SETTLED_ORDERS: usize = words(offset_of!(Portfolio, settled_orders));
pub const REPEAT_ORDERS: usize = words(offset_of!(Portfolio, repeat_orders));
pub const PORTFOLIO_HEADER: usize = words(offset_of!(Portfolio, relationships));
pub const TURNOVER: usize = words(offset_of!(Portfolio, turnover));
pub const REFERRAL_EXPENSE: usize = words(offset_of!(Portfolio, referral_expense));
pub const REQUESTED_UNITS: usize = words(offset_of!(Portfolio, requested_units));
pub const REQUESTED_ORDERS: usize = words(offset_of!(Portfolio, requested_orders));
pub const EXPECTED_FEES: usize = words(offset_of!(Portfolio, expected_fees));
pub const FORECAST_UNITS: usize = words(offset_of!(Portfolio, forecast_units));
pub const FORECAST_ORDERS: usize = words(offset_of!(Portfolio, forecast_orders));
pub const QUIET_DAYS: usize = words(offset_of!(Portfolio, quiet_days));
pub const PORTFOLIO_WORDS: usize = words(size_of::<Portfolio>());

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
                PORTFOLIO_WORDS,
            ],
            [228, 230, 232, 234, 236, 238, 239, 240, 241]
        );
    }
}
