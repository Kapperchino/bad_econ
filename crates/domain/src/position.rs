use super::codes::{WordCode, word_codes};
use serde::{Deserialize, Serialize};

word_codes! {
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum PositionState {
    #[default]
    Absent = 0,
    Trial = 1 => TRIAL_WORD,
    Trading = 2 => TRADING_WORD,
    Liquidating = 3 => LIQUIDATING_WORD,
    Holding = 4 => HOLDING_WORD,
}
}

impl PositionState {
    pub const BITS: u32 = 3;
    pub const SOLD_FLAG: u32 = 1 << Self::BITS;
    pub const SINCE_SHIFT: u32 = Self::BITS + 1;

    pub fn opening_word(self) -> u64 {
        u64::from(self as u32)
    }

    pub fn of_word(word: u64) -> anyhow::Result<Self> {
        Self::decode((word & ((1 << Self::BITS) - 1)) as u32)
    }
}
