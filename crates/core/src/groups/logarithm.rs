use crate::model::prelude::*;
use bad_econ_compute::storage::{
    layout::{HIGH_WORD, LOW_WORD},
    words::narrowed,
};

pub(super) const UNIT: i32 = 1 << DIGITS;
pub(super) const ONE: u32 = 1 << SHARE_BITS;
pub(super) const SHARE_BITS: u32 = 31;

const DIGITS: u32 = 24;
const LOG_TERMS: [u32; 8] = [
    19_443_515,
    109_612_187,
    291_793_409,
    516_434_047,
    744_449_023,
    1_027_622_926,
    1_548_650_890,
    3_098_151_241,
];
const POWER_TERMS: [u32; 6] = [
    235_824,
    2_742_557,
    20_576_739,
    119_168_322,
    515_878_526,
    1_488_522_031,
];

#[calculation]
pub(super) fn log2(value: u64) -> i32 {
    let blank = u64::leading_zeros(value);
    let fraction = ((value << (blank as u64)) >> 31u64) as u32;
    logarithm(const { u64::BITS - 1 } - blank, fraction)
}

#[calculation]
pub(super) fn log_of(value: u32) -> i32 {
    let word = max(value, 1);
    let blank = word.leading_zeros();
    logarithm(const { u32::BITS - 1 } - blank, (word << blank) << 1)
}

#[calculation]
fn logarithm(exponent: u32, fraction: u32) -> i32 {
    let mut digits = 0u32;
    for term in const { LOG_TERMS } {
        digits = const { term } - u32::mul_hi(fraction, digits);
    }
    let digits = u32::mul_hi(fraction, digits) >> const { SHARE_BITS - DIGITS };
    ((exponent << const { DIGITS }) + digits) as i32
}

#[calculation]
pub(super) fn half_power(halvings: i32) -> u32 {
    let halvings = max(halvings, 0i32) as u32;
    let whole = halvings >> const { DIGITS };
    let fraction = halvings << const { u32::BITS - DIGITS };
    let mut lost = 0u32;
    for term in const { POWER_TERMS } {
        lost = const { term } - u32::mul_hi(fraction, lost);
    }
    let left = const { ONE } - u32::mul_hi(fraction, lost);
    select(
        whole > const { SHARE_BITS },
        0u32,
        left >> min(whole, const { SHARE_BITS }),
    )
}

#[calculation]
pub(super) fn power(doublings: i32) -> u64 {
    let whole = (max(doublings, 0i32) >> const { DIGITS as i32 }) + 1i32;
    let part = half_power((whole << const { DIGITS as i32 }) - doublings);
    ((part as u64) << ((whole as u32) as u64)) >> const { SHARE_BITS as u64 }
}

#[calculation]
pub(super) fn scaled(amount: u64, share: u32) -> u64 {
    let words = narrowed(amount);
    let low = ((words.extract(LOW_WORD)) as u64) * (share as u64);
    let high = ((words.extract(HIGH_WORD)) as u64) * (share as u64);
    (high << 1u64) + (low >> const { SHARE_BITS as u64 })
}
