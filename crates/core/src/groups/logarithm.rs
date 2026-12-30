use bad_econ_compute::storage::{
    layout::{HIGH_WORD, LOW_WORD},
    words::narrowed,
};
use cubecl::prelude::*;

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

#[cube]
pub(super) fn log2(value: u64) -> i32 {
    let blank = u64::leading_zeros(value);
    let fraction = u32::cast_from((value << u64::cast_from(blank)) >> 31u64);
    logarithm(comptime!(u64::BITS - 1).runtime() - blank, fraction)
}

#[cube]
pub(super) fn log_of(value: u32) -> i32 {
    let word = max(value, 1);
    let blank = word.leading_zeros();
    logarithm(
        comptime!(u32::BITS - 1).runtime() - blank,
        (word << blank) << 1,
    )
}

#[cube]
fn logarithm(exponent: u32, fraction: u32) -> i32 {
    let mut digits = 0u32;
    #[unroll]
    for term in LOG_TERMS {
        digits = comptime!(term).runtime() - u32::mul_hi(fraction, digits);
    }
    let digits = u32::mul_hi(fraction, digits) >> comptime!(SHARE_BITS - DIGITS);
    i32::cast_from((exponent << comptime!(DIGITS)) + digits)
}

#[cube]
pub(super) fn half_power(halvings: i32) -> u32 {
    let halvings = u32::cast_from(max(halvings, 0i32));
    let whole = halvings >> comptime!(DIGITS);
    let fraction = halvings << comptime!(u32::BITS - DIGITS);
    let mut lost = 0u32;
    #[unroll]
    for term in POWER_TERMS {
        lost = comptime!(term).runtime() - u32::mul_hi(fraction, lost);
    }
    let left = comptime!(ONE).runtime() - u32::mul_hi(fraction, lost);
    select(
        whole > comptime!(SHARE_BITS).runtime(),
        0u32,
        left >> min(whole, comptime!(SHARE_BITS).runtime()),
    )
}

#[cube]
pub(super) fn power(doublings: i32) -> u64 {
    let whole = (max(doublings, 0i32) >> comptime!(DIGITS as i32)) + 1i32;
    let part = half_power((whole << comptime!(DIGITS as i32)) - doublings);
    (u64::cast_from(part) << u64::cast_from(u32::cast_from(whole))) >> comptime!(SHARE_BITS as u64)
}

#[cube]
pub(super) fn scaled(amount: u64, share: u32) -> u64 {
    let words = narrowed(amount);
    let low = u64::cast_from(words.extract(LOW_WORD)) * u64::cast_from(share);
    let high = u64::cast_from(words.extract(HIGH_WORD)) * u64::cast_from(share);
    (high << 1u64) + (low >> comptime!(SHARE_BITS as u64))
}
