use super::bits::{pack_pair, pair_high, pair_low};
use crate::system::Members;
use cubecl::prelude::*;

#[cube]
pub fn sort_pairs(keys: &mut Shared<[u64]>, length: u32, members: &Members) {
    let hardware = comptime::hardware_properties().comptime();
    let shuffle = comptime!(
        cfg!(all(target_os = "macos", target_arch = "aarch64"))
            && hardware.plane_size_min == 32
            && hardware.plane_size_max == 32
    );
    let mut width = 2u32;
    if comptime!(shuffle) {
        let mut i = members.unit;
        while i < length {
            let mut key = keys[i as usize];
            let mut span = 2u32;
            while span <= min(32, length) {
                key = merge_lanes(key, i, span, span / 2);
                span *= 2;
            }
            keys[i as usize] = key;
            i += members.width;
        }
        sync_cube();
        width = 64;
    }
    while width <= length {
        let mut step = width / 2;
        while step >= comptime!(if shuffle { 32u32 } else { 1u32 }) {
            let mut pair = members.unit;
            while pair < length / 2 {
                let left = 2 * pair - (pair & (step - 1));
                let right = left + step;
                let a = keys[left as usize];
                let b = keys[right as usize];
                let ascending = left & width == 0;
                keys[left as usize] = select(ascending, min(a, b), max(a, b));
                keys[right as usize] = select(ascending, max(a, b), min(a, b));
                pair += members.width;
            }
            sync_cube();
            step /= 2;
        }
        if comptime!(shuffle) {
            let mut i = members.unit;
            while i < length {
                keys[i as usize] = merge_lanes(keys[i as usize], i, width, 16);
                i += members.width;
            }
            sync_cube();
        }
        width *= 2;
    }
}

#[cube]
fn merge_lanes(key: u64, lane: u32, width: u32, stride: u32) -> u64 {
    let mut key = key;
    let mut step = stride;
    while step > 0 {
        let high = plane_shuffle_xor(pair_high(key), step);
        let low = plane_shuffle_xor(pair_low(key), step);
        let other = pack_pair(high, low);
        let lower = (lane & width == 0) == (lane & step == 0);
        key = select(lower, min(key, other), max(key, other));
        step /= 2;
    }
    key
}
