use bad_econ_compute::{gpu::random::mix, storage::words::quotient};
use cubecl::prelude::*;

const PARTIES: u32 = 16;
const STRIDE: u32 = 0x9e37_79b9;

#[cube]
pub fn turnout(draw: u32, people: u32, odds: u32, of: u32) -> u32 {
    let whole = u64::cast_from(max(of, 1));
    let parties = clamp(people, 1, PARTIES);
    let larger = people % parties;
    let expected = u64::cast_from(people / parties) * u64::cast_from(odds);
    let certain = quotient(expected, whole);
    let undecided = expected - certain * whole;
    let mut word = draw;
    let mut came = 0u32;
    for party in 0..parties {
        let hoped = undecided + u64::cast_from(select(party < larger, odds, 0));
        let sure = u64::cast_from(hoped >= whole);
        let lot = (u64::cast_from(word) * whole) >> comptime!(u32::BITS as u64);
        let lucky = lot < hoped - sure * whole;
        came += u32::cast_from(certain + sure) + u32::cast_from(lucky);
        word = mix(word + STRIDE);
    }
    came
}

#[cube]
pub fn picked(draw: u32, chosen: u32, marked: u32, people: u32) -> u32 {
    let left = people - chosen;
    let fewer = min(chosen, left);
    let least = fewer - min(fewer, people - marked);
    let most = min(fewer, marked);
    let mut found = least;
    if least < most {
        found = clamp(turnout(draw, fewer, marked, people), least, most);
    }
    select(chosen <= left, found, marked - found)
}
