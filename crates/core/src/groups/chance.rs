use crate::model::prelude::*;
use crate::system::mix;
use bad_econ_compute::storage::words::quotient;

const PARTIES: u32 = 16;
const STRIDE: u32 = 0x9e37_79b9;

#[calculation]
pub fn turnout(draw: u32, people: u32, odds: u32, of: u32) -> u32 {
    let whole = max(of, 1) as u64;
    let parties = clamp(people, 1, PARTIES);
    let larger = people % parties;
    let expected = ((people / parties) as u64) * (odds as u64);
    let certain = quotient(expected, whole);
    let undecided = expected - certain * whole;
    let mut word = draw;
    let mut came = 0u32;
    for party in 0..parties {
        let hoped = undecided + (select(party < larger, odds, 0) as u64);
        let sure = (hoped >= whole) as u64;
        let lot = ((word as u64) * whole) >> const { u32::BITS as u64 };
        let lucky = lot < hoped - sure * whole;
        came += ((certain + sure) as u32) + (lucky as u32);
        word = mix(word + STRIDE);
    }
    came
}

#[calculation]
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
