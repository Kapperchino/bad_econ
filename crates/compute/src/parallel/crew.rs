use super::{PrefixSum, ScanMode, scan_prefix};
use crate::{
    gpu::device::MAX_WORKGROUP_SIZE,
    storage::{tiles::Words, words::ceildiv},
    system::{Members, Tiling},
};
use cubecl::{features::Plane, prelude::*};
use std::any::TypeId;

pub const CREW: u32 = MAX_WORKGROUP_SIZE;
pub const DIGIT_BITS: u32 = 4;
const DIGITS: u32 = 1 << DIGIT_BITS;
const BENCH: u32 = 16;

pub fn one_crew() -> Tiling {
    Tiling::whole(CREW as usize, CREW)
}

#[derive(CubeType, Clone, Copy)]
pub struct Chunk {
    pub start: u32,
    pub end: u32,
}

#[cube]
impl Chunk {
    pub fn of(count: u32, members: &Members) -> Chunk {
        Self::partition(count, members.unit, members.width)
    }

    pub fn partition(count: u32, unit: u32, width: u32) -> Chunk {
        let span = ceildiv(count, width);
        let start = min(unit * span, count);
        Chunk {
            start,
            end: min(start + span, count),
        }
    }
}

#[cube]
pub fn hand_over() {
    sync_storage();
    sync_cube();
}

#[derive(CubeType)]
pub struct Tally<T: Numeric> {
    lanes: Shared<[T]>,
    benches: Shared<[T]>,
}

#[cube]
impl<T: Numeric> Tally<T> {
    pub fn idle() -> Self {
        Tally::<T> {
            lanes: Shared::<[T]>::new_slice(CREW as usize),
            benches: Shared::<[T]>::new_slice(comptime!(CREW.div_ceil(BENCH) as usize)),
        }
    }

    pub fn prefix(&mut self, value: T, members: &Members) -> PrefixSum<T> {
        let device = comptime::device_properties().comptime();
        if comptime!(
            TypeId::of::<T>() == TypeId::of::<u32>() && device.features.plane.contains(Plane::Ops)
        ) {
            let prefix = scan_prefix(u32::cast_from(value), comptime!(ScanMode::Plane), members);
            PrefixSum::<T> {
                inclusive: T::cast_from(prefix.inclusive),
                total: T::cast_from(prefix.total),
            }
        } else {
            self.shared_prefix(value, members)
        }
    }

    fn shared_prefix(&mut self, value: T, members: &Members) -> PrefixSum<T> {
        let bench = members.unit / BENCH;
        self.lanes[members.unit as usize] = value;
        sync_cube();
        let mut inclusive = T::from_int(0);
        for unit in bench * BENCH..members.unit + 1 {
            inclusive += self.lanes[unit as usize];
        }
        if members.unit % BENCH == BENCH - 1 || members.unit == members.width - 1 {
            self.benches[bench as usize] = inclusive;
        }
        sync_cube();
        let mut preceding = T::from_int(0);
        let mut total = T::from_int(0);
        for seated in 0..ceildiv(members.width, BENCH) {
            let subtotal = self.benches[seated as usize];
            total += subtotal;
            if seated < bench {
                preceding += subtotal;
            }
        }
        PrefixSum::<T> {
            inclusive: inclusive + preceding,
            total,
        }
    }
}

#[derive(CubeType, Clone, Copy)]
pub struct RowPass {
    pub source: u32,
    pub target: u32,
    pub count: u32,
    pub shift: u32,
}

#[derive(CubeType, Clone, Copy)]
pub struct PairPass {
    pub keys: u32,
    pub values: u32,
    pub target_keys: u32,
    pub target_values: u32,
    pub count: u32,
    pub shift: u32,
}

#[cube]
fn digit(key: u32, shift: u32) -> usize {
    ((key >> shift) & (DIGITS - 1)) as usize
}

#[cube]
fn no_places() -> Array<u32> {
    Array::<u32>::new(DIGITS as usize)
}

#[derive(CubeType)]
pub struct RowSorter {
    counts: Shared<[u32]>,
    pub tally: Tally<u32>,
}

#[cube]
impl RowSorter {
    pub fn idle() -> RowSorter {
        RowSorter {
            counts: Shared::<[u32]>::new_slice(comptime!((CREW * DIGITS) as usize)),
            tally: Tally::<u32>::idle(),
        }
    }

    fn rank(&mut self, places: &mut Array<u32>, members: &Members) -> u32 {
        #[unroll]
        for digit in 0..DIGITS {
            self.counts[(digit * members.width + members.unit) as usize] = places[digit as usize];
        }
        sync_cube();
        let first = members.unit * DIGITS;
        let mut counted = 0u32;
        #[unroll]
        for entry in 0..DIGITS {
            counted += self.counts[(first + entry) as usize];
        }
        let prefix = self.tally.prefix(counted, members);
        let mut next = prefix.inclusive - counted;
        #[unroll]
        for entry in 0..DIGITS {
            let count = self.counts[(first + entry) as usize];
            self.counts[(first + entry) as usize] = next;
            next += count;
        }
        sync_cube();
        #[unroll]
        for digit in 0..DIGITS {
            places[digit as usize] = self.counts[(digit * members.width + members.unit) as usize];
        }
        prefix.total
    }

    pub fn settle(
        &mut self,
        bench: &mut Shared<[u32]>,
        hand: &mut Array<u32>,
        #[comptime] cards: u32,
        shift: u32,
        members: &Members,
    ) -> u32 {
        let mut places = no_places();
        #[unroll]
        for card in 0..cards {
            let held = hand[card as usize];
            places[digit(held, shift)] += u32::cast_from(held != 0);
        }
        let total = self.rank(&mut places, members);
        #[unroll]
        for card in 0..cards {
            let held = hand[card as usize];
            if held != 0 {
                let digit = digit(held, shift);
                let place = places[digit];
                bench[place as usize] = held;
                places[digit] = place + 1;
            }
        }
        sync_cube();
        #[unroll]
        for card in 0..cards {
            let place = members.unit * cards + card;
            hand[card as usize] = select(place < total, bench[place as usize], 0u32);
        }
        sync_cube();
        total
    }

    pub fn pass(
        &mut self,
        words: &mut Words,
        first_key: u32,
        #[comptime] bias: u32,
        pass: RowPass,
        members: &Members,
    ) {
        let chunk = Chunk::of(pass.count, members);
        let mut places = no_places();
        for at in chunk.start..chunk.end {
            let key = words.get(first_key + words.get(pass.source + at)) - bias;
            places[digit(key, pass.shift)] += 1;
        }
        self.rank(&mut places, members);
        for at in chunk.start..chunk.end {
            let row = words.get(pass.source + at);
            let digit = digit(words.get(first_key + row) - bias, pass.shift);
            let place = places[digit];
            words.set(pass.target + place, row);
            places[digit] = place + 1;
        }
        hand_over();
    }

    pub fn carry(&mut self, words: &mut Words, base: u32, pass: PairPass, members: &Members) {
        let chunk = Chunk::of(pass.count, members);
        let mut places = no_places();
        for at in chunk.start..chunk.end {
            places[digit(words.get(pass.keys + at) - base, pass.shift)] += 1;
        }
        self.rank(&mut places, members);
        for at in chunk.start..chunk.end {
            let key = words.get(pass.keys + at);
            let value = words.get(pass.values + at);
            let digit = digit(key - base, pass.shift);
            let place = places[digit];
            words.set(pass.target_keys + place, key);
            words.set(pass.target_values + place, value);
            places[digit] = place + 1;
        }
        hand_over();
    }
}
