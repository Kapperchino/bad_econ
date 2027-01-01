use super::Domain;
use bad_econ_compute::storage::{
    layout::{HIGH_WORD, LOW_WORD, TICK_WORDS},
    tiles::Words,
    words::{Ticks, equal, narrowed, native, ticks, zero},
};
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Measure {
    Count,
    Amount,
    Reading,
}

pub trait Column: ColumnLoad {
    const WORDS: usize;
    const LINK_BIAS: u32 = 1;
    const MEASURE: Measure = Measure::Amount;
    type Host: Copy + Default + PartialEq + std::fmt::Debug + Send + Sync + 'static;

    fn encode(host: Self::Host, words: &mut Vec<u32>);
    fn decode(words: &[u32]) -> Self::Host;

    fn domain() -> Domain {
        Domain::Unbounded
    }
}

pub trait Amount: Column<Host = u64> {}

impl Amount for Ticks {}

impl Amount for u64 {}

#[cube]
#[allow(clippy::useless_conversion)]
pub trait ColumnLoad: CubeType + Sized + 'static {
    fn load(words: &Words, at: u32) -> Self;
    fn store(words: &mut Words, at: u32, value: Self);
    fn vacant(value: &Self) -> bool;

    fn unchanged(_first: u32, _second: u32, _value: &Self) -> bool {
        false
    }

    fn load_narrow(words: &Words, at: u32) -> Self {
        Self::load(words, at)
    }

    fn load_held(words: &Words, at: u32, _held: u32) -> Self {
        Self::load(words, at)
    }

    fn store_narrow(words: &mut Words, at: u32, value: Self) {
        Self::store(words, at, value);
    }

    fn store_held(words: &mut Words, at: u32, value: Self, _held: u32) {
        Self::store(words, at, value);
    }

    fn outgrown(_value: &Self) -> bool {
        false
    }

    fn of_amount(_amount: Ticks) -> Self {
        holding_no_amount::<Self>()
    }

    fn amount(_value: &Self) -> Ticks {
        holding_no_amount::<Ticks>()
    }
}

const NO_AMOUNT: &str = "only a column of amounts keeps its keys in two places";

fn holding_no_amount<C: CubeType>() -> C {
    panic!("{NO_AMOUNT}")
}

mod holding_no_amount {
    use super::{CubeType, NO_AMOUNT, Scope};

    pub fn expand<C: CubeType>(_scope: &Scope) -> C::ExpandType {
        panic!("{NO_AMOUNT}")
    }
}

#[cube]
impl ColumnLoad for Ticks {
    fn unchanged(first: u32, second: u32, value: &Ticks) -> bool {
        equal(ticks(first, second), *value)
    }

    fn of_amount(amount: Ticks) -> Ticks {
        amount
    }

    fn amount(value: &Ticks) -> Ticks {
        *value
    }

    fn load(words: &Words, at: u32) -> Ticks {
        words.amount(at)
    }

    fn store(words: &mut Words, at: u32, value: Ticks) {
        words.set_amount(at, value);
    }

    fn vacant(value: &Ticks) -> bool {
        equal(*value, zero())
    }

    fn load_narrow(words: &Words, at: u32) -> Ticks {
        ticks(words.get(at), 0u32)
    }

    fn load_held(words: &Words, at: u32, held: u32) -> Ticks {
        ticks(
            words.get(at + LOW_WORD as u32),
            select(held > 1, words.get(at + HIGH_WORD as u32), 0u32),
        )
    }

    fn store_narrow(words: &mut Words, at: u32, value: Ticks) {
        words.set(at, value.extract(LOW_WORD));
    }

    fn store_held(words: &mut Words, at: u32, value: Ticks, held: u32) {
        words.set(at + LOW_WORD as u32, value.extract(LOW_WORD));
        if held > 1 {
            words.set(at + HIGH_WORD as u32, value.extract(HIGH_WORD));
        }
    }

    fn outgrown(value: &Ticks) -> bool {
        value.extract(HIGH_WORD) != 0
    }
}

impl Column for Ticks {
    const WORDS: usize = TICK_WORDS;
    type Host = u64;

    fn encode(host: u64, words: &mut Vec<u32>) {
        words.extend([host as u32, (host >> u32::BITS) as u32]);
    }

    fn decode(words: &[u32]) -> u64 {
        u64::from(words[LOW_WORD]) | u64::from(words[HIGH_WORD]) << u32::BITS
    }
}

#[cube]
impl ColumnLoad for u64 {
    fn unchanged(first: u32, second: u32, value: &u64) -> bool {
        native(ticks(first, second)) == *value
    }

    fn of_amount(amount: Ticks) -> u64 {
        native(amount)
    }

    fn amount(value: &u64) -> Ticks {
        narrowed(*value)
    }

    fn load(words: &Words, at: u32) -> u64 {
        words.wide(at)
    }

    fn store(words: &mut Words, at: u32, value: u64) {
        words.set_amount(at, narrowed(value));
    }

    fn vacant(value: &u64) -> bool {
        *value == 0
    }

    fn load_narrow(words: &Words, at: u32) -> u64 {
        u64::cast_from(words.get(at))
    }

    fn load_held(words: &Words, at: u32, held: u32) -> u64 {
        native(<Ticks as ColumnLoad>::load_held(words, at, held))
    }

    fn store_narrow(words: &mut Words, at: u32, value: u64) {
        words.set(at, u32::cast_from(value));
    }

    fn store_held(words: &mut Words, at: u32, value: u64, held: u32) {
        <Ticks as ColumnLoad>::store_held(words, at, narrowed(value), held);
    }

    fn outgrown(value: &u64) -> bool {
        *value > comptime!(u32::MAX as u64)
    }
}

impl Column for u64 {
    const WORDS: usize = TICK_WORDS;
    type Host = u64;

    fn encode(host: u64, words: &mut Vec<u32>) {
        Ticks::encode(host, words);
    }

    fn decode(words: &[u32]) -> u64 {
        Ticks::decode(words)
    }
}

#[cube]
impl ColumnLoad for u32 {
    fn unchanged(first: u32, _second: u32, value: &u32) -> bool {
        first == *value
    }

    fn of_amount(amount: Ticks) -> u32 {
        amount.extract(LOW_WORD)
    }

    fn amount(value: &u32) -> Ticks {
        ticks(*value, 0u32)
    }

    fn load(words: &Words, at: u32) -> u32 {
        words.get(at)
    }

    fn store(words: &mut Words, at: u32, value: u32) {
        words.set(at, value);
    }

    fn vacant(value: &u32) -> bool {
        *value == 0
    }
}

impl Column for u32 {
    const MEASURE: Measure = Measure::Count;
    const WORDS: usize = 1;
    type Host = u32;

    fn encode(host: u32, words: &mut Vec<u32>) {
        words.push(host);
    }

    fn decode(words: &[u32]) -> u32 {
        words[0]
    }
}

#[cube]
impl ColumnLoad for i32 {
    fn unchanged(first: u32, _second: u32, value: &i32) -> bool {
        first == u32::reinterpret(*value)
    }

    fn load(words: &Words, at: u32) -> i32 {
        i32::reinterpret(words.get(at))
    }

    fn store(words: &mut Words, at: u32, value: i32) {
        words.set(at, u32::reinterpret(value));
    }

    fn vacant(value: &i32) -> bool {
        *value == 0
    }
}

impl Column for i32 {
    const WORDS: usize = 1;
    const MEASURE: Measure = Measure::Reading;
    type Host = i32;

    fn encode(host: i32, words: &mut Vec<u32>) {
        words.push(host as u32);
    }

    fn decode(words: &[u32]) -> i32 {
        words[0] as i32
    }
}

#[cube]
impl ColumnLoad for f32 {
    fn unchanged(first: u32, _second: u32, value: &f32) -> bool {
        first == u32::reinterpret(*value)
    }

    fn load(words: &Words, at: u32) -> f32 {
        f32::reinterpret(words.get(at))
    }

    fn store(words: &mut Words, at: u32, value: f32) {
        words.set(at, u32::reinterpret(value));
    }

    fn vacant(value: &f32) -> bool {
        u32::reinterpret(*value) == 0
    }
}

impl Column for f32 {
    const WORDS: usize = 1;
    const MEASURE: Measure = Measure::Reading;
    type Host = f32;

    fn encode(host: f32, words: &mut Vec<u32>) {
        words.push(host.to_bits());
    }

    fn decode(words: &[u32]) -> f32 {
        f32::from_bits(words[0])
    }
}

#[cube]
impl ColumnLoad for bool {
    fn unchanged(first: u32, _second: u32, value: &bool) -> bool {
        first == u32::cast_from(*value)
    }

    fn load(words: &Words, at: u32) -> bool {
        words.get(at) != 0
    }

    fn store(words: &mut Words, at: u32, value: bool) {
        words.set(at, u32::cast_from(value));
    }

    fn vacant(value: &bool) -> bool {
        !*value
    }
}

impl Column for bool {
    const WORDS: usize = 1;
    type Host = bool;

    fn encode(host: bool, words: &mut Vec<u32>) {
        words.push(u32::from(host));
    }

    fn decode(words: &[u32]) -> bool {
        words[0] != 0
    }
}
