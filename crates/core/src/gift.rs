use crate::{
    Ticks,
    fault::{ArithmeticOverflow, DanglingReference, Fault, FaultId, Faults, FaultsLaunch},
    system,
    system::{StandIn, StandIns, SystemParam, Unit, name_seed},
    table::{
        Column, ColumnLoad, ColumnMarker, ColumnSpan, Link, LinksTo, Ref, SeatingInput, TableName,
        amount_at, cell_word, set_amount_at,
    },
    world::{Scratch, World},
};
use bad_econ_compute::{
    storage::{tiles::Words, words::plus},
    system::{
        AsBufferArg, BoundArgument, Config, Gift, GiftKind, Members, Settling, Tiling, dispatch,
    },
};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use std::marker::PhantomData;

pub struct GiftOutOfRange;

impl Fault for GiftOutOfRange {}

pub(crate) const DECIMAL_LIMBS: usize = 3;
const FRACTION_BITS: u32 = 40;
const MANTISSA_BITS: u32 = 23;
const EXPONENT_MASK: u32 = 0xff;
const LEAST_EXPONENT: u32 = 127 + MANTISSA_BITS - FRACTION_BITS - MANTISSA_BITS;
const WHOLE_EXPONENT: u32 = 127 + MANTISSA_BITS - FRACTION_BITS;
const MOST_EXPONENT: u32 = 127 + 47;
const LIMB_BITS: u32 = u32::BITS;

pub type AtomicWords = Box<[Atomic<u32>]>;

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct Limbs {
    low: u32,
    middle: u32,
    high: u32,
}

#[cube]
impl Limbs {
    fn negated(self) -> Limbs {
        let low = !self.low + 1;
        let carry = u32::cast_from(low == 0);
        let middle = !self.middle + carry;
        let carry = u32::cast_from(middle == 0) * carry;
        Limbs {
            low,
            middle,
            high: !self.high + carry,
        }
    }

    fn of(value: f32) -> Limbs {
        let bits = u32::reinterpret(value);
        let exponent = (bits >> comptime!(MANTISSA_BITS)) & comptime!(EXPONENT_MASK);
        let mantissa =
            (bits & comptime!((1u32 << MANTISSA_BITS) - 1)) | comptime!(1u32 << MANTISSA_BITS);
        let mut limbs = Limbs {
            low: 0u32,
            middle: 0u32,
            high: 0u32,
        };
        if exponent >= comptime!(WHOLE_EXPONENT) {
            let shift = exponent - comptime!(WHOLE_EXPONENT);
            let rest = shift % comptime!(LIMB_BITS);
            let first = mantissa << rest;
            let second = select(
                rest == 0,
                0u32,
                mantissa >> ((comptime!(LIMB_BITS) - rest) % comptime!(LIMB_BITS)),
            );
            let limb = shift / comptime!(LIMB_BITS);
            limbs.low = select(limb == 0, first, 0u32);
            limbs.middle = select(limb == 0, second, select(limb == 1, first, 0u32));
            limbs.high = select(limb == 1, second, select(limb == 2, first, 0u32));
        } else if exponent >= comptime!(LEAST_EXPONENT) {
            limbs.low = mantissa >> (comptime!(WHOLE_EXPONENT) - exponent);
        }
        let negated = limbs.negated();
        let negative = bits >> 31 == 1;
        Limbs {
            low: select(negative, negated.low, limbs.low),
            middle: select(negative, negated.middle, limbs.middle),
            high: select(negative, negated.high, limbs.high),
        }
    }

    fn value(self) -> f32 {
        let negative = self.high >> 31 == 1;
        let negated = self.negated();
        let low = select(negative, negated.low, self.low);
        let middle = select(negative, negated.middle, self.middle);
        let high = select(negative, negated.high, self.high);
        let scale = comptime!(1.0f32 / (1u64 << FRACTION_BITS) as f32);
        let limb = comptime!((1u64 << LIMB_BITS) as f32);
        let magnitude = ((f32::cast_from(high) * limb + f32::cast_from(middle)) * limb
            + f32::cast_from(low))
            * scale;
        select(negative, -magnitude, magnitude)
    }
}

#[cube]
fn add_wide(words: &AtomicWords, at: u32, low: u32, high: u32) {
    let sum = words[at as usize].fetch_add(low) + low;
    let high = high + u32::cast_from(sum < low);
    if high != 0 {
        words[(at + 1) as usize].fetch_add(high);
    }
}

#[cube]
pub(crate) fn add_decimal(words: &AtomicWords, at: u32, value: f32) {
    let limbs = Limbs::of(value);
    add_limbs(words, at, limbs.low, limbs.middle, limbs.high);
}

#[cube]
pub(crate) fn add_limbs(words: &AtomicWords, at: u32, low: u32, middle: u32, high: u32) {
    let sum = words[at as usize].fetch_add(low) + low;
    let carry = u32::cast_from(sum < low);
    let middle = middle + carry;
    let mut high = high + u32::cast_from(middle < carry);
    if middle != 0 {
        let sum = words[(at + 1) as usize].fetch_add(middle) + middle;
        high += u32::cast_from(sum < middle);
    }
    if high != 0 {
        words[(at + 2) as usize].fetch_add(high);
    }
}

#[cube]
fn decimal_at(words: &Words, at: u32) -> f32 {
    Limbs {
        low: words.get(at),
        middle: words.get(at + 1),
        high: words.get(at + 2),
    }
    .value()
}

#[cube]
pub(crate) fn in_range(value: f32) -> bool {
    (u32::reinterpret(value) >> comptime!(MANTISSA_BITS)) & comptime!(EXPONENT_MASK)
        < comptime!(MOST_EXPONENT)
}

#[cube]
pub trait Given: ColumnLoad {
    fn fits(amount: &Self) -> bool;
    fn give(amount: &Self, words: &AtomicWords, at: u32);
}

pub trait Giveable: Given + Column {
    const KIND: GiftKind;
}

#[cube]
impl Given for u32 {
    fn fits(_amount: &u32) -> bool {
        true
    }

    fn give(amount: &u32, words: &AtomicWords, at: u32) {
        add_wide(words, at, *amount, 0u32);
    }
}

#[cube]
impl Given for u64 {
    fn fits(_amount: &u64) -> bool {
        true
    }

    fn give(amount: &u64, words: &AtomicWords, at: u32) {
        add_wide(
            words,
            at,
            u32::cast_from(*amount),
            u32::cast_from(*amount >> 32),
        );
    }
}

#[cube]
impl Given for Ticks {
    fn fits(_amount: &Ticks) -> bool {
        true
    }

    fn give(amount: &Ticks, words: &AtomicWords, at: u32) {
        add_wide(words, at, amount.extract(0usize), amount.extract(1usize));
    }
}

#[cube]
impl Given for i32 {
    fn fits(_amount: &i32) -> bool {
        true
    }

    fn give(amount: &i32, words: &AtomicWords, at: u32) {
        let low = u32::reinterpret(*amount);
        add_wide(words, at, low, select(*amount < 0, u32::MAX, 0u32));
    }
}

#[cube]
impl Given for bool {
    fn fits(_amount: &bool) -> bool {
        true
    }

    fn give(amount: &bool, words: &AtomicWords, at: u32) {
        if *amount {
            words[at as usize].fetch_or(1u32);
        }
    }
}

#[cube]
impl Given for f32 {
    fn fits(amount: &f32) -> bool {
        in_range(*amount)
    }

    fn give(amount: &f32, words: &AtomicWords, at: u32) {
        add_decimal(words, at, *amount);
    }
}

macro_rules! giveable {
    ($($value:ty = $kind:ident),+ $(,)?) => {
        $(
            impl Giveable for $value {
                const KIND: GiftKind = GiftKind::$kind;
            }
        )+
    };
}

giveable!(
    u32 = Word,
    u64 = Wide,
    Ticks = Wide,
    i32 = Signed,
    bool = Flag,
    f32 = Decimal,
);

#[derive(CubeType, CubeLaunch)]
struct SettleInput {
    gifts: Words,
    table: Words,
    faults: Faults,
    base: u32,
    stride: u32,
    rows: u32,
    first: u32,
    second: u32,
    seating: ComptimeOption<SeatingInput>,
    #[cube(comptime)]
    span: ColumnSpan,
    #[cube(comptime)]
    settling: Settling,
}

#[cube]
impl SettleInput {
    fn overflows(&mut self, condition: bool) {
        self.faults
            .raise(comptime!(FaultId::of::<ArithmeticOverflow>()), condition);
    }

    fn add(&mut self, row: u32, at: u32, #[comptime] kind: GiftKind) {
        let slot = row * comptime!(kind.limbs(self.span.value_words()));
        match comptime!(kind) {
            GiftKind::Flag => {
                let given = self.gifts.get(slot);
                if given != 0 {
                    let held = self.table.get(at);
                    self.table.set(at, held | given);
                }
            }
            GiftKind::Word => {
                let held = self.table.get(at);
                let sum = held + self.gifts.get(slot);
                self.overflows(self.gifts.get(slot + 1) != 0 || sum < held);
                self.table.set(at, sum);
            }
            GiftKind::Signed => {
                let given = (i64::cast_from(i32::reinterpret(self.gifts.get(slot + 1))) << 32)
                    | i64::cast_from(self.gifts.get(slot));
                let sum = i64::cast_from(i32::reinterpret(self.table.get(at))) + given;
                let kept = i32::cast_from(sum);
                self.overflows(i64::cast_from(kept) != sum);
                self.table.set(at, u32::reinterpret(kept));
            }
            GiftKind::Wide => {
                let span = comptime!(self.span);
                let sum = plus(amount_at(&self.table, at, span), self.gifts.amount(slot));
                self.overflows(!sum.faults.is_empty());
                set_amount_at(&mut self.table, &mut self.faults, at, span, sum.value);
            }
            GiftKind::Decimal =>
            {
                #[unroll]
                for axis in 0..comptime!(self.span.words) {
                    let given = decimal_at(&self.gifts, slot + axis * DECIMAL_LIMBS as u32);
                    let held = f32::reinterpret(self.table.get(at + axis));
                    self.table.set(at + axis, u32::reinterpret(held + given));
                }
            }
        }
    }

    fn given(&self, row: u32) -> bool {
        match comptime!(self.settling) {
            Settling::Sum(kind) => {
                let limbs = comptime!(kind.limbs(self.span.value_words()));
                let mut given = 0u32;
                #[unroll]
                for limb in 0..limbs {
                    given |= self.gifts.get(row * limbs + limb);
                }
                given != 0
            }
            Settling::Most => self.gifts.get(row) != 0,
            Settling::Winner { .. } => self.gifts.get(row) != u32::MAX,
        }
    }

    fn settle(&mut self, row: u32) {
        #[comptime]
        match self.seating.clone() {
            ComptimeOption::Some(seating) => {
                let given = self.given(row);
                let seat = seating.occupy(row, !given, &mut self.faults);
                if seat > 0 {
                    self.settle_at(row, seat);
                }
            }
            ComptimeOption::None => self.settle_at(row, row),
        }
    }

    fn settle_at(&mut self, row: u32, lies: u32) {
        let at = cell_word(self.span, self.base, self.stride, lies, 0u32);
        match comptime!(self.settling) {
            Settling::Sum(kind) => self.add(row, at, kind),
            Settling::Most => {
                let held = self.table.get(at);
                self.table.set(at, max(held, self.gifts.get(row)));
            }
            Settling::Winner { .. } => {
                let ticket = self.gifts.get(row);
                let winner = Ticket::new(self.first, self.second).holder(ticket) + 1;
                self.table.set(at, select(ticket == u32::MAX, 0u32, winner));
            }
        }
    }
}

#[system(threads)]
fn settle_gifts(input: Config<SettleInput>, members: Members) {
    let mut input = input.value;
    if members.item < input.rows {
        input.settle(members.item);
    }
}

const TICKET_MASK: u32 = u32::MAX >> 1;
const TICKET_SHIFT: u32 = 16;
const FIRST_FACTOR: u32 = 0x9e37_79b1;
const SECOND_FACTOR: u32 = 0x85eb_ca6b;

const fn inverse(factor: u32) -> u32 {
    let once = factor.wrapping_mul(2u32.wrapping_sub(factor.wrapping_mul(factor)));
    let twice = once.wrapping_mul(2u32.wrapping_sub(factor.wrapping_mul(once)));
    let thrice = twice.wrapping_mul(2u32.wrapping_sub(factor.wrapping_mul(twice)));
    thrice.wrapping_mul(2u32.wrapping_sub(factor.wrapping_mul(thrice)))
}

#[derive(CubeType, Clone, Copy)]
#[expand(derive(Clone, Copy))]
struct Ticket {
    first: u32,
    second: u32,
}

#[cube]
impl Ticket {
    fn new(first: u32, second: u32) -> Ticket {
        Ticket {
            first: first & TICKET_MASK,
            second: second & TICKET_MASK,
        }
    }

    fn scrambled(value: u32, factor: u32) -> u32 {
        let product = (value * factor) & TICKET_MASK;
        product ^ (product >> TICKET_SHIFT)
    }

    fn restored(value: u32, factor: u32) -> u32 {
        ((value ^ (value >> TICKET_SHIFT)) * factor) & TICKET_MASK
    }

    fn drawn(self, row: u32) -> u32 {
        let once = Self::scrambled(row ^ self.first, FIRST_FACTOR);
        Self::scrambled(once ^ self.second, SECOND_FACTOR)
    }

    fn holder(self, ticket: u32) -> u32 {
        let once = Self::restored(ticket, comptime!(inverse(SECOND_FACTOR))) ^ self.second;
        Self::restored(once, comptime!(inverse(FIRST_FACTOR))) ^ self.first
    }
}

#[derive(CubeType, CubeLaunch)]
pub struct GiftInput {
    words: AtomicWords,
    rows: u32,
    first: u32,
    second: u32,
}

impl GiftInput {
    fn stand_ins(gift: Gift) -> StandIns {
        StandIns::Known(vec![
            StandIn::new::<Self>(
                &gift.label(),
                GiftInputCompilationArg {
                    words: Words::standing(),
                    rows: Default::default(),
                    first: Default::default(),
                    second: Default::default(),
                },
            ),
            Faults::stand_in(),
        ])
    }
}

pub(crate) struct OpenGift {
    gift: Gift,
    words: CubeTensor,
    rows: usize,
    first: u32,
    second: u32,
}

impl OpenGift {
    pub fn all(world: &World, gifts: impl IntoIterator<Item = Gift>) -> Vec<Self> {
        gifts
            .into_iter()
            .map(|gift| Self::new(world, gift))
            .collect()
    }

    fn new(world: &World, gift: Gift) -> Self {
        let table = world.table(gift.column.table);
        let span = world.home(gift.column).layout.span(gift.column);
        let (limbs, empty) = match gift.settling {
            Settling::Sum(kind) => (kind.limbs(span.value_words()) as usize, 0),
            Settling::Most => (1, 0),
            Settling::Winner { .. } => (1, u32::MAX),
        };
        let rows = table.rows;
        let words = table.derived.scratch(
            &world.device,
            Scratch::Gift(gift.column),
            rows.max(1) * limbs,
        );
        world.device.fill(&words, empty);
        let moment = world.moment;
        let first = (moment.seed as u32)
            ^ moment.day.wrapping_mul(FIRST_FACTOR)
            ^ name_seed(gift.column.name);
        Self {
            gift,
            words,
            rows,
            first,
            second: (moment.seed >> u32::BITS) as u32 ^ first.wrapping_mul(SECOND_FACTOR),
        }
    }

    pub fn argument(&self) -> BoundArgument {
        BoundArgument::new::<GiftInput>(
            &self.gift.label(),
            GiftInputLaunch {
                words: self.words.buffer_arg(),
                rows: self.rows as u32,
                first: self.first,
                second: self.second,
            },
        )
    }

    pub fn settle(self, world: &World) {
        let table = world.home(self.gift.column);
        let partition = world.tables.partition(self.gift.column);
        dispatch(
            &world.device,
            settle_gifts,
            Tiling::items(self.rows),
            SettleInputLaunch {
                gifts: self.words.buffer_arg(),
                table: table.buffer.buffer_arg(),
                faults: FaultsLaunch::bound(world.faults.buffer_arg(), world.fault_kinds.clone()),
                base: table.base as u32,
                stride: table.stride as u32,
                rows: self.rows as u32,
                first: self.first,
                second: self.second,
                seating: partition.map_or(ComptimeOptionArgs::None, |partition| {
                    ComptimeOptionArgs::Some(partition.launch())
                }),
                span: table.layout.span(self.gift.column),
                settling: self.gift.settling,
            },
        );
    }
}

#[derive(CubeType)]
pub struct Give<C: 'static> {
    words: AtomicWords,
    rows: u32,
    faults: Faults,
    #[cube(comptime)]
    column: PhantomData<C>,
}

#[cube]
impl<C: ColumnMarker> Give<C>
where
    C::Value: Giveable,
{
    #[allow(dead_code)]
    fn over(input: &GiftInput, faults: &Faults) -> Give<C> {
        Give::<C> {
            words: input.words.clone(),
            rows: input.rows,
            faults: faults.clone(),
            column: comptime!(PhantomData),
        }
    }

    pub fn give(&mut self, to: Ref<C::Table>, amount: C::Value) {
        let inside = to.row() < self.rows;
        let fits = C::Value::fits(&amount);
        self.faults
            .raise(comptime!(FaultId::of::<DanglingReference>()), !inside);
        self.faults
            .raise(comptime!(FaultId::of::<GiftOutOfRange>()), !fits);
        if inside && fits {
            C::Value::give(
                &amount,
                &self.words,
                to.row()
                    * comptime!(
                        <C::Value as Giveable>::KIND.limbs(<C::Value as Column>::WORDS as u32)
                    ),
            );
        }
    }
}

impl<C: ColumnMarker<Value: Giveable>> Give<C> {
    const GIFT: Gift = Gift {
        column: C::ID,
        settling: Settling::Sum(<C::Value as Giveable>::KIND),
    };
}

impl<C: ColumnMarker> SystemParam for Give<C>
where
    C::Value: Giveable,
{
    fn gifts() -> Vec<Gift> {
        vec![Self::GIFT]
    }

    fn stand_ins() -> StandIns {
        GiftInput::stand_ins(Self::GIFT)
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        Give::<C>::__expand_over(
            unit.scope,
            &unit.arguments.read::<GiftInput>(&Self::GIFT.label()),
            &Faults::of(unit),
        )
    }
}

#[derive(CubeType)]
pub struct Raise<C: 'static> {
    words: AtomicWords,
    rows: u32,
    faults: Faults,
    #[cube(comptime)]
    column: PhantomData<C>,
}

#[cube]
impl<C: ColumnMarker<Value = u32>> Raise<C> {
    #[allow(dead_code)]
    fn over(input: &GiftInput, faults: &Faults) -> Raise<C> {
        Raise::<C> {
            words: input.words.clone(),
            rows: input.rows,
            faults: faults.clone(),
            column: comptime!(PhantomData),
        }
    }

    pub fn raise(&mut self, to: Ref<C::Table>, level: u32) {
        let inside = to.row() < self.rows;
        self.faults
            .raise(comptime!(FaultId::of::<DanglingReference>()), !inside);
        if inside {
            self.words[to.row() as usize].fetch_max(level);
        }
    }
}

impl<C: ColumnMarker<Value = u32>> Raise<C> {
    const GIFT: Gift = Gift {
        column: C::ID,
        settling: Settling::Most,
    };
}

impl<C: ColumnMarker<Value = u32>> SystemParam for Raise<C> {
    fn gifts() -> Vec<Gift> {
        vec![Self::GIFT]
    }

    fn stand_ins() -> StandIns {
        GiftInput::stand_ins(Self::GIFT)
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        Raise::<C>::__expand_over(
            unit.scope,
            &unit.arguments.read::<GiftInput>(&Self::GIFT.label()),
            &Faults::of(unit),
        )
    }
}

pub trait Vacant: LinksTo<Target: TableName> + Column {}

impl<T: TableName> Vacant for Link<T> {}

#[derive(CubeType)]
pub struct Claim<C: 'static> {
    words: AtomicWords,
    rows: u32,
    ticket: u32,
    faults: Faults,
    #[cube(comptime)]
    column: PhantomData<C>,
}

#[cube]
impl<C: ColumnMarker> Claim<C>
where
    C::Value: Vacant,
{
    #[allow(dead_code)]
    fn over(input: &GiftInput, faults: &Faults, row: u32) -> Claim<C> {
        Claim::<C> {
            words: input.words.clone(),
            rows: input.rows,
            ticket: Ticket::new(input.first, input.second).drawn(row),
            faults: faults.clone(),
            column: comptime!(PhantomData),
        }
    }

    pub fn claim(&mut self, wanted: Ref<C::Table>) {
        let inside = wanted.row() < self.rows;
        self.faults
            .raise(comptime!(FaultId::of::<DanglingReference>()), !inside);
        if inside {
            self.words[wanted.row() as usize].fetch_min(self.ticket);
        }
    }
}

impl<C: ColumnMarker<Value: Vacant>> Claim<C> {
    const GIFT: Gift = Gift {
        column: C::ID,
        settling: Settling::Winner {
            claimant: <<C::Value as LinksTo>::Target as TableName>::NAME,
        },
    };
}

impl<C: ColumnMarker> SystemParam for Claim<C>
where
    C::Value: Vacant,
{
    fn gifts() -> Vec<Gift> {
        vec![Self::GIFT]
    }

    fn stand_ins() -> StandIns {
        GiftInput::stand_ins(Self::GIFT)
    }

    fn fetch(unit: &Unit<'_>) -> Self::ExpandType {
        Claim::<C>::__expand_over(
            unit.scope,
            &unit.arguments.read::<GiftInput>(&Self::GIFT.label()),
            &Faults::of(unit),
            unit.place().row,
        )
    }
}
