use super::{
    logarithm::{ONE, SHARE_BITS, UNIT, half_power, log_of, log2, power, scaled},
    picked,
    split::Split,
};
use bad_econ_compute::{
    gpu::random::mix,
    storage::words::{divide, narrowed, native, quotient, ratio},
};
use cubecl::prelude::*;

const GAP_BITS: u32 = 14;
const SLOPE_BITS: u32 = 16;
const LEVEL: u32 = 1 << SLOPE_BITS;
const FLATTEST: u32 = LEVEL >> 8;
const HEIGHT_BITS: u32 = 16;
const GUESSES: u32 = 5;

const EVEN_ODDS: u32 = 1 << (u32::BITS - 1);

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum Shape {
    ManyPoor,
    FewRich,
    Alike,
}

impl Shape {
    const fn bends(self) -> bool {
        !matches!(self, Self::Alike)
    }

    const fn widest_gap(self) -> u32 {
        match self {
            Self::ManyPoor => (1 << GAP_BITS) * 32 / 33,
            Self::FewRich => (1 << GAP_BITS) * 32 / 100,
            Self::Alike => 0,
        }
    }

    const fn widest_square(self) -> u32 {
        match self {
            Self::ManyPoor => 32 * LEVEL,
            Self::FewRich => 12 * LEVEL,
            Self::Alike => 0,
        }
    }

    const fn even_slope(self) -> u32 {
        match self {
            Self::ManyPoor => LEVEL,
            Self::FewRich => LEVEL / 3,
            Self::Alike => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct Portrait {
    pub shape: Shape,
    pub layers: u32,
}

impl Portrait {
    pub const LAYER_WORDS: usize = 4;

    pub const fn words(self) -> usize {
        1 + self.layers as usize * Self::LAYER_WORDS
    }

    const fn slots(self) -> usize {
        self.layers as usize + 1
    }
}

#[cube]
fn share_of(amount: u64, members: u32) -> u64 {
    native(divide(narrowed(amount), max(members, 1)))
}

#[cube]
fn part_of(amount: u64, part: u32, whole: u32) -> u64 {
    native(ratio(narrowed(amount), part, max(whole, 1)).value)
}

#[cube]
fn drawn(members: u32, seen: u32, all: u32, lot: u32) -> u32 {
    let start = u32::mul_hi(lot, max(all, 1));
    let share = u64::cast_from(members) * u64::cast_from(seen) + u64::cast_from(start);
    u32::cast_from(share_of(share, all))
}

#[cube]
fn whole_units(amount: u64, unit: u64) -> u64 {
    let unit = u32::cast_from(clamp(
        unit,
        1u64,
        u64::cast_from(comptime!(u32::MAX).runtime()),
    ));
    share_of(amount + u64::cast_from(unit - 1), unit) * u64::cast_from(unit)
}

#[cube]
fn portion(amount: u64, part: u64, whole: u64) -> u64 {
    quotient(amount * part, max(whole, 1u64))
}

#[cube]
fn stretched(depth: i32, slope: u32) -> i32 {
    let extra = (u64::cast_from(u32::cast_from(depth)) * u64::cast_from(slope))
        >> comptime!(SLOPE_BITS as u64);
    let deepest = comptime!(u32::BITS as i64 * UNIT as i64);
    i32::cast_from(u32::cast_from(min(extra, u64::new(deepest))))
}

#[derive(CubeType, CubeTypeMut, Clone, Copy)]
#[expand(derive(Clone, Copy))]
pub struct Layer {
    pub members: u32,
    pub amount: u64,
    pub height: u32,
}

#[derive(CubeType)]
struct Curve {
    people: i32,
    mean: i32,
    slope: u32,
    #[cube(comptime)]
    shape: Shape,
}

#[derive(CubeType)]
struct Held {
    amount: u64,
    roots: u64,
}

#[cube]
impl Curve {
    fn through(members: u32, amount: u64, slope: u32, #[comptime] shape: Shape) -> Curve {
        let people = log_of(members);
        Curve {
            people,
            mean: log2(max(amount, 1u64)) - people,
            slope,
            shape,
        }
    }

    fn of(layer: &Layer, #[comptime] shape: Shape) -> Curve {
        let mut curve = Curve::through(layer.members, layer.amount, 0u32, shape);
        if comptime!(shape.bends()) && layer.members > 1 {
            let uneven = curve.mean + comptime!(2 * HEIGHT_BITS as i32 * UNIT).runtime()
                - 2i32 * log_of(layer.height);
            let square = comptime!(ONE).runtime() - half_power(uneven);
            let top = comptime!(SHARE_BITS as i32 * UNIT).runtime();
            let gap = half_power((top - log_of(square)) / 2i32);
            let gap = min(
                gap >> comptime!(SHARE_BITS - GAP_BITS),
                comptime!(shape.widest_gap()).runtime(),
            );
            let level = comptime!(1u32 << GAP_BITS).runtime();
            let rest = match comptime!(shape) {
                Shape::ManyPoor => level - gap,
                Shape::FewRich | Shape::Alike => level + gap,
            };
            let slope = (gap << comptime!(SLOPE_BITS + 1)) / rest;
            let flat = square == 0 || slope < comptime!(FLATTEST).runtime();
            curve.slope = select(flat, 0u32, slope);
        }
        curve
    }

    fn end(&self, slope: u32) -> i32 {
        let level = comptime!(LEVEL).runtime();
        let end = match comptime!(self.shape) {
            Shape::ManyPoor => level + slope,
            Shape::FewRich | Shape::Alike => level - slope,
        };
        log_of(end) - comptime!(SLOPE_BITS as i32 * UNIT).runtime()
    }

    fn height(&self) -> u32 {
        let root = (self.mean + self.end(self.slope)) / 2i32 - self.end(self.slope / 2);
        let height = root + comptime!(HEIGHT_BITS as i32 * UNIT).runtime();
        let highest = comptime!(u32::BITS as i32 * UNIT - 1).runtime();
        u32::cast_from(power(min(height, highest)))
    }

    fn tail(&self, gap: i32) -> u32 {
        let inverse = comptime!(1u32 << SHARE_BITS).runtime() / max(self.slope, 1);
        let depth = (u64::cast_from(u32::cast_from(max(gap, 0i32))) * u64::cast_from(inverse))
            >> comptime!((SHARE_BITS - SLOPE_BITS) as u64);
        let deepest = u64::new(comptime!(u32::BITS as i64 * UNIT as i64));
        half_power(i32::cast_from(u32::cast_from(min(depth, deepest))))
    }

    fn poor(&self, layer: &Layer, least: u64, lot: u32) -> u32 {
        let whole = least * u64::cast_from(layer.members) > layer.amount;
        let level = select(whole, layer.members, 0u32);
        match comptime!(self.shape) {
            Shape::Alike => level,
            Shape::ManyPoor | Shape::FewRich => {
                let mut poor = level;
                if self.slope != 0 {
                    let end = self.mean + self.end(self.slope);
                    let mark = log2(max(least, 1u64));
                    let below = match comptime!(self.shape) {
                        Shape::ManyPoor => {
                            let halvings = self.mean - mark - comptime!(UNIT).runtime();
                            let twice_even = half_power(max(halvings, 0i32));
                            min(self.tail(end - mark), twice_even)
                        }
                        Shape::FewRich | Shape::Alike => {
                            comptime!(ONE).runtime() - self.tail(mark - end)
                        }
                    };
                    let some = (u64::cast_from(layer.members) * u64::cast_from(below)
                        + u64::cast_from(lot >> 1))
                        >> comptime!(SHARE_BITS as u64);
                    poor = min(u32::cast_from(some), layer.members);
                }
                poor
            }
        }
    }

    fn held_by_poorest(&self, layer: &Layer, poor: u32) -> Held {
        let roots = u64::cast_from(layer.height) * u64::cast_from(layer.members);
        match comptime!(self.shape) {
            Shape::ManyPoor => {
                let depth = self.people - log_of(poor);
                let amount = half_power(depth + stretched(depth, self.slope));
                let lower = half_power(depth + stretched(depth, self.slope / 2));
                Held {
                    amount: scaled(layer.amount, amount),
                    roots: scaled(roots, lower),
                }
            }
            Shape::FewRich => {
                let depth = self.people - log_of(layer.members - poor);
                let amount = half_power(depth - stretched(depth, self.slope));
                let upper = half_power(depth - stretched(depth, self.slope / 2));
                Held {
                    amount: layer.amount - scaled(layer.amount, amount),
                    roots: roots - scaled(roots, upper),
                }
            }
            Shape::Alike => Held {
                amount: part_of(layer.amount, poor, layer.members),
                roots: u64::cast_from(layer.height) * u64::cast_from(poor),
            },
        }
    }

    fn poorest(&self, layer: &Layer, poor: u32, least: u64) -> Parted {
        let rich = layer.members - poor;
        if rich == 0 || poor == 0 {
            Parted {
                poorer: Layer {
                    members: poor,
                    amount: select(rich == 0, layer.amount, 0u64),
                    height: select(poor == 0, 0u32, layer.height),
                },
                richer: Layer {
                    members: rich,
                    amount: select(rich == 0, 0u64, layer.amount),
                    height: select(rich == 0, 0u32, layer.height),
                },
            }
        } else {
            self.split(layer, poor, least)
        }
    }

    fn split(&self, layer: &Layer, poor: u32, least: u64) -> Parted {
        let rich = layer.members - poor;
        let held = self.held_by_poorest(layer, poor);
        let spare = layer.amount - min(layer.amount, least * u64::cast_from(rich));
        let amount = select(least == 1, 0u64, min(held.amount, spare));
        let all = u64::cast_from(layer.height) * u64::cast_from(layer.members);
        let roots = held.roots;
        Parted {
            poorer: Layer {
                members: poor,
                amount,
                height: u32::cast_from(share_of(roots, poor)),
            },
            richer: Layer {
                members: rich,
                amount: layer.amount - amount,
                height: u32::cast_from(share_of(all - min(roots, all), rich)),
            },
        }
    }

    fn moved(&self, amount: u64) -> Curve {
        let mut curve = Curve {
            people: self.people,
            mean: log2(max(amount, 1u64)) - self.people,
            slope: 0u32,
            shape: comptime!(self.shape),
        };
        if comptime!(self.shape.bends()) && self.slope > 0 {
            let level = comptime!(LEVEL).runtime();
            let width = match comptime!(self.shape) {
                Shape::ManyPoor => level + 2 * self.slope,
                Shape::FewRich | Shape::Alike => level - 2 * self.slope,
            };
            let square =
                2i32 * log_of(self.slope) - log_of(width) + 2i32 * (self.mean - curve.mean);
            let widest = comptime!(self.shape.widest_square()).runtime();
            let uneven = min(u32::cast_from(power(min(square, log_of(widest)))), widest);
            let half = (log_of(uneven) + log_of(uneven + level)) / 2i32;
            let root = u32::cast_from(power(half));
            let slope = match comptime!(self.shape) {
                Shape::ManyPoor => root + uneven,
                Shape::FewRich | Shape::Alike => root - min(uneven, root),
            };
            curve.slope = select(uneven == 0, 0u32, slope);
        }
        curve
    }
}

#[cube]
impl Layer {
    pub fn empty() -> Layer {
        Layer {
            members: 0u32,
            amount: 0u64,
            height: 0u32,
        }
    }

    pub fn alike(members: u32, amount: u64) -> Layer {
        Layer::curved(members, amount, 0u32, comptime!(Shape::Alike))
    }

    pub fn evenly_down_to_nothing(members: u32, amount: u64, #[comptime] shape: Shape) -> Layer {
        Layer::curved(
            members,
            amount,
            comptime!(shape.even_slope()).runtime(),
            shape,
        )
    }

    fn curved(members: u32, amount: u64, slope: u32, #[comptime] shape: Shape) -> Layer {
        let curve = Curve::through(members, amount, slope, shape);
        Layer {
            members,
            amount,
            height: select(amount == 0, 0u32, curve.height()),
        }
    }

    pub fn part(&self, least: u64, lot: u32, #[comptime] shape: Shape) -> Parted {
        let curve = Curve::of(self, shape);
        self.part_on(&curve, least, lot)
    }

    fn part_on(&self, curve: &Curve, least: u64, lot: u32) -> Parted {
        curve.poorest(self, self.below(curve, least, lot), least)
    }

    fn below(&self, curve: &Curve, least: u64, lot: u32) -> u32 {
        let price = u32::cast_from(min(max(least, 1u64), u64::cast_from(u32::MAX)));
        let mut poor = curve.poor(self, least, lot);
        let needed = u64::cast_from(self.members - poor) * u64::cast_from(price);
        if needed > self.amount {
            poor = self.members - u32::cast_from(share_of(self.amount, price));
        }
        select(least == 0, 0u32, poor)
    }

    pub fn reaching(&self, least: u64, lot: u32, #[comptime] shape: Shape) -> u32 {
        self.members - self.below(&Curve::of(self, shape), least, lot)
    }

    pub fn poorest(&self, members: u32, #[comptime] shape: Shape) -> Parted {
        Curve::of(self, shape).poorest(self, min(members, self.members), 0u64)
    }

    pub fn sample(&self, members: u32) -> Parted {
        let some = part_of(self.amount, members, self.members);
        Parted {
            poorer: Layer {
                members,
                amount: some,
                height: self.height,
            },
            richer: Layer {
                members: self.members - members,
                amount: self.amount - some,
                height: self.height,
            },
        }
    }

    pub fn holding(&self, amount: u64, #[comptime] shape: Shape) -> Layer {
        let mut height = 0u32;
        if amount > 0 {
            height = Curve::of(self, shape).moved(amount).height();
        }
        Layer {
            members: self.members,
            amount,
            height,
        }
    }

    fn resized(&self, members: u32, amount: u64, #[comptime] shape: Shape) -> Layer {
        Layer::curved(members, amount, Curve::of(self, shape).slope, shape)
    }

    fn lose(&self, each: u64, #[comptime] shape: Shape) -> Layer {
        let lost = min(self.amount, each * u64::cast_from(self.members));
        self.holding(self.amount - lost, shape)
    }

    fn change_expected(&self, unit: u32) -> u64 {
        let mean = share_of(self.amount, self.members);
        let left = mean - min(mean, u64::cast_from(unit));
        min(left, u64::cast_from(unit / 2)) * u64::cast_from(self.members)
    }

    fn spent_by_buyers(&self, unit: u32, lot: u32) -> u64 {
        let kept = self.change_expected(unit);
        let extra = u64::cast_from(u32::mul_hi(lot, unit));
        let whole = min(self.amount - kept + extra, self.amount);
        share_of(whole, unit) * u64::cast_from(unit)
    }

    fn visit(&self, unit: u64, lot: u32, #[comptime] shape: Shape) -> Visit {
        let unit = u32::cast_from(clamp(
            unit,
            1u64,
            u64::cast_from(comptime!(u32::MAX).runtime()),
        ));
        let curve = Curve::of(self, shape);
        let parted = self.part_on(&curve, u64::cast_from(unit), lot);
        let mixed = parted.richer.spent_by_buyers(unit, lot);
        let each = share_of(self.amount, self.members);
        let like = share_of(each, unit) * u64::cast_from(unit);
        let same = like * u64::cast_from(self.members);
        let together = curve.slope == 0 && same > 0;
        let spent = select(together, same, mixed);
        let buyers = select(together, self.members, parted.richer.members);
        let brought = select(together, self.amount, parted.richer.amount);
        Visit {
            waiting: Layer {
                members: select(together, 0u32, parted.poorer.members),
                amount: select(together, 0u64, parted.poorer.amount),
                height: parted.poorer.height,
            },
            buyers,
            balance: brought - spent,
            slope: select(together, 0u32, comptime!(shape.even_slope()).runtime()),
            spent,
        }
    }

    pub fn spendable(&self, unit: u64, lot: u32, #[comptime] shape: Shape) -> u64 {
        let mut spent = 0u64;
        if self.amount >= min(max(unit, 1u64), u64::cast_from(u32::MAX)) {
            spent = self.visit(unit, lot, shape).spent;
        }
        spent
    }

    pub fn affordable(&self, each: u64, unit: u64, lot: u32, #[comptime] shape: Shape) -> u64 {
        let parted = self.part(each, mix(lot), shape);
        parted.poorer.spendable(unit, mix(lot + 1), shape)
            + each * u64::cast_from(parted.richer.members)
    }

    pub fn join(&self, other: &Layer) -> Layer {
        let members = self.members + other.members;
        let roots = u64::cast_from(self.height) * u64::cast_from(self.members)
            + u64::cast_from(other.height) * u64::cast_from(other.members);
        Layer {
            members,
            amount: self.amount + other.amount,
            height: u32::cast_from(share_of(roots, members)),
        }
    }
}

#[derive(CubeType)]
struct Visit {
    waiting: Layer,
    buyers: u32,
    balance: u64,
    slope: u32,
    spent: u64,
}

#[cube]
impl Visit {
    fn served(&self, #[comptime] shape: Shape) -> Layer {
        Layer::curved(self.buyers, self.balance, self.slope, shape)
    }
}

#[derive(CubeType)]
pub struct Reach {
    pub members: u32,
    pub amount: u64,
}

#[derive(CubeType, CubeTypeMut)]
pub struct Parted {
    pub poorer: Layer,
    pub richer: Layer,
}

#[derive(CubeType)]
struct Curves {
    people: Array<i32>,
    mean: Array<i32>,
    slope: Array<u32>,
    #[cube(comptime)]
    shape: Shape,
}

#[cube]
impl Curves {
    fn at(&self, slot: u32) -> Curve {
        Curve {
            people: self.people[slot as usize],
            mean: self.mean[slot as usize],
            slope: self.slope[slot as usize],
            shape: comptime!(self.shape),
        }
    }
}

#[derive(CubeType)]
pub struct Repartition {
    pub first: u32,
    pub past: u32,
    old: u64,
    new: u64,
}

#[cube]
impl Repartition {
    pub fn empty(count: u32) -> Self {
        Repartition {
            first: count,
            past: 0u32,
            old: 0u64,
            new: 0u64,
        }
    }

    pub fn include(&mut self, index: u32, before: u32, after: u32) {
        let moved = self.old != self.new || before != after;
        self.first = select(moved, min(index, self.first), self.first);
        self.past = select(moved, index + 1, self.past);
        self.old += u64::cast_from(before);
        self.new += u64::cast_from(after);
    }
}

#[derive(CubeType)]
pub struct Spread {
    members: Array<u32>,
    amount: Array<u64>,
    height: Array<u32>,
    layers: u32,
    broke: u32,
    #[cube(comptime)]
    portrait: Portrait,
}

#[cube]
impl Spread {
    pub fn empty(#[comptime] portrait: Portrait) -> Spread {
        Spread {
            members: Array::<u32>::new(comptime!(portrait.slots())),
            amount: Array::<u64>::new(comptime!(portrait.slots())),
            height: Array::<u32>::new(comptime!(portrait.slots())),
            layers: 0u32,
            broke: 0u32,
            portrait,
        }
    }

    pub fn resuming(broke: u32, #[comptime] portrait: Portrait) -> Spread {
        let mut spread = Spread::empty(portrait);
        spread.broke = broke;
        spread
    }

    pub fn restore(&mut self, layer: &Layer) {
        if layer.members > 0 {
            self.place(self.layers, layer);
            self.layers += 1;
        }
    }

    pub fn compact(&mut self) {
        let mut at = 0u32;
        for slot in 0..self.layers {
            let mut layer = self.slot(slot);
            if layer.amount < u64::cast_from(layer.members) {
                let savers = u32::cast_from(layer.amount);
                self.broke += layer.members - savers;
                layer.members = savers;
                layer.height = comptime!(1u32 << HEIGHT_BITS).runtime();
            }
            if layer.members > 0 {
                self.place(at, &layer);
                at += 1;
            }
        }
        self.layers = at;
    }

    pub fn broke(&self) -> u32 {
        self.broke
    }

    pub fn bands(&self) -> u32 {
        self.layers + 1
    }

    pub fn replacement_len(&self, previous: &Spread) -> u32 {
        max(self.bands(), previous.bands())
    }

    pub fn band(&self, rank: u32) -> Layer {
        let held = self.slot(rank - min(rank, 1));
        let active = rank > 0 && rank <= self.layers;
        Layer {
            members: select(rank == 0, self.broke, select(active, held.members, 0)),
            amount: select(active, held.amount, 0u64),
            height: select(active, held.height, 0),
        }
    }

    pub fn layer(&self, slot: u32) -> Layer {
        self.band(slot + 1)
    }

    fn slot(&self, slot: u32) -> Layer {
        Layer {
            members: self.members[slot as usize],
            amount: self.amount[slot as usize],
            height: self.height[slot as usize],
        }
    }

    fn place(&mut self, slot: u32, layer: &Layer) {
        self.members[slot as usize] = layer.members;
        self.amount[slot as usize] = layer.amount;
        self.height[slot as usize] = layer.height;
    }

    fn resize_balance(&mut self, slot: u32, layer: &Layer) {
        self.amount[slot as usize] = layer.amount;
        self.height[slot as usize] = layer.height;
    }

    fn drain_layers(&mut self) -> u32 {
        let count = self.layers;
        self.layers = 0u32;
        count
    }

    pub fn members(&self) -> u32 {
        let mut members = self.broke;
        for slot in 0..self.layers {
            members += self.members[slot as usize];
        }
        members
    }

    pub fn amount(&self) -> u64 {
        let mut amount = 0u64;
        for slot in 0..self.layers {
            amount += self.amount[slot as usize];
        }
        amount
    }

    pub fn admit(&mut self, layer: &Layer) {
        self.insert(layer);
        if self.overfull() {
            self.merge_closest();
        }
    }

    pub fn overfull(&self) -> bool {
        self.layers > comptime!(self.portrait.layers)
    }

    pub fn insert(&mut self, layer: &Layer) -> u32 {
        let mut inserted = 0u32;
        if layer.amount == 0 {
            self.broke += layer.members;
        } else {
            let mut slot = self.layers;
            while slot > 0 && self.height[slot as usize - 1] > layer.height {
                let below = self.slot(slot - 1);
                self.place(slot, &below);
                slot -= 1;
            }
            self.place(slot, layer);
            inserted = slot + 1;
            self.layers += 1;
        }
        inserted
    }

    fn merge_closest(&mut self) {
        let mut closest = 0u32;
        let mut least = i32::new(comptime!(i64::from(i32::MAX)));
        let mut lower = self.slot(0);
        let mut lower_size = log_of(lower.members);
        for slot in 0..comptime!(self.portrait.layers) {
            let upper = self.slot(slot + 1);
            let upper_size = log_of(upper.members);
            let gap = upper.height - min(lower.height, upper.height);
            let apart = 2i32 * log_of(gap) + lower_size + upper_size
                - log_of(lower.members + upper.members);
            lower = upper;
            lower_size = upper_size;
            closest = select(apart < least, slot, closest);
            least = min(apart, least);
        }
        self.combine(closest);
    }

    pub fn combine(&mut self, closest: u32) {
        let merged = self.slot(closest).join(&self.slot(closest + 1));
        self.place(closest, &merged);
        for slot in closest + 1..comptime!(self.portrait.layers) {
            let above = self.slot(slot + 1);
            self.place(slot, &above);
        }
        self.layers = comptime!(self.portrait.layers).runtime();
    }

    fn replace(&mut self, other: &Spread) {
        self.layers = other.layers;
        self.broke = other.broke;
        for slot in 0..comptime!(self.portrait.layers) {
            self.place(slot, &other.slot(slot));
        }
    }

    pub fn join(&mut self, other: &Spread) {
        self.broke += other.broke;
        for slot in 0..other.layers {
            self.admit(&other.slot(slot));
        }
    }

    pub fn reaching(&self, least: u64, lot: u32) -> u32 {
        let mut members = select(least == 0, self.broke, 0);
        for slot in 0..self.layers {
            members +=
                self.slot(slot)
                    .reaching(least, mix(lot + slot), comptime!(self.portrait.shape));
        }
        members
    }

    pub fn missing(&self, least: u64, lot: u32) -> u64 {
        let mut missing = least * u64::cast_from(self.broke);
        for slot in 0..self.layers {
            let poorer = self
                .slot(slot)
                .part(least, mix(lot + slot), comptime!(self.portrait.shape))
                .poorer;
            let wanted = least * u64::cast_from(poorer.members);
            missing += wanted - min(poorer.amount, wanted);
        }
        missing
    }

    pub fn spendable(&self, unit: u64, lot: u32) -> u64 {
        let mut spent = 0u64;
        for slot in 0..self.layers {
            spent +=
                self.slot(slot)
                    .spendable(unit, mix(lot + slot), comptime!(self.portrait.shape));
        }
        spent
    }

    pub fn affordable(&self, each: u64, unit: u64, lot: u32) -> u64 {
        let mut spent = 0u64;
        for slot in 0..self.layers {
            spent +=
                self.slot(slot)
                    .affordable(each, unit, lot + slot, comptime!(self.portrait.shape));
        }
        spent
    }

    pub fn charge(&mut self, each: u64, lot: u32) -> u32 {
        let mut left = Spread::empty(comptime!(self.portrait));
        left.broke = self.broke;
        let mut payers = select(each == 0, self.broke, 0);
        for slot in 0..self.layers {
            let parted =
                self.slot(slot)
                    .part(each, mix(lot + slot), comptime!(self.portrait.shape));
            left.admit(&parted.poorer);
            left.admit(&parted.richer.lose(each, comptime!(self.portrait.shape)));
            payers += parted.richer.members;
        }
        self.replace(&left);
        payers
    }

    fn richer_than(&mut self, least: u64, lot: u32) -> Spread {
        let mut richer = Spread::empty(comptime!(self.portrait));
        let count = self.drain_layers();
        for slot in 0..count {
            let parted =
                self.slot(slot)
                    .part(least, mix(lot + slot), comptime!(self.portrait.shape));
            self.admit(&parted.poorer);
            richer.admit(&parted.richer);
        }
        richer
    }

    pub fn sell(&mut self, units: u32, price: u64, least: u64, lot: u32) {
        let mut buyers = self.richer_than(max(least, price), lot);
        let able = buyers.members();
        if units < able {
            let mut chosen = buyers.depart(units, mix(lot + 1));
            chosen.charge(price, mix(lot + 2));
            self.join(&chosen);
        } else {
            buyers.spend(price * u64::cast_from(units), price, mix(lot + 1));
        }
        self.join(&buyers);
    }

    fn curves(&self) -> Curves {
        let mut curves = Curves {
            people: Array::<i32>::new(comptime!(self.portrait.slots())),
            mean: Array::<i32>::new(comptime!(self.portrait.slots())),
            slope: Array::<u32>::new(comptime!(self.portrait.slots())),
            shape: comptime!(self.portrait.shape),
        };
        for slot in 0..self.layers {
            let curve = Curve::of(&self.slot(slot), comptime!(self.portrait.shape));
            curves.people[slot as usize] = curve.people;
            curves.mean[slot as usize] = curve.mean;
            curves.slope[slot as usize] = curve.slope;
        }
        curves
    }

    fn bill_of_each(&self, curves: &Curves, amount: u64, unit: u64) -> u64 {
        let mut each = share_of(amount, self.members());
        let mut previous = comptime!(u64::MAX).runtime();
        let mut guesses = 0u32;
        while guesses < comptime!(GUESSES) && each != previous {
            previous = each;
            guesses += 1;
            let mut covered = 0u64;
            let mut payers = 0u32;
            for slot in 0..self.layers {
                let parted =
                    self.slot(slot)
                        .part_on(&curves.at(slot), each, comptime!(EVEN_ODDS).runtime());
                covered += parted.poorer.spendable(
                    unit,
                    comptime!(EVEN_ODDS).runtime(),
                    comptime!(self.portrait.shape),
                );
                payers += parted.richer.members;
            }
            each = max(each, share_of(amount - min(covered, amount), payers));
        }
        each
    }

    pub fn spend(&mut self, amount: u64, unit: u64, lot: u32) {
        let held = self.amount();
        self.spend_down(held, held - min(amount, held), unit, lot);
    }

    fn spend_down(&mut self, held: u64, kept: u64, unit: u64, lot: u32) {
        let price = clamp(unit, 1u64, u64::cast_from(comptime!(u32::MAX).runtime()));
        let curves = self.curves();
        let units = share_of(
            self.bill_of_each(&curves, held - kept, unit),
            u32::cast_from(price),
        );
        self.serve(&curves, units * price, price, lot);
        let after = self.amount();
        let unpaid = after - min(after, kept);
        let more = share_of(unpaid, u32::cast_from(price));
        self.sell_one_more(u32::cast_from(more), price, mix(lot + 2));
        let remaining = self.amount();
        if remaining != kept {
            self.balance(remaining, kept, price);
        }
    }

    fn sell_one_more(&mut self, units: u32, price: u64, lot: u32) {
        if units > 0 {
            let mut able = self.richer_than(price, lot);
            let units = min(units, able.members());
            let buyers = able.depart(units, mix(lot + 1));
            self.join(&able);
            for slot in 0..buyers.layers {
                self.admit(
                    &buyers
                        .slot(slot)
                        .lose(price, comptime!(self.portrait.shape)),
                );
            }
            self.broke += buyers.broke;
        }
    }

    fn balance(&mut self, held: u64, amount: u64, unit: u64) {
        let given = amount - min(held, amount);
        let taken = held - min(held, amount);
        let top = self.layers - min(self.layers, 1);
        let layer = self.layer(top);
        let parted = layer.sample(min(layer.members, 1));
        let one = parted.poorer.members == 1 && taken <= parted.poorer.amount && given <= unit;
        if one {
            self.place(top, &parted.richer);
            self.layers = select(parted.richer.members == 0, top, self.layers);
            self.admit(&Layer::alike(1u32, parted.poorer.amount + given - taken));
        } else {
            self.hold(held, amount);
        }
    }

    fn serve(&mut self, curves: &Curves, each: u64, unit: u64, lot: u32) {
        let mut left = Spread::empty(comptime!(self.portrait));
        left.broke = self.broke;
        for slot in 0..self.layers {
            let parted = self
                .slot(slot)
                .part_on(&curves.at(slot), each, mix(lot + slot));
            if parted.poorer.amount >= unit {
                let visit =
                    parted
                        .poorer
                        .visit(unit, mix(lot + slot + 1), comptime!(self.portrait.shape));
                left.admit(&visit.waiting);
                left.admit(&visit.served(comptime!(self.portrait.shape)));
            } else {
                left.admit(&parted.poorer);
            }
            left.admit(&parted.richer.lose(each, comptime!(self.portrait.shape)));
        }
        self.replace(&left);
    }

    fn hold(&mut self, held: u64, amount: u64) {
        self.gain(amount - min(held, amount));
        let mut shares = Split::new(narrowed(amount), narrowed(self.amount()));
        for slot in 0..self.layers {
            let layer = self.slot(slot);
            let share = native(shares.next(narrowed(layer.amount)));
            self.resize_balance(
                slot,
                &layer.resized(layer.members, share, comptime!(self.portrait.shape)),
            );
        }
    }

    pub fn gain(&mut self, amount: u64) {
        let members = self.members();
        let lifted = part_of(amount, self.broke, members);
        let mut served = self.broke;
        let mut given = lifted;
        for slot in 0..self.layers {
            let layer = self.slot(slot);
            served += layer.members;
            let due = part_of(amount, served, members);
            self.resize_balance(
                slot,
                &layer.holding(layer.amount + due - given, comptime!(self.portrait.shape)),
            );
            given = due;
        }
        if lifted > 0 {
            self.admit(&Layer::alike(self.broke, lifted));
            self.broke = 0u32;
        }
    }

    pub fn depart(&mut self, members: u32, lot: u32) -> Spread {
        let all = self.members();
        let mut leaving = Spread::empty(comptime!(self.portrait));
        let mut seen = self.broke;
        let mut gone = picked(lot, members, seen, all);
        leaving.broke = gone;
        self.broke -= gone;
        let count = self.drain_layers();
        for slot in 0..count {
            let layer = self.slot(slot);
            let chosen = picked(mix(lot + slot), members - gone, layer.members, all - seen);
            let parted = layer.sample(chosen);
            leaving.admit(&parted.poorer);
            self.restore(&parted.richer);
            seen += layer.members;
            gone += chosen;
        }
        leaving
    }

    pub fn reach(&self, least: u64, lot: u32) -> Reach {
        let mut reach = Reach {
            members: 0u32,
            amount: 0u64,
        };
        for slot in 0..self.layers {
            let richer = self
                .slot(slot)
                .part(least, mix(lot + slot), comptime!(self.portrait.shape))
                .richer;
            reach.members += richer.members;
            reach.amount += richer.amount;
        }
        reach
    }

    pub fn above(&self, least: u64, lot: u32) -> u64 {
        let mut spare = 0u64;
        for slot in 0..self.layers {
            let richer = self
                .slot(slot)
                .part(least, mix(lot + slot), comptime!(self.portrait.shape))
                .richer;
            let kept = least * u64::cast_from(richer.members);
            spare += richer.amount - min(richer.amount, kept);
        }
        spare
    }

    fn level_reached_by(&self, curves: &Curves, amount: u64) -> u64 {
        let mut level = share_of(self.amount() + amount, self.members());
        let mut previous = 0u64;
        let mut guesses = 0u32;
        while guesses < comptime!(GUESSES) && level != previous {
            previous = level;
            guesses += 1;
            let mut lifted = self.broke;
            let mut held = amount;
            for slot in 0..self.layers {
                let poorer = self
                    .slot(slot)
                    .part_on(&curves.at(slot), level, comptime!(EVEN_ODDS).runtime())
                    .poorer;
                lifted += poorer.members;
                held += poorer.amount;
            }
            level = min(level, share_of(held, lifted));
        }
        level
    }

    pub fn missing_whole(&self, each: u64, unit: u64, lot: u32) -> u64 {
        let whole = whole_units(each, unit);
        portion(self.missing(whole, lot), each, whole)
    }

    pub fn raise_poorest(&mut self, amount: u64, unit: u64, lot: u32) {
        let total = self.amount() + amount;
        let curves = self.curves();
        let level = whole_units(self.level_reached_by(&curves, amount), unit);
        let mut raised = Spread::empty(comptime!(self.portrait));
        let mut needy = Spread::resuming(self.broke, comptime!(self.portrait));
        for slot in 0..self.layers {
            let parted = self
                .slot(slot)
                .part_on(&curves.at(slot), level, mix(lot + slot));
            needy.admit(&parted.poorer);
            raised.admit(&parted.richer);
        }
        let short = needy.members();
        let wanted = level * u64::cast_from(short);
        let cost = wanted - min(needy.amount(), wanted);
        let share = portion(u64::cast_from(short) << 8u64, min(amount, cost), cost);
        let helped = u32::cast_from((share + u64::cast_from(lot >> 24)) >> 8u64);
        let helped = min(helped, short);
        needy.depart(helped, mix(lot + comptime!(self.portrait.layers)));
        raised.admit(&Layer::alike(helped, level * u64::cast_from(helped)));
        raised.join(&needy);
        self.replace(&raised);
        self.balance(self.amount(), total, max(level, 1u64));
    }

    pub fn depart_poorest(&mut self, members: u32) -> Spread {
        let mut leaving = Spread::empty(comptime!(self.portrait));
        let gone = min(self.broke, members);
        leaving.broke = gone;
        self.broke -= gone;
        let mut wanted = members - gone;
        let count = self.drain_layers();
        for slot in 0..count {
            let layer = self.slot(slot);
            let poor = min(wanted, layer.members);
            let parted = layer.poorest(poor, comptime!(self.portrait.shape));
            leaving.admit(&parted.poorer);
            self.restore(&parted.richer);
            wanted -= poor;
        }
        leaving
    }

    pub fn settle(&mut self, members: u32, amount: u64, unit: u64, lot: u32) {
        let all = self.members();
        if all != members {
            self.resettle(all, members, mix(lot + 1));
        }
        let held = self.amount();
        if held > amount {
            self.spend_down(held, amount, unit, lot);
        }
        if held < amount {
            self.gain(amount - held);
        }
    }

    fn resettle(&mut self, all: u32, members: u32, lot: u32) {
        let mut seen = self.broke;
        let mut seated = drawn(members, seen, all, lot);
        self.broke = select(all > 0, seated, members);
        let count = self.drain_layers();
        for slot in 0..count {
            let layer = self.slot(slot);
            seen += layer.members;
            let due = drawn(members, seen, all, lot);
            if due > seated {
                self.admit(&layer.resized(
                    due - seated,
                    layer.amount,
                    comptime!(self.portrait.shape),
                ));
            }
            seated = due;
        }
    }
}
