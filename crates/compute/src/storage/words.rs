use crate::storage::{
    flags::{FaultFlags, KernelFaults},
    layout::*,
};
use bad_econ_compute::kernel::prelude::*;

pub const PRICE_INDEX_BITS: u32 = 5;
pub const PRICE_INDEX_LIMIT: u32 = 1 << PRICE_INDEX_BITS;
pub type Ticks = WordPair;
#[derive(KernelType, Clone, Copy)]
pub struct CheckedTicks {
    pub value: Ticks,
    pub faults: KernelFaults,
}

#[device_fn]
impl CheckedTicks {
    pub fn ceiling_ratio(value: Ticks, numerator: u32, denominator: u32) -> Self {
        TickDivisor {
            value: denominator,
            method: DivisionMethod::Restoring,
        }
        .scaled(value, numerator, comptime!(Rounding::Ceiling))
    }

    pub fn ceiling_ratio_fixed(value: Ticks, numerator: u32, #[comptime] denominator: u32) -> Self {
        TickDivisor::fixed(denominator).scaled(value, numerator, comptime!(Rounding::Ceiling))
    }

    pub fn including(self, prior: CheckedTicks) -> Self {
        CheckedTicks {
            value: self.value,
            faults: self.faults.union(prior.faults),
        }
    }

    pub fn is_valid(&self) -> bool {
        self.faults.is_empty()
    }

    pub fn unwrap_or(self, fallback: Ticks) -> Ticks {
        select(self.is_valid(), self.value, fallback)
    }

    pub fn accumulate(self, faults: &mut KernelFaults) -> Ticks {
        faults.insert(self.faults);
        self.value
    }

    pub fn record(&self, control: &mut [u32]) -> Ticks {
        self.faults.record(control);
        self.value
    }
}

#[device_fn]
pub fn ticks(low: u32, high: u32) -> Ticks {
    Ticks::new(low, high)
}
#[device_fn]
pub fn zero() -> Ticks {
    ticks(0, 0)
}
#[device_fn]
pub fn equal(a: Ticks, b: Ticks) -> bool {
    a.extract(LOW_WORD) == b.extract(LOW_WORD) && a.extract(HIGH_WORD) == b.extract(HIGH_WORD)
}
#[device_fn]
pub fn lt(a: Ticks, b: Ticks) -> bool {
    a.extract(HIGH_WORD) < b.extract(HIGH_WORD)
        || (a.extract(HIGH_WORD) == b.extract(HIGH_WORD)
            && a.extract(LOW_WORD) < b.extract(LOW_WORD))
}
#[device_fn]
pub fn plus(a: Ticks, b: Ticks) -> CheckedTicks {
    let low = a.extract(LOW_WORD) + b.extract(LOW_WORD);
    let carry = u32::cast_from(low < a.extract(LOW_WORD));
    let high = a.extract(HIGH_WORD) + b.extract(HIGH_WORD);
    let result = high + carry;
    CheckedTicks {
        value: ticks(low, result),
        faults: KernelFaults::when(
            high < a.extract(HIGH_WORD) || result < high,
            KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)),
        ),
    }
}
#[device_fn]
pub fn minus(a: Ticks, b: Ticks) -> Ticks {
    ticks(
        a.extract(LOW_WORD) - b.extract(LOW_WORD),
        a.extract(HIGH_WORD)
            - b.extract(HIGH_WORD)
            - u32::cast_from(a.extract(LOW_WORD) < b.extract(LOW_WORD)),
    )
}
#[device_fn]
pub fn minimum(a: Ticks, b: Ticks) -> Ticks {
    select(lt(a, b), a, b)
}
#[device_fn]
pub fn maximum(a: Ticks, b: Ticks) -> Ticks {
    select(lt(a, b), b, a)
}
#[device_fn]
pub fn positive(a: Ticks, b: Ticks) -> Ticks {
    select(lt(a, b), zero(), minus(a, b))
}
#[device_fn]
fn doubled(value: Ticks) -> Ticks {
    ticks(
        value.extract(LOW_WORD) << 1,
        (value.extract(HIGH_WORD) << 1) | (value.extract(LOW_WORD) >> WORD_TOP_BIT),
    )
}

#[device_fn]
pub fn times32(a: u32, b: u32) -> Ticks {
    ticks(a * b, u32::mul_hi(a, b))
}
#[device_fn]
pub fn times(a: Ticks, b: u32) -> CheckedTicks {
    let low = times32(a.extract(LOW_WORD), b);
    let high = times32(a.extract(HIGH_WORD), b);
    let sum = low.extract(HIGH_WORD) + high.extract(LOW_WORD);
    CheckedTicks {
        value: ticks(low.extract(LOW_WORD), sum),
        faults: KernelFaults::when(
            high.extract(HIGH_WORD) > 0 || sum < low.extract(HIGH_WORD),
            KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)),
        ),
    }
}
#[device_fn]
pub fn native(value: Ticks) -> u64 {
    u64::cast_from(value.extract(LOW_WORD)) | (u64::cast_from(value.extract(HIGH_WORD)) << 32)
}

#[device_fn]
pub fn narrowed(value: u64) -> Ticks {
    ticks(u32::cast_from(value), u32::cast_from(value >> 32))
}

#[device_fn]
pub fn divide(a: Ticks, b: u32) -> Ticks {
    let quotient = WordDivisor::new(b).quotient(a.extract(HIGH_WORD), a.extract(LOW_WORD));
    select(b == 0, ticks(u32::MAX, u32::MAX), quotient)
}

#[derive(KernelType)]
struct WordDivisor {
    value: u32,
    shift: u32,
    normalized: u32,
}

#[device_fn]
impl WordDivisor {
    fn new(whole: u32) -> WordDivisor {
        let value = max(whole, 1);
        let shift = value.leading_zeros();
        WordDivisor {
            value,
            shift,
            normalized: value << shift,
        }
    }

    fn digit(&self, remainder: u32, low: u32) -> u32 {
        let carried = (low >> 1) >> (WORD_TOP_BIT - self.shift);
        LimbDivision::word(
            (remainder << self.shift) | carried,
            low << self.shift,
            self.normalized,
        )
    }

    fn quotient(&self, high: u32, low: u32) -> Ticks {
        let head = select(high == 0, low, high) / self.value;
        let mut result = ticks(head, 0);
        if high != 0 {
            result = ticks(self.digit(high - head * self.value, low), head);
        }
        result
    }
}

#[device_fn]
pub fn portion(amount: u64, part: u32, whole: u32) -> u64 {
    let divisor = WordDivisor::new(whole);
    let weight = min(part, whole);
    let low = u32::cast_from(amount);
    let high = u32::cast_from(amount >> 32);
    let upper =
        u64::cast_from(high) * u64::cast_from(weight) + u64::cast_from(u32::mul_hi(low, weight));
    let top = u32::cast_from(upper >> 32);
    let middle = u32::cast_from(upper);
    let mut prefix = 0u32;
    if top != 0 {
        prefix = divisor.digit(top, middle);
    }
    let result = divisor.quotient(middle - prefix * divisor.value, low * weight);
    native(result) + (u64::cast_from(prefix) << 32)
}

#[device_fn]
pub fn portion32(amount: u32, part: u32, whole: u32) -> u32 {
    let weight = min(part, whole);
    let high = u32::mul_hi(amount, weight);
    let low = amount * weight;
    let divisor = WordDivisor::new(whole);
    if high == 0 {
        low / divisor.value
    } else {
        divisor.digit(high, low)
    }
}

#[device_fn]
pub fn quotient(value: u64, divisor: u64) -> u64 {
    let small = narrowed(divisor);
    if small.extract(HIGH_WORD) == 0 {
        native(divide(narrowed(value), small.extract(LOW_WORD)))
    } else {
        long_quotient(value, divisor)
    }
}

#[device_fn]
pub fn quotient_up(value: u64, divisor: u64) -> u64 {
    quotient(value + divisor - 1, divisor)
}

#[device_fn]
pub fn remainder(value: u64, divisor: u64) -> u64 {
    value - quotient(value, divisor) * divisor
}

#[device_fn]
fn long_quotient(value: u64, divisor: u64) -> u64 {
    let shift = narrowed(divisor).extract(HIGH_WORD).leading_zeros();
    let leading = narrowed(divisor << u64::cast_from(shift)).extract(HIGH_WORD) | NORMALIZED;
    let half = narrowed(value >> 1);
    let estimate = LimbDivision::word(half.extract(HIGH_WORD), half.extract(LOW_WORD), leading);
    let digit = (u64::cast_from(estimate) << u64::cast_from(shift)) >> 31;
    let lower = digit - min(digit, 1u64);
    lower + u64::cast_from(value - lower * divisor >= divisor)
}

#[derive(KernelType)]
struct LimbDivision {
    digit: u32,
    remainder: u32,
}

#[device_fn]
impl LimbDivision {
    fn of(head: u32, next: u32, divisor: u32) -> LimbDivision {
        let leading = divisor >> LIMB_BITS;
        let trailing = divisor & LIMB_MASK;
        let estimate = head / leading;
        let available = ((head - estimate * leading) << LIMB_BITS) | next;
        let required = estimate * trailing;
        let excess = required - min(required, available);
        let digit =
            estimate - u32::cast_from(required > available) - u32::cast_from(excess > divisor);
        LimbDivision {
            digit,
            remainder: ((head << LIMB_BITS) | next) - digit * divisor,
        }
    }

    fn word(head: u32, next: u32, divisor: u32) -> u32 {
        let upper = LimbDivision::of(head, next >> LIMB_BITS, divisor);
        let lower = LimbDivision::of(upper.remainder, next & LIMB_MASK, divisor);
        (upper.digit << LIMB_BITS) | lower.digit
    }
}
#[device_fn]
pub fn ratio(a: Ticks, numerator: u32, denominator: u32) -> CheckedTicks {
    TickDivisor {
        value: denominator,
        method: DivisionMethod::Restoring,
    }
    .ratio(a, numerator)
}

const LIMB_BITS: u32 = WORD_BITS / 2;
const LIMB_MASK: u32 = (1 << LIMB_BITS) - 1;
const NORMALIZED: u32 = 1 << WORD_TOP_BIT;

#[derive(Clone, Copy)]
enum DivisionMethod {
    Restoring,
    Limbs,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum Rounding {
    Floor,
    Ceiling,
}

#[derive(KernelType)]
struct TickDivisor {
    value: u32,
    #[fixed]
    method: DivisionMethod,
}

#[device_fn]
impl TickDivisor {
    fn fixed(#[comptime] value: u32) -> Self {
        TickDivisor {
            value,
            method: comptime!(match value {
                2..=65_536 => DivisionMethod::Limbs,
                _ => DivisionMethod::Restoring,
            }),
        }
    }

    fn quotient(&self, value: Ticks) -> Ticks {
        match comptime!(self.method) {
            DivisionMethod::Restoring => divide(value, self.value),
            DivisionMethod::Limbs => {
                let high = value.extract(HIGH_WORD);
                let low = value.extract(LOW_WORD);
                let head = select(high == 0, low, high) / self.value;
                let mut quotient = ticks(head, 0);
                if high != 0 {
                    let middle = ((high - head * self.value) << LIMB_BITS) | (low >> LIMB_BITS);
                    let upper_limb = middle / self.value;
                    let bottom =
                        ((middle - upper_limb * self.value) << LIMB_BITS) | (low & LIMB_MASK);
                    quotient = ticks((upper_limb << LIMB_BITS) | (bottom / self.value), head);
                }
                quotient
            }
        }
    }

    fn ratio(&self, value: Ticks, numerator: u32) -> CheckedTicks {
        self.scaled(value, numerator, comptime!(Rounding::Floor))
    }

    fn scaled(&self, value: Ticks, numerator: u32, #[comptime] rounding: Rounding) -> CheckedTicks {
        let product = times(value, numerator);
        let mut fraction = product.value;
        let mut whole = zero();
        let mut faults = KernelFaults::none();
        if !product.faults.is_empty() || self.value == 0 {
            let quotient = self.quotient(value);
            let remainder = minus(value, times(quotient, self.value).value);
            whole = times(quotient, numerator).accumulate(&mut faults);
            fraction = times32(remainder.extract(LOW_WORD), numerator);
        }
        let partial = self.quotient(fraction);
        let mut result = plus(whole, partial);
        result.faults.insert(faults);
        if comptime!(matches!(rounding, Rounding::Ceiling)) {
            let remainder = minus(fraction, times(partial, self.value).value);
            let rounded = plus(
                result.value,
                ticks(u32::cast_from(!equal(remainder, zero())), 0),
            );
            result.value = rounded.value;
            result.faults.insert(rounded.faults);
        }
        result
    }
}

#[device_fn]
pub fn divide_fixed(value: Ticks, #[comptime] denominator: u32) -> Ticks {
    TickDivisor::fixed(denominator).quotient(value)
}

#[device_fn]
pub fn ratio_fixed(value: Ticks, numerator: u32, #[comptime] denominator: u32) -> CheckedTicks {
    TickDivisor::fixed(denominator).ratio(value, numerator)
}
#[device_fn]
pub fn fraction_index(numerator: Ticks, denominator: Ticks) -> u32 {
    let bounded = minimum(numerator, denominator);
    let mut remainder = bounded;
    let mut result = 0u32;
    #[unroll]
    for _step in 0..PRICE_INDEX_BITS {
        let carry = remainder.extract(HIGH_WORD) >> WORD_TOP_BIT;
        remainder = doubled(remainder);
        let digit = carry != 0 || !lt(remainder, denominator);
        remainder = select(digit, minus(remainder, denominator), remainder);
        result = result * 2 + u32::cast_from(digit);
    }
    select(equal(bounded, denominator), PRICE_INDEX_LIMIT, result)
}
#[device_fn]
pub fn leading_zeros(value: Ticks) -> u32 {
    let high = value.extract(HIGH_WORD);
    select(
        high == 0,
        WORD_BITS + value.extract(LOW_WORD).leading_zeros(),
        high.leading_zeros(),
    )
}

#[device_fn]
pub fn bounded_product_ratio(a: Ticks, b: Ticks, denominator: Ticks) -> Ticks {
    let blank = leading_zeros(b);
    if leading_zeros(a) + blank >= TICK_BITS && !equal(denominator, zero()) {
        narrowed(quotient(native(a) * native(b), native(denominator)))
    } else {
        long_product_ratio(a, b, denominator, TICK_BITS - blank)
    }
}

#[device_fn]
pub fn bounded_product_ceiling(a: Ticks, b: Ticks, denominator: Ticks) -> Ticks {
    let floor = bounded_product_ratio(a, b, denominator);
    let left = native(a) * native(b) - native(floor) * native(denominator);
    plus(floor, ticks(u32::cast_from(left != 0), 0)).value
}

#[device_fn]
fn long_product_ratio(a: Ticks, b: Ticks, denominator: Ticks, bits: u32) -> Ticks {
    let mut quotient = zero();
    let mut remainder = zero();
    for index in 0..bits {
        let bit = bits - 1 - index;
        let digit = (select(bit >= WORD_BITS, b.extract(HIGH_WORD), b.extract(LOW_WORD))
            >> (bit & WORD_TOP_BIT))
            & 1;
        let carry = remainder.extract(HIGH_WORD) >> WORD_TOP_BIT;
        remainder = doubled(remainder);
        let reduce = carry != 0 || !lt(remainder, denominator);
        remainder = select(reduce, minus(remainder, denominator), remainder);
        let added = plus(remainder, select(digit == 1, a, zero()));
        let reduce_again = added.faults.bits() != 0 || !lt(added.value, denominator);
        remainder = select(reduce_again, minus(added.value, denominator), added.value);
        quotient = plus(
            doubled(quotient),
            ticks(u32::cast_from(reduce) + u32::cast_from(reduce_again), 0),
        )
        .value;
    }
    quotient
}

#[device_fn]
pub fn ceildiv(a: u32, b: u32) -> u32 {
    a / b + u32::cast_from(!a.is_multiple_of(b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::batch::{self, RecordInput};
    use crate::storage::{
        rows::word_layout,
        tiles::{Row, Words},
    };
    use crate::system::AsBufferArg;
    use crate::{Device, gpu::device::TEST_WORKGROUP};
    use crate::{
        system,
        system::{Config, Members, Tiling, dispatch},
    };
    use anyhow::Result;
    use bad_econ_words::ticks::TickLayout;

    word_layout!(
        #[derive(Debug)]
        struct ProbeInput {
            left: TickLayout => LEFT,
            numerator: u32 => NUMERATOR,
            denominator: u32 => DENOMINATOR,
            right: TickLayout => RIGHT,
        }
    );

    word_layout!(
        struct ProbeOutput {
            sum: TickLayout => SUM,
            sum_faults: u32 => SUM_FAULTS,
            product: TickLayout => PRODUCT,
            product_faults: u32 => PRODUCT_FAULTS,
            quotient: TickLayout => QUOTIENT,
            ratio: TickLayout => RATIO,
            ratio_faults: u32 => RATIO_FAULTS,
            portion: TickLayout => PORTION,
            portion32: u32 => PORTION32,
            ceiling: TickLayout => CEILING,
            ceiling_faults: u32 => CEILING_FAULTS,
            fraction: u32 => FRACTION,
            difference: TickLayout => DIFFERENCE,
        }
    );

    #[derive(KernelType, KernelArgs)]
    struct ArithmeticInput {
        cases: Words,
        output: Words,
        count: u32,
        #[fixed]
        fixed_divisor: Option<u32>,
    }

    #[system(threads)]
    fn arithmetic_probe(probe: Config<ArithmeticInput>, members: Members) {
        let mut probe = probe.value;
        let fixed_divisor = comptime!(probe.fixed_divisor);
        if members.item < probe.count {
            let case = Row::of(
                &probe.cases,
                members.item,
                comptime!(ProbeInput::WORDS as u32),
            );
            let a = case.amount(ProbeInput::LEFT);
            let numerator = case.number(ProbeInput::NUMERATOR);
            let denominator = case.number(ProbeInput::DENOMINATOR);
            let b = case.amount(ProbeInput::RIGHT);
            let sum = plus(a, b);
            let product = times(a, numerator);
            let divisor = match comptime!(fixed_divisor) {
                Some(value) => TickDivisor::fixed(comptime!(value)),
                None => TickDivisor {
                    value: denominator,
                    method: DivisionMethod::Restoring,
                },
            };
            let quotient = divisor.quotient(a);
            let scaled = divisor.ratio(a, numerator);
            let ceiling = match comptime!(fixed_divisor) {
                Some(value) => CheckedTicks::ceiling_ratio_fixed(a, numerator, comptime!(value)),
                None => CheckedTicks::ceiling_ratio(a, numerator, denominator),
            };
            let difference = minus(a, b);
            let mut result = Row::of(
                &probe.output,
                members.item,
                comptime!(ProbeOutput::WORDS as u32),
            );
            result.set_amount(ProbeOutput::SUM, sum.value);
            result.set_number(ProbeOutput::SUM_FAULTS, sum.faults.bits());
            result.set_amount(ProbeOutput::PRODUCT, product.value);
            result.set_number(ProbeOutput::PRODUCT_FAULTS, product.faults.bits());
            result.set_amount(ProbeOutput::QUOTIENT, quotient);
            result.set_amount(ProbeOutput::RATIO, scaled.value);
            result.set_number(ProbeOutput::RATIO_FAULTS, scaled.faults.bits());
            result.set_amount(
                ProbeOutput::PORTION,
                narrowed(portion(native(a), numerator, denominator)),
            );
            result.set_number(
                ProbeOutput::PORTION32,
                portion32(a.extract(LOW_WORD), numerator, denominator),
            );
            result.set_amount(ProbeOutput::CEILING, ceiling.value);
            result.set_number(ProbeOutput::CEILING_FAULTS, ceiling.faults.bits());
            result.set_number(ProbeOutput::FRACTION, fraction_index(a, b));
            result.set_amount(ProbeOutput::DIFFERENCE, difference);
        }
    }

    #[derive(KernelType, KernelArgs)]
    struct FoldedInput {
        output: Words,
        #[fixed]
        value: u64,
        #[fixed]
        divisor: u64,
    }

    #[system(threads)]
    fn folded_quotient_probe(probe: Config<FoldedInput>, members: Members) {
        let mut probe = probe.value;
        if members.item == 0 {
            let folded = quotient(comptime!(probe.value), comptime!(probe.divisor));
            probe.output.set_amount(0u32, narrowed(folded));
        }
    }

    #[test]
    fn quotients_of_numbers_known_in_advance_compile_on_gpu() -> Result<()> {
        let device = crate::testing::device(TEST_WORKGROUP)?;
        [0u64, 1, 5, 1 << 40, u64::MAX]
            .into_iter()
            .flat_map(|value| [1u64, 5, 1000, 1_000_000_000_000].map(|divisor| (value, divisor)))
            .try_for_each(|(value, divisor)| {
                let output = device.empty(TICK_WORDS);
                dispatch(
                    &device,
                    folded_quotient_probe,
                    Tiling::items(1),
                    FoldedInputLaunch {
                        output: output.buffer_arg(),
                        value,
                        divisor,
                    },
                );
                let words = device.read(&output)?;
                assert_eq!(bytemuck::cast_slice::<u32, u64>(&words), [value / divisor]);
                Ok(())
            })
    }

    #[derive(KernelType, KernelArgs)]
    struct DivisionInput {
        cases: Words,
        output: Words,
        count: u32,
    }

    #[system(threads)]
    fn quotient_probe(probe: Config<DivisionInput>, members: Members) {
        let mut probe = probe.value;
        if members.item < probe.count {
            let first = members.item * comptime!(2 * TICK_WORDS as u32);
            let second = first + comptime!(TICK_WORDS as u32);
            let value = native(probe.cases.amount(first));
            let divisor = native(probe.cases.amount(second));
            probe
                .output
                .set_amount(first, narrowed(quotient(value, divisor)));
            probe
                .output
                .set_amount(second, narrowed(remainder(value, divisor)));
        }
    }

    #[test]
    fn quotients_match_the_host_at_every_width_on_gpu() -> Result<()> {
        let device = crate::testing::device(TEST_WORKGROUP)?;
        let operands = (0..u64::from(u64::BITS))
            .flat_map(|bits| {
                let edge = 1u64 << bits;
                [edge, edge - 1, edge | edge >> 1, drawn(17, bits) >> bits]
            })
            .chain([u64::MAX, u64::MAX - 1])
            .collect::<Vec<_>>();
        let cases = operands
            .iter()
            .flat_map(|&value| {
                operands
                    .iter()
                    .filter(|&&divisor| divisor > 0)
                    .map(move |&divisor| [value, divisor])
            })
            .collect::<Vec<_>>();
        let output = device.empty(cases.len() * 2 * TICK_WORDS);
        dispatch(
            &device,
            quotient_probe,
            Tiling::items(cases.len()),
            DivisionInputLaunch {
                cases: device.tensor(bytemuck::cast_slice(&cases)).buffer_arg(),
                output: output.buffer_arg(),
                count: cases.len() as u32,
            },
        );
        let divided = device.read(&output)?;
        let expected = cases
            .iter()
            .map(|[value, divisor]| [value / divisor, value % divisor])
            .collect::<Vec<_>>();
        assert_eq!(bytemuck::cast_slice::<u32, [u64; 2]>(&divided), expected);
        Ok(())
    }

    fn drawn(seed: u64, index: u64) -> u64 {
        let mixed = (seed << 32 | index).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let folded = (mixed ^ mixed >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        folded ^ folded >> 27
    }

    fn check(device: &Device, fixed_divisor: Option<u32>) -> Result<()> {
        let edges = [
            0,
            1,
            u32::MAX as u64,
            1u64 << WORD_BITS,
            (1u64 << (TICK_BITS - 1)) - 1,
            1u64 << (TICK_BITS - 1),
            u64::MAX - 1,
            u64::MAX,
        ];
        let cases = (0..4096u64)
            .map(|index| {
                let draw = drawn(81, index);
                let a = match index {
                    _ if (index as usize) < edges.len().pow(2) => {
                        edges[index as usize % edges.len()]
                    }
                    _ if index % 2 == 0 => u64::from(draw as u32),
                    _ => draw,
                };
                let b = match index {
                    _ if (index as usize) < edges.len().pow(2) => {
                        edges[index as usize / edges.len()].max(1)
                    }
                    _ => draw.rotate_left(19).max(1),
                };
                let n = match index % 4 {
                    0 => 1000,
                    1 => 1,
                    2 => u32::MAX,
                    _ => draw as u32,
                };
                let d = fixed_divisor.unwrap_or(match index % 4 {
                    0 => 1000,
                    1 => u32::MAX,
                    2 => 1,
                    _ => (draw >> WORD_BITS) as u32 | 1,
                });
                ProbeInput {
                    left: a.into(),
                    numerator: n,
                    denominator: d,
                    right: b.into(),
                }
            })
            .collect::<Vec<_>>();
        let input = device.tensor(bytemuck::cast_slice(&cases));
        let output = device.empty(cases.len() * ProbeOutput::WORDS);
        dispatch(
            device,
            arithmetic_probe,
            Tiling::over(cases.len(), TEST_WORKGROUP),
            ArithmeticInputLaunch {
                cases: input.buffer_arg(),
                output: output.buffer_arg(),
                count: cases.len() as u32,
                fixed_divisor,
            },
        );
        let actual = device.read(&output)?;
        for (case, output) in cases
            .iter()
            .zip(bytemuck::cast_slice::<u32, ProbeOutput>(&actual))
        {
            let a = u64::from(case.left);
            let b = u64::from(case.right);
            let n = case.numerator;
            let d = case.denominator;
            let wide_sum = u128::from(a) + u128::from(b);
            let wide_product = u128::from(a) * u128::from(n);
            let wide_ratio = wide_product / u128::from(d);
            let faults = |wide| match wide > u128::from(u64::MAX) {
                true => FaultFlags::ARITHMETIC_OVERFLOW,
                false => FaultFlags::empty(),
            };
            assert_eq!(u64::from(output.sum), wide_sum as u64, "sum {case:?}");
            assert_eq!(FaultFlags::new(output.sum_faults)?, faults(wide_sum));
            assert_eq!(
                u64::from(output.product),
                wide_product as u64,
                "product {case:?}"
            );
            assert_eq!(
                FaultFlags::new(output.product_faults)?,
                faults(wide_product)
            );
            assert_eq!(
                u64::from(output.quotient),
                a / u64::from(d),
                "division {case:?}"
            );
            assert_eq!(u64::from(output.ratio), wide_ratio as u64, "ratio {case:?}");
            assert_eq!(FaultFlags::new(output.ratio_faults)?, faults(wide_ratio));
            let allocated = |value: u64| u128::from(value) * u128::from(n.min(d)) / u128::from(d);
            assert_eq!(u64::from(output.portion), allocated(a) as u64, "{case:?}");
            assert_eq!(
                output.portion32,
                allocated(u64::from(a as u32)) as u32,
                "{case:?}"
            );
            let ceiling = wide_product.div_ceil(u128::from(d));
            assert_eq!(
                u64::from(output.ceiling),
                ceiling as u64,
                "ceiling {case:?}"
            );
            assert_eq!(FaultFlags::new(output.ceiling_faults)?, faults(ceiling));
            assert_eq!(
                output.fraction,
                (u128::from(a.min(b)) * u128::from(PRICE_INDEX_LIMIT) / u128::from(b)) as u32,
                "fraction {case:?}"
            );
            assert_eq!(
                u64::from(output.difference),
                a.wrapping_sub(b),
                "subtraction {case:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn division_preserves_zero_divisors_wide_edges_and_daily_rates_on_gpu() -> Result<()> {
        let denominators = [
            0,
            1,
            2,
            3,
            90,
            125,
            365,
            1000,
            65_535,
            65_536,
            0x8000_ffff,
            0x8001_fffe,
            1 << 31,
            u32::MAX,
        ];
        let edges = [
            0,
            1,
            u64::from(u32::MAX) - 1,
            u64::from(u32::MAX),
            1u64 << 32,
            (1u64 << 32) + 1,
            5_000_000_000,
            20_000_000_000,
            1_000_000_000_000,
            (1u64 << 63) - 1,
            1u64 << 63,
            u64::MAX - 1,
            u64::MAX,
        ];
        let cases = edges
            .into_iter()
            .flat_map(|value| {
                denominators.into_iter().map(move |denominator| ProbeInput {
                    left: value.into(),
                    numerator: 0,
                    denominator,
                    right: 0u64.into(),
                })
            })
            .chain((0x8000u32..=0xffff).map(|leading| {
                let denominator = (leading << 16) | 0xffff;
                ProbeInput {
                    left: ((u64::from(denominator) << 32) - 1).into(),
                    numerator: 0,
                    denominator,
                    right: 0u64.into(),
                }
            }))
            .chain((0..4096u64).map(|index| {
                let draw = drawn(83, index);
                ProbeInput {
                    left: draw.into(),
                    numerator: 0,
                    denominator: draw.rotate_left(19) as u32 >> (index % 32),
                    right: 0u64.into(),
                }
            }))
            .collect::<Vec<_>>();
        for workgroup in [32, 256] {
            let device = crate::testing::device(workgroup)?;
            let quotients =
                batch::records::<_, TickLayout, ProbeInput>(&device, division_probe, &cases)?;
            for (case, quotient) in cases.iter().zip(quotients) {
                let expected = match case.denominator {
                    0 => u64::MAX,
                    divisor => u64::from(case.left) / u64::from(divisor),
                };
                assert_eq!(u64::from(quotient), expected, "{case:?}, WG{workgroup}");
            }
        }
        Ok(())
    }

    word_layout!(
        #[derive(Debug)]
        struct ShareInput {
            part: TickLayout => PART,
            amount: TickLayout => AMOUNT,
            whole: TickLayout => WHOLE,
        }
    );

    #[test]
    fn product_ratios_match_a_wide_oracle_on_gpu() -> Result<()> {
        let cases = (0..4096u64)
            .map(|index| {
                let [part, amount, whole] =
                    [91, 92, 93].map(|seed| drawn(seed, index) >> (drawn(seed + 7, index) % 64));
                let part = match index % 16 {
                    0 => 0,
                    1 => whole,
                    _ => part % (whole + 1).max(1),
                };
                ShareInput {
                    part: part.into(),
                    amount: amount.into(),
                    whole: whole.max(1).into(),
                }
            })
            .collect::<Vec<_>>();
        let device = crate::testing::device(TEST_WORKGROUP)?;
        let ratios = batch::records::<_, TickLayout, ShareInput>(&device, share_probe, &cases)?;
        for (case, ratio) in cases.iter().zip(ratios) {
            let [part, amount, whole] = [case.part, case.amount, case.whole].map(u64::from);
            let expected = u128::from(part) * u128::from(amount) / u128::from(whole);
            assert_eq!(u128::from(u64::from(ratio)), expected, "{case:?}");
        }
        Ok(())
    }

    #[system(threads)]
    fn share_probe(probe: Config<RecordInput>, members: Members) {
        let mut probe = probe.value;
        if members.item < probe.count {
            let case = probe.record(members.item);
            let ratio = bounded_product_ratio(
                case.amount(ShareInput::PART),
                case.amount(ShareInput::AMOUNT),
                case.amount(ShareInput::WHOLE),
            );
            probe.result(members.item).set_amount(0usize, ratio);
        }
    }

    #[system(threads)]
    fn division_probe(probe: Config<RecordInput>, members: Members) {
        let mut probe = probe.value;
        if members.item < probe.count {
            let case = probe.record(members.item);
            let quotient = divide(
                case.amount(ProbeInput::LEFT),
                case.number(ProbeInput::DENOMINATOR),
            );
            probe.result(members.item).set_amount(0usize, quotient);
        }
    }

    #[test]
    fn portable_words_match_wide_oracle_on_gpu() -> Result<()> {
        let device = crate::testing::device(TEST_WORKGROUP)?;
        check(&device, None)
    }

    #[test]
    fn fixed_divisors_match_wide_oracle_on_gpu() -> Result<()> {
        let device = crate::testing::device(TEST_WORKGROUP)?;
        [1, 90, 180, 1000, 7000, 30_000, 65_536, 65_537]
            .into_iter()
            .try_for_each(|divisor| check(&device, Some(divisor)))
    }
}

#[device_fn]
pub fn divide_up(value: Ticks, divisor: u32, control: &mut [u32]) -> Ticks {
    divide(plus(value, ticks(divisor - 1, 0)).record(control), divisor)
}
