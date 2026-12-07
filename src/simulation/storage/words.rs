use crate::simulation::storage::{
    flags::{FaultFlags, KernelFaults},
    layout::*,
    tiles::Words,
};
use cubecl::prelude::*;

pub const PRICE_INDEX_BITS: u32 = 5;
pub const PRICE_INDEX_LIMIT: u32 = 1 << PRICE_INDEX_BITS;
pub type Ticks = Vector<u32, Const<TICK_WORDS>>;
#[derive(CubeType, Clone, Copy)]
pub struct CheckedTicks {
    pub value: Ticks,
    pub faults: KernelFaults,
}

#[cube]
impl CheckedTicks {
    pub fn ceiling_ratio(value: Ticks, numerator: u32, denominator: u32) -> Self {
        TickDivisor {
            value: denominator,
            method: DivisionMethod::Restoring,
        }
        .scaled(value, numerator, comptime!(Rounding::Ceiling))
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

#[cube]
pub fn ticks(low: u32, high: u32) -> Ticks {
    let mut result = Ticks::new(low);
    result.insert(HIGH_WORD, high);
    result
}
#[cube]
pub fn zero() -> Ticks {
    ticks(0, 0)
}
#[cube]
pub fn equal(a: Ticks, b: Ticks) -> bool {
    a.extract(LOW_WORD) == b.extract(LOW_WORD) && a.extract(HIGH_WORD) == b.extract(HIGH_WORD)
}
#[cube]
pub fn lt(a: Ticks, b: Ticks) -> bool {
    a.extract(HIGH_WORD) < b.extract(HIGH_WORD)
        || (a.extract(HIGH_WORD) == b.extract(HIGH_WORD)
            && a.extract(LOW_WORD) < b.extract(LOW_WORD))
}
#[cube]
pub fn plus(a: Ticks, b: Ticks) -> CheckedTicks {
    let low = a.extract(LOW_WORD) + b.extract(LOW_WORD);
    let carry = u32::cast_from(low < a.extract(LOW_WORD));
    let high = a.extract(HIGH_WORD) + b.extract(HIGH_WORD);
    let result = high + carry;
    let mut faults = KernelFaults::none();
    if high < a.extract(HIGH_WORD) || result < high {
        faults.insert(KernelFaults::new(comptime!(
            FaultFlags::ARITHMETIC_OVERFLOW
        )));
    }
    CheckedTicks {
        value: ticks(low, result),
        faults,
    }
}
#[cube]
pub fn minus(a: Ticks, b: Ticks) -> Ticks {
    ticks(
        a.extract(LOW_WORD) - b.extract(LOW_WORD),
        a.extract(HIGH_WORD)
            - b.extract(HIGH_WORD)
            - u32::cast_from(a.extract(LOW_WORD) < b.extract(LOW_WORD)),
    )
}
#[cube]
pub fn minimum(a: Ticks, b: Ticks) -> Ticks {
    ticks(
        select(lt(a, b), a.extract(LOW_WORD), b.extract(LOW_WORD)),
        select(lt(a, b), a.extract(HIGH_WORD), b.extract(HIGH_WORD)),
    )
}
#[cube]
pub fn maximum(a: Ticks, b: Ticks) -> Ticks {
    ticks(
        select(lt(a, b), b.extract(LOW_WORD), a.extract(LOW_WORD)),
        select(lt(a, b), b.extract(HIGH_WORD), a.extract(HIGH_WORD)),
    )
}
#[cube]
pub fn positive(a: Ticks, b: Ticks) -> Ticks {
    {
        let result = minus(a, b);
        ticks(
            select(lt(a, b), 0, result.extract(LOW_WORD)),
            select(lt(a, b), 0, result.extract(HIGH_WORD)),
        )
    }
}
#[cube]
pub fn times32(a: u32, b: u32) -> Ticks {
    ticks(a * b, u32::mul_hi(a, b))
}
#[cube]
pub fn times(a: Ticks, b: u32) -> CheckedTicks {
    let low = times32(a.extract(LOW_WORD), b);
    let high = times32(a.extract(HIGH_WORD), b);
    let sum = low.extract(HIGH_WORD) + high.extract(LOW_WORD);
    let mut faults = KernelFaults::none();
    if high.extract(HIGH_WORD) > 0 || sum < low.extract(HIGH_WORD) {
        faults.insert(KernelFaults::new(comptime!(
            FaultFlags::ARITHMETIC_OVERFLOW
        )));
    }
    CheckedTicks {
        value: ticks(low.extract(LOW_WORD), sum),
        faults,
    }
}
#[cube]
pub fn native(value: Ticks) -> u64 {
    u64::cast_from(value.extract(LOW_WORD)) | (u64::cast_from(value.extract(HIGH_WORD)) << 32)
}

#[cube]
pub fn divide(a: Ticks, b: u32) -> Ticks {
    match b {
        0 => ticks(u32::MAX, u32::MAX),
        1 => a,
        _ => divide_nonunit(a, b),
    }
}

#[cube]
fn divide_nonunit(a: Ticks, b: u32) -> Ticks {
    let high = a.extract(HIGH_WORD);
    let low = a.extract(LOW_WORD);
    let head = select(high == 0, low, high) / b;
    let mut quotient = ticks(head, 0);
    if high != 0 {
        let mut remainder = high - head * b;
        let mut remaining = low;
        let mut tail = 0u32;
        for _ in 0..WORD_BITS {
            let shifted = (remainder << 1) | (remaining >> WORD_TOP_BIT);
            let digit = (remainder >> WORD_TOP_BIT != 0) | (shifted >= b);
            remainder = shifted - select(digit, b, 0);
            remaining <<= 1;
            tail = (tail << 1) | u32::cast_from(digit);
        }
        quotient = ticks(tail, head);
    }
    quotient
}
#[cube]
pub fn ratio(a: Ticks, numerator: u32, denominator: u32) -> CheckedTicks {
    TickDivisor {
        value: denominator,
        method: DivisionMethod::Restoring,
    }
    .ratio(a, numerator)
}

const LIMB_BITS: u32 = WORD_BITS / 2;
const LIMB_MASK: u32 = (1 << LIMB_BITS) - 1;

#[derive(Clone, Copy)]
enum DivisionMethod {
    Restoring,
    Limbs,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(in crate::simulation) enum Rounding {
    Floor,
    Ceiling,
}

#[derive(CubeType)]
struct TickDivisor {
    value: u32,
    #[cube(comptime)]
    method: DivisionMethod,
}

#[cube]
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

#[cube]
pub fn divide_fixed(value: Ticks, #[comptime] denominator: u32) -> Ticks {
    TickDivisor::fixed(denominator).quotient(value)
}

#[cube]
pub fn ratio_fixed(value: Ticks, numerator: u32, #[comptime] denominator: u32) -> CheckedTicks {
    TickDivisor::fixed(denominator).ratio(value, numerator)
}
#[cube]
pub fn fraction_index(numerator: Ticks, denominator: Ticks) -> u32 {
    let bounded = minimum(numerator, denominator);
    let mut remainder = bounded;
    let mut result = 0u32;
    #[unroll]
    for _step in 0..PRICE_INDEX_BITS {
        let carry = remainder.extract(HIGH_WORD) >> WORD_TOP_BIT;
        remainder = ticks(
            remainder.extract(LOW_WORD) << 1,
            (remainder.extract(HIGH_WORD) << 1) | (remainder.extract(LOW_WORD) >> WORD_TOP_BIT),
        );
        let digit = carry != 0 || !lt(remainder, denominator);
        let reduced = minus(remainder, denominator);
        remainder = select(digit, reduced, remainder);
        result = result * 2 + u32::cast_from(digit);
    }
    select(equal(bounded, denominator), PRICE_INDEX_LIMIT, result)
}
#[cube]
pub fn bounded_product_ratio(a: Ticks, b: Ticks, denominator: Ticks) -> Ticks {
    let mut quotient = zero();
    let mut remainder = zero();
    for index in 0..TICK_BITS {
        let bit = TICK_BITS - 1 - index;
        let digit = (select(bit >= WORD_BITS, b.extract(HIGH_WORD), b.extract(LOW_WORD))
            >> (bit & WORD_TOP_BIT))
            & 1;
        let carry = remainder.extract(HIGH_WORD) >> WORD_TOP_BIT;
        remainder = ticks(
            remainder.extract(LOW_WORD) << 1,
            (remainder.extract(HIGH_WORD) << 1) | (remainder.extract(LOW_WORD) >> WORD_TOP_BIT),
        );
        let reduce = carry != 0 || !lt(remainder, denominator);
        remainder = select(reduce, minus(remainder, denominator), remainder);
        let added = plus(remainder, select(digit == 1, a, zero()));
        let reduce_again = added.faults.bits() != 0 || !lt(added.value, denominator);
        remainder = select(reduce_again, minus(added.value, denominator), added.value);
        quotient = ticks(
            quotient.extract(LOW_WORD) << 1,
            (quotient.extract(HIGH_WORD) << 1) | (quotient.extract(LOW_WORD) >> WORD_TOP_BIT),
        );
        quotient = plus(
            quotient,
            ticks(u32::cast_from(reduce) + u32::cast_from(reduce_again), 0),
        )
        .value;
    }
    quotient
}

#[allow(
    clippy::manual_is_multiple_of,
    reason = "CubeCL supports integer remainder"
)]
#[cube]
pub fn ceildiv(a: u32, b: u32) -> u32 {
    a / b + u32::cast_from(a % b != 0)
}
#[cube]
pub fn read_ticks(values: &Words, coordinate: u32) -> Ticks {
    values.amount(coordinate * comptime!(TICK_WORDS as u32))
}
#[cube]
pub fn store(values: &mut Words, coordinate: u32, value: Ticks) {
    values.set_amount(coordinate * comptime!(TICK_WORDS as u32), value);
}

#[cube]
pub fn load_tick_pair(words: &[u32], at: usize, #[comptime] offset: usize) -> Ticks {
    ticks(words[at + offset], words[at + comptime!(offset + 1)])
}

#[cube]
pub fn store_tick_pair(words: &mut [u32], at: usize, #[comptime] offset: usize, value: Ticks) {
    words[at + offset] = value.extract(LOW_WORD);
    words[at + comptime!(offset + 1)] = value.extract(HIGH_WORD);
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::storage::tiles::{Row, RowMut};
    use crate::simulation::system::{Kernel, Partitioning, System, Tiling};
    use crate::{
        arithmetic::{DrawKey, DrawPurpose},
        ledger::TickLayout,
        simulation::{Device, gpu::device::TEST_WORKGROUP},
    };
    use anyhow::Result;
    use bytemuck::{Pod, Zeroable};
    use cubecl::tile::{Dimension, TileTensor};
    use std::mem::offset_of;

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    struct ProbeInput {
        left: TickLayout,
        numerator: u32,
        denominator: u32,
        right: TickLayout,
    }
    impl ProbeInput {
        const LEFT: usize = offset_of!(Self, left) / WORD_BYTES;
        const NUMERATOR: usize = offset_of!(Self, numerator) / WORD_BYTES;
        const DENOMINATOR: usize = offset_of!(Self, denominator) / WORD_BYTES;
        const RIGHT: usize = offset_of!(Self, right) / WORD_BYTES;
        const WORDS: usize = size_of::<Self>() / WORD_BYTES;
    }
    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct ProbeOutput {
        sum: TickLayout,
        sum_faults: u32,
        product: TickLayout,
        product_faults: u32,
        quotient: TickLayout,
        ratio: TickLayout,
        ratio_faults: u32,
        fraction: u32,
        difference: TickLayout,
    }
    impl ProbeOutput {
        const SUM: usize = offset_of!(Self, sum) / WORD_BYTES;
        const SUM_FAULTS: usize = offset_of!(Self, sum_faults) / WORD_BYTES;
        const PRODUCT: usize = offset_of!(Self, product) / WORD_BYTES;
        const PRODUCT_FAULTS: usize = offset_of!(Self, product_faults) / WORD_BYTES;
        const QUOTIENT: usize = offset_of!(Self, quotient) / WORD_BYTES;
        const RATIO: usize = offset_of!(Self, ratio) / WORD_BYTES;
        const RATIO_FAULTS: usize = offset_of!(Self, ratio_faults) / WORD_BYTES;
        const FRACTION: usize = offset_of!(Self, fraction) / WORD_BYTES;
        const DIFFERENCE: usize = offset_of!(Self, difference) / WORD_BYTES;
        const WORDS: usize = size_of::<Self>() / WORD_BYTES;
    }

    const CASE: Dimension = Dimension(2);
    const CASE_WORD: Dimension = Dimension(3);
    const RESULT_WORD: Dimension = Dimension(4);

    #[derive(CubeType, CubeLaunch)]
    struct ArithmeticTiles {
        cases: TileTensor<'static>,
        output: TileTensor<'static>,
        count: u32,
        #[cube(comptime)]
        fixed_divisor: Option<u32>,
    }

    struct ArithmeticProbe;

    #[cube]
    impl Kernel for ArithmeticProbe {
        type Input = ArithmeticTiles;

        fn execute(mut probe: ArithmeticTiles, space: &Partitioning) {
            let fixed_divisor = comptime!(probe.fixed_divisor);
            let cases = probe.cases.tile(space);
            let output = probe.output.tile_mut(space);
            for group in space {
                for unit in &group {
                    if (unit.origin(CASE) as u32) < probe.count {
                        let case = Row::of(&cases.at(&unit), CASE_WORD);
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
                        let difference = minus(a, b);
                        let mut result = RowMut::of(output.at(&unit));
                        result.set_amount(ProbeOutput::SUM, sum.value);
                        result.set_number(ProbeOutput::SUM_FAULTS, sum.faults.bits());
                        result.set_amount(ProbeOutput::PRODUCT, product.value);
                        result.set_number(ProbeOutput::PRODUCT_FAULTS, product.faults.bits());
                        result.set_amount(ProbeOutput::QUOTIENT, quotient);
                        result.set_amount(ProbeOutput::RATIO, scaled.value);
                        result.set_number(ProbeOutput::RATIO_FAULTS, scaled.faults.bits());
                        result.set_number(ProbeOutput::FRACTION, fraction_index(a, b));
                        result.set_amount(ProbeOutput::DIFFERENCE, difference);
                    }
                }
            }
        }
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
        let cases = (0..512u64)
            .map(|index| {
                let draw = DrawKey {
                    seed: 81,
                    day: 0,
                    phase: 0,
                    actor: index,
                    purpose: DrawPurpose::ActorPosition,
                    index: 0,
                }
                .draw();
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
        ArithmeticProbe::launch_tiled(
            device,
            Tiling::over(CASE, cases.len(), TEST_WORKGROUP)
                .axis(CASE_WORD, ProbeInput::WORDS)
                .axis(RESULT_WORD, ProbeOutput::WORDS),
            |binder| ArithmeticTilesLaunch {
                cases: binder.bind(
                    &input,
                    &[CASE, CASE_WORD],
                    &[cases.len(), ProbeInput::WORDS],
                ),
                output: binder.bind(
                    &output,
                    &[CASE, RESULT_WORD],
                    &[cases.len(), ProbeOutput::WORDS],
                ),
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
            .chain((0..1024u64).map(|index| {
                let draw = DrawKey {
                    seed: 83,
                    day: 0,
                    phase: 0,
                    actor: index,
                    purpose: DrawPurpose::ActorPosition,
                    index: 0,
                }
                .draw();
                ProbeInput {
                    left: draw.into(),
                    numerator: 0,
                    denominator: draw.rotate_left(19) as u32,
                    right: 0u64.into(),
                }
            }))
            .collect::<Vec<_>>();
        for workgroup in [32, 256] {
            let device = crate::tests::support::device(workgroup)?;
            let input = device.tensor(bytemuck::cast_slice(&cases));
            let output = device.empty(cases.len() * TICK_WORDS);
            DivisionProbe::launch_tiled(
                &device,
                Tiling::over(CASE, cases.len(), workgroup)
                    .axis(CASE_WORD, ProbeInput::WORDS)
                    .axis(RESULT_WORD, TICK_WORDS),
                |binder| DivisionTilesLaunch {
                    cases: binder.bind(
                        &input,
                        &[CASE, CASE_WORD],
                        &[cases.len(), ProbeInput::WORDS],
                    ),
                    quotients: binder.bind(
                        &output,
                        &[CASE, RESULT_WORD],
                        &[cases.len(), TICK_WORDS],
                    ),
                    count: cases.len() as u32,
                },
            );
            let actual = device.read(&output)?;
            for (case, actual) in cases
                .iter()
                .zip(bytemuck::cast_slice::<u32, TickLayout>(&actual))
            {
                let expected = match case.denominator {
                    0 => u64::MAX,
                    divisor => u64::from(case.left) / u64::from(divisor),
                };
                assert_eq!(u64::from(*actual), expected, "{case:?}, WG{workgroup}");
            }
        }
        Ok(())
    }

    #[derive(CubeType, CubeLaunch)]
    struct DivisionTiles {
        cases: TileTensor<'static>,
        quotients: TileTensor<'static>,
        count: u32,
    }

    struct DivisionProbe;

    #[cube]
    impl Kernel for DivisionProbe {
        type Input = DivisionTiles;

        fn execute(mut probe: DivisionTiles, space: &Partitioning) {
            let cases = probe.cases.tile(space);
            let quotients = probe.quotients.tile_mut(space);
            for group in space {
                for unit in &group {
                    if (unit.origin(CASE) as u32) < probe.count {
                        let case = Row::of(&cases.at(&unit), CASE_WORD);
                        let quotient = divide(
                            case.amount(ProbeInput::LEFT),
                            case.number(ProbeInput::DENOMINATOR),
                        );
                        RowMut::of(quotients.at(&unit)).set_amount(0usize, quotient);
                    }
                }
            }
        }
    }

    #[test]
    fn portable_words_match_wide_oracle_on_gpu() -> Result<()> {
        let device = crate::tests::support::device(TEST_WORKGROUP)?;
        check(&device, None)
    }

    #[test]
    fn fixed_divisors_match_wide_oracle_on_gpu() -> Result<()> {
        let device = crate::tests::support::device(TEST_WORKGROUP)?;
        [1, 90, 180, 1000, 7000, 30_000, 65_536, 65_537]
            .into_iter()
            .try_for_each(|divisor| check(&device, Some(divisor)))
    }
}

#[cube]
pub fn divide_up(value: Ticks, divisor: u32, control: &mut [u32]) -> Ticks {
    divide(plus(value, ticks(divisor - 1, 0)).record(control), divisor)
}
