use crate::domain::codes::word_codes;
use crate::ledger::TickLayout;
use crate::simulation::storage::{
    codes::{Code, code_word},
    flags::{FaultFlags, KernelFaults, PROGRESS_WORD},
    layout::{HIGH_WORD, LOW_WORD},
    rows::word_layout,
};
use cubecl::prelude::*;

pub const ENTRY_WORDS: usize = 3;
pub(super) const STATUS_WORD: usize = PROGRESS_WORD;

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AnalyticStatus {
    Unflagged = 0,
    Available = 1,
    Inadmissible = 2,
    Unresolved = 3,
    Inapplicable = 4,
}
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReciprocalStatus {
    Defined = 0,
    Inapplicable = 1,
    Unresolved = 2,
}
}

word_layout!(pub(super) struct SignedWords {
    sign: u32 => SIGN,
    magnitude: TickLayout => MAGNITUDE,
});

word_layout!(pub(super) struct SignedIntervalWords {
    lower: SignedWords => LOWER,
    upper: SignedWords => UPPER,
});

const _: () = assert!(SignedIntervalWords::UPPER == SignedWords::WORDS);

word_layout!(pub(super) struct ComparisonWords {
    surplus: SignedIntervalWords => SURPLUS,
    rate: SignedIntervalWords => RATE,
});

#[cube]
pub(super) fn status_code(#[comptime] status: AnalyticStatus) -> u32 {
    code_word::<AnalyticStatus>(status)
}

#[cube]
pub(super) fn report_status(control: &[Atomic<u32>], #[comptime] status: AnalyticStatus) {
    control[STATUS_WORD].store(status_code(status));
}

#[cube]
pub(super) fn reported_status(control: &[Atomic<u32>]) -> Code<AnalyticStatus> {
    Code::<AnalyticStatus>::load(control[STATUS_WORD].load())
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct Bounds {
    pub(super) lower: f32,
    pub(super) upper: f32,
}

#[cube]
impl Bounds {
    pub fn read(input: &[f32], index: usize) -> Self {
        Bounds {
            lower: input[index],
            upper: input[input.len() / 2 + index],
        }
    }

    pub fn store(&self, output: &mut [f32], index: usize) {
        output[index] = self.lower;
        output[output.len() / 2 + index] = self.upper;
    }

    pub fn quotient(&self, divisor: &Bounds, scale: u32, control: &[Atomic<u32>]) -> Bounds {
        Bounds {
            lower: divide_product(self.lower, scale as f32, divisor.upper, control).lower,
            upper: divide_product(self.upper, scale as f32, divisor.lower, control).upper,
        }
    }

    pub fn product_quotient(
        &self,
        right: Bounds,
        divisor: &Bounds,
        control: &[Atomic<u32>],
    ) -> Bounds {
        Bounds {
            lower: divide_product(self.lower, right.lower, divisor.upper, control).lower,
            upper: divide_product(self.upper, right.upper, divisor.lower, control).upper,
        }
    }

    pub fn absolute_difference(&self, right: &Bounds) -> Bounds {
        Bounds {
            lower: max(
                positive(self.lower, right.upper),
                positive(right.lower, self.upper),
            ),
            upper: max(
                positive(self.upper, right.lower),
                positive(right.upper, self.lower),
            ),
        }
    }
}

#[cube]
fn positive(left: f32, right: f32) -> f32 {
    max(left - right, 0.0)
}

#[cube]
pub(super) fn sum(left: f32, right: f32, control: &[Atomic<u32>]) -> f32 {
    checked(left + right, control)
}

#[cube]
pub(super) fn scaled(
    value: f32,
    numerator: u32,
    denominator: u32,
    control: &[Atomic<u32>],
) -> Bounds {
    let value = checked(value * numerator as f32 / denominator as f32, control);
    Bounds {
        lower: value,
        upper: value,
    }
}

#[cube]
pub(super) fn divide_product(
    left: f32,
    right: f32,
    denominator: f32,
    control: &[Atomic<u32>],
) -> Bounds {
    let value = checked(left * right / denominator, control);
    Bounds {
        lower: value,
        upper: value,
    }
}

#[cube]
pub(super) fn checked_vector<N: Size>(
    value: Vector<f32, N>,
    control: &[Atomic<u32>],
) -> Vector<f32, N> {
    #[unroll]
    for lane in 0..N::value() {
        checked(value.extract(lane), control);
    }
    value
}

#[derive(CubeType)]
pub(super) struct SignedBoundsWriter<'a> {
    output: &'a mut [u32],
    control: &'a [Atomic<u32>],
}

#[cube]
impl<'a> SignedBoundsWriter<'a> {
    pub fn new(output: &'a mut [u32], control: &'a [Atomic<u32>]) -> Self {
        SignedBoundsWriter::<'a> { output, control }
    }

    pub fn difference(
        &mut self,
        offset: usize,
        left: f32,
        right: f32,
        #[comptime] rounding: Rounding,
    ) {
        let difference = match rounding {
            Rounding::Lower => f32::floor(left - right),
            Rounding::Upper => f32::ceil(left - right),
        };
        let magnitude = u64::cast_from(checked(f32::abs(difference), self.control));
        self.output[offset + SignedWords::SIGN] = u32::cast_from(difference < 0.0);
        self.output[offset + comptime!(SignedWords::MAGNITUDE + LOW_WORD)] = magnitude as u32;
        self.output[offset + comptime!(SignedWords::MAGNITUDE + HIGH_WORD)] =
            (magnitude >> 32) as u32;
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum Rounding {
    Lower,
    Upper,
}

#[cube]
#[allow(
    clippy::manual_range_contains,
    reason = "CubeCL kernels require scalar comparisons"
)]
pub(super) fn checked(value: f32, control: &[Atomic<u32>]) -> f32 {
    if !(value >= 0.0 && value < 18446744073709551616.0) {
        KernelFaults::new(comptime!(FaultFlags::ARITHMETIC_OVERFLOW)).record(control);
    }
    value
}
