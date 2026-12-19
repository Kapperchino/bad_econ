use super::model::Diagnostic;
use anyhow::Result;
pub use bad_econ_compute::storage::{
    codes::{Code, code_word},
    flags::FaultFlags,
    layout::{HIGH_WORD, LOW_WORD},
    rows::word_layout,
    tiles::Words,
    words::Rounding,
};
use bad_econ_domain::codes::word_codes;
use bad_econ_domain::ledger::TickLayout;
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

pub(super) const BOUNDS: usize = 2;

use bad_econ_compute::system::AsBufferArg;

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AnalyticStatus {
    Available = 0,
    Inadmissible = 1,
    Unresolved = 2,
    Inapplicable = 3,
}
}

impl AnalyticStatus {
    pub(super) fn reported(word: u32) -> Self {
        Self::try_from(word).unwrap_or(Self::Unresolved)
    }

    pub(super) fn diagnostic<T>(self, value: T) -> Diagnostic<T> {
        match self {
            Self::Available => Diagnostic::Available(value),
            Self::Inadmissible => Diagnostic::Inadmissible,
            Self::Unresolved => Diagnostic::UnresolvedAccuracy,
            Self::Inapplicable => Diagnostic::Inapplicable,
        }
    }
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Overflow {
    Contained = 0,
    Exceeded = 1,
}
}

impl Overflow {
    pub(super) fn into_result(self) -> Result<()> {
        match self {
            Self::Contained => Ok(()),
            Self::Exceeded => FaultFlags::ARITHMETIC_OVERFLOW.into_result(),
        }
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

word_layout!(pub(super) struct CertificateWords {
    contracting: u32 => CONTRACTING,
    expanding: u32 => EXPANDING,
});

#[cube]
pub(super) fn status_code(#[comptime] status: AnalyticStatus) -> u32 {
    code_word::<AnalyticStatus>(status)
}

#[derive(CubeType, Clone)]
pub(super) struct StatusWord {
    words: Words,
}

#[cube]
impl StatusWord {
    pub fn of(words: &Words) -> StatusWord {
        StatusWord {
            words: words.clone(),
        }
    }

    pub fn analytic(&self) -> Code<AnalyticStatus> {
        Code::<AnalyticStatus>::load(self.words.get(0u32))
    }

    pub fn set(&mut self, word: u32) {
        self.words.set(0u32, word);
    }
}

#[derive(CubeType)]
pub(super) struct RangeCheck {
    cells: Words,
    slot: u32,
}

#[cube]
impl RangeCheck {
    pub fn of(cells: &Words, slot: u32) -> RangeCheck {
        RangeCheck {
            cells: cells.clone(),
            slot,
        }
    }

    pub fn checked(&self, value: f32) -> f32 {
        if !(value >= 0.0 && value < 18446744073709551616.0) {
            let mut cells = self.cells.clone();
            cells.set(self.slot, code_word::<Overflow>(Overflow::Exceeded));
        }
        value
    }
}

#[derive(CubeType, Clone, Copy)]
pub(super) struct Bounds {
    pub(super) lower: f32,
    pub(super) upper: f32,
}

#[cube]
impl Bounds {
    pub fn divided(&self, scale: f32, range: &RangeCheck) -> Bounds {
        Bounds {
            lower: range.checked(self.lower / scale),
            upper: range.checked(self.upper / scale),
        }
    }

    pub fn plus(&self, other: &Bounds, range: &RangeCheck) -> Bounds {
        Bounds {
            lower: sum(self.lower, other.lower, range),
            upper: sum(self.upper, other.upper, range),
        }
    }
}

#[derive(CubeType, CubeLaunch, Clone)]
#[expand(derive(Clone))]
pub(super) struct Intervals {
    words: Words,
    length: u32,
}

impl IntervalsLaunch {
    pub fn of(data: &CubeTensor, length: usize) -> Self {
        assert!(
            length * BOUNDS <= data.meta.num_elements(),
            "{length} intervals do not fit {} values",
            data.meta.num_elements()
        );
        Self {
            words: data.buffer_arg(),
            length: length as u32,
        }
    }
}

#[cube]
impl Intervals {
    pub fn read(&self, index: u32) -> Bounds {
        Bounds {
            lower: number(&self.words, index),
            upper: number(&self.words, self.length + index),
        }
    }

    pub fn store(&mut self, index: u32, bounds: Bounds) {
        set_number(&mut self.words, index, bounds.lower);
        set_number(&mut self.words, self.length + index, bounds.upper);
    }
}

#[cube]
pub(super) fn number(words: &Words, index: u32) -> f32 {
    f32::reinterpret(words.get(index))
}

#[cube]
pub(super) fn set_number(words: &mut Words, index: u32, value: f32) {
    words.set(index, u32::reinterpret(value));
}

#[cube]
pub(super) fn sum(left: f32, right: f32, range: &RangeCheck) -> f32 {
    range.checked(left + right)
}

#[cube]
pub(super) fn divide_product(
    left: f32,
    right: f32,
    denominator: f32,
    range: &RangeCheck,
) -> Bounds {
    let value = range.checked(left * right / denominator);
    Bounds {
        lower: value,
        upper: value,
    }
}

#[cube]
pub(super) fn signed_difference(
    output: &mut Words,
    #[comptime] offset: usize,
    left: f32,
    right: f32,
    #[comptime] rounding: Rounding,
    range: &RangeCheck,
) {
    let difference = match rounding {
        Rounding::Floor => f32::floor(left - right),
        Rounding::Ceiling => f32::ceil(left - right),
    };
    let magnitude = u64::cast_from(range.checked(f32::abs(difference)));
    output.set(
        comptime!((offset + SignedWords::SIGN) as u32),
        u32::cast_from(difference < 0.0),
    );
    output.set(
        comptime!((offset + SignedWords::MAGNITUDE + LOW_WORD) as u32),
        magnitude as u32,
    );
    output.set(
        comptime!((offset + SignedWords::MAGNITUDE + HIGH_WORD) as u32),
        (magnitude >> 32) as u32,
    );
}
