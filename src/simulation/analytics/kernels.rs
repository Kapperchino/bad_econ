use crate::domain::codes::word_codes;
use crate::ledger::TickLayout;
use crate::simulation::storage::{
    codes::{Code, code_word},
    flags::FaultFlags,
    layout::{HIGH_WORD, LOW_WORD},
    rows::word_layout,
    tiles::{CellMut, RowMut, Words, coordinate, coordinates},
};
use anyhow::Result;
use cubecl::prelude::*;
use cubecl::tile::procedural::MemoryValues;
use cubecl::tile::{Dimension, Tile};

pub const ENTRY_WORDS: usize = 3;
pub(super) const BOUNDS: usize = 2;

pub(super) const ITEM: Dimension = Dimension(2);
pub(super) const BOUND: Dimension = Dimension(3);
pub(super) const WORD: Dimension = Dimension(4);
pub(super) const FIELD: Dimension = Dimension(5);
pub(super) const CELL: Dimension = Dimension(6);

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
    pub fn of(tile: &Tile) -> StatusWord {
        StatusWord {
            words: Words::of(tile, WORD),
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
    cell: Tile,
}

#[cube]
impl RangeCheck {
    pub fn of(cell: Tile) -> RangeCheck {
        RangeCheck { cell }
    }

    #[allow(
        clippy::manual_range_contains,
        reason = "CubeCL kernels require scalar comparisons"
    )]
    pub fn checked(&self, value: f32) -> f32 {
        if !(value >= 0.0 && value < 18446744073709551616.0) {
            CellMut::of(self.cell.clone()).set(code_word::<Overflow>(Overflow::Exceeded));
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
    pub fn zero() -> Bounds {
        Bounds {
            lower: 0.0,
            upper: 0.0,
        }
    }

    pub fn quotient(&self, divisor: &Bounds, scale: u32, range: &RangeCheck) -> Bounds {
        Bounds {
            lower: divide_product(self.lower, scale as f32, divisor.upper, range).lower,
            upper: divide_product(self.upper, scale as f32, divisor.lower, range).upper,
        }
    }

    pub fn product_quotient(&self, right: Bounds, divisor: &Bounds, range: &RangeCheck) -> Bounds {
        Bounds {
            lower: divide_product(self.lower, right.lower, divisor.upper, range).lower,
            upper: divide_product(self.upper, right.upper, divisor.lower, range).upper,
        }
    }
}

#[derive(CubeType, Clone)]
pub(super) struct IntervalCell {
    values: MemoryValues,
}

#[cube]
impl IntervalCell {
    pub fn of(window: &Tile) -> IntervalCell {
        IntervalCell {
            values: window.values(),
        }
    }

    pub fn read(&self) -> Bounds {
        Bounds {
            lower: self
                .values
                .read::<f32>(comptime!(vec![BOUND]), &coordinate(0u32)),
            upper: self
                .values
                .read::<f32>(comptime!(vec![BOUND]), &coordinate(1u32)),
        }
    }
}

#[derive(CubeType)]
pub(super) struct IntervalCellMut {
    window: Tile,
}

#[cube]
impl IntervalCellMut {
    pub fn of(window: Tile) -> IntervalCellMut {
        IntervalCellMut { window }
    }

    pub fn store(&mut self, bounds: Bounds) {
        let mut view = self.window.view_mut::<f32, Const<1>>();
        view.write(
            coordinates(0u32, 0u32),
            Vector::<f32, Const<1>>::cast_from(bounds.lower),
        );
        view.write(
            coordinates(1u32, 0u32),
            Vector::<f32, Const<1>>::cast_from(bounds.upper),
        );
    }
}

#[derive(CubeType, Clone)]
pub(super) struct IntervalCells {
    tile: Tile,
    #[cube(comptime)]
    dimension: Dimension,
}

#[cube]
impl IntervalCells {
    pub fn of(tile: &Tile, #[comptime] dimension: Dimension) -> IntervalCells {
        IntervalCells {
            tile: tile.clone(),
            dimension,
        }
    }

    pub fn read(&self, index: u32) -> Bounds {
        let values = self.tile.values();
        Bounds {
            lower: values.read::<f32>(
                comptime!(vec![BOUND, self.dimension]),
                &coordinates(0u32, index),
            ),
            upper: values.read::<f32>(
                comptime!(vec![BOUND, self.dimension]),
                &coordinates(1u32, index),
            ),
        }
    }

    pub fn store(&mut self, index: u32, bounds: Bounds) {
        let mut view = self.tile.view_mut::<f32, Const<1>>();
        view.write(
            coordinates(0u32, index),
            Vector::<f32, Const<1>>::cast_from(bounds.lower),
        );
        view.write(
            coordinates(1u32, index),
            Vector::<f32, Const<1>>::cast_from(bounds.upper),
        );
    }
}

#[derive(CubeType)]
pub(super) struct ValueMut {
    window: Tile,
}

#[cube]
impl ValueMut {
    pub fn of(window: Tile) -> ValueMut {
        ValueMut { window }
    }

    pub fn set(&mut self, value: f32) {
        let mut view = self.window.view_mut::<f32, Const<1>>();
        view.write(coordinate(0u32), Vector::<f32, Const<1>>::cast_from(value));
    }
}

#[cube]
pub(super) fn value_word(tile: &Tile, index: u32) -> f32 {
    tile.values()
        .read::<f32>(comptime!(vec![WORD]), &coordinate(index))
}

#[cube]
pub(super) fn sum(left: f32, right: f32, range: &RangeCheck) -> f32 {
    range.checked(left + right)
}

#[cube]
pub(super) fn scaled(value: f32, numerator: u32, denominator: u32, range: &RangeCheck) -> Bounds {
    let value = range.checked(value * numerator as f32 / denominator as f32);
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
    output: &mut RowMut,
    #[comptime] offset: usize,
    left: f32,
    right: f32,
    #[comptime] rounding: Rounding,
    range: &RangeCheck,
) {
    let difference = match rounding {
        Rounding::Lower => f32::floor(left - right),
        Rounding::Upper => f32::ceil(left - right),
    };
    let magnitude = u64::cast_from(range.checked(f32::abs(difference)));
    output.set_number(
        comptime!(offset + SignedWords::SIGN),
        u32::cast_from(difference < 0.0),
    );
    output.set_number(
        comptime!(offset + SignedWords::MAGNITUDE + LOW_WORD),
        magnitude as u32,
    );
    output.set_number(
        comptime!(offset + SignedWords::MAGNITUDE + HIGH_WORD),
        (magnitude >> 32) as u32,
    );
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum Rounding {
    Lower,
    Upper,
}
