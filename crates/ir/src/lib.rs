#![no_std]

extern crate alloc;

pub mod row;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Width {
    Word,
    Wide,
}

impl Width {
    pub const fn limit(self) -> u64 {
        match self {
            Self::Word => u32::MAX as u64,
            Self::Wide => u64::MAX,
        }
    }

    fn bits(self) -> u32 {
        match self {
            Self::Word => 32,
            Self::Wide => 64,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binary {
    Add,
    Subtract,
    Multiply,
    MultiplyHigh,
    Divide,
    Remainder,
    Mask,
    Or,
    RightShift,
    Minimum,
    Maximum,
    Select,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduction {
    Keep,
    Constant(u64),
    Left,
    Right,
    Narrow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unsigned {
    width: Width,
    low: u64,
    high: u64,
}

pub struct Evaluation {
    pub bounds: Unsigned,
    pub reduction: Reduction,
}

impl Unsigned {
    pub const fn full(width: Width) -> Self {
        Self {
            width,
            low: 0,
            high: width.limit(),
        }
    }

    pub fn literal(width: Width, n: u64) -> Option<Self> {
        (n <= width.limit()).then_some(Self {
            width,
            low: n,
            high: n,
        })
    }

    pub fn intersect(self, low: u64, high: u64) -> Option<Self> {
        let low = self.low.max(low);
        let high = self.high.min(high);
        (low <= high).then_some(Self {
            width: self.width,
            low,
            high,
        })
    }

    pub fn width(self) -> Width {
        self.width
    }

    pub fn lower(self) -> u64 {
        self.low
    }

    pub fn upper(self) -> u64 {
        self.high
    }

    pub fn fits_word(self) -> bool {
        self.high <= Width::Word.limit()
    }

    pub fn nonzero(self) -> bool {
        self.low > 0
    }

    pub fn constant(self) -> Option<u64> {
        (self.low == self.high).then_some(self.low)
    }

    pub fn cast(self, width: Width) -> Self {
        match self.high <= width.limit() {
            true => Self { width, ..self },
            false => Self::full(width),
        }
    }

    pub fn apply(self, op: Binary, rhs: Self) -> Option<Self> {
        use Binary::*;
        (self.width == rhs.width).then_some(())?;
        let range = |low, high| Self {
            width: self.width,
            low,
            high,
        };
        let bounded = |low: u128, high: u128| match high <= u128::from(self.width.limit()) {
            true => range(low as u64, high as u64),
            false => Self::full(self.width),
        };
        let result = match op {
            Add => bounded(
                u128::from(self.low) + u128::from(rhs.low),
                u128::from(self.high) + u128::from(rhs.high),
            ),
            Subtract if self.low >= rhs.high => range(self.low - rhs.high, self.high - rhs.low),
            Multiply | MultiplyHigh => {
                let shift = match op {
                    MultiplyHigh => self.width.bits(),
                    _ => 0,
                };
                let part = |x, y| (u128::from(x) * u128::from(y)) >> shift;
                bounded(part(self.low, rhs.low), part(self.high, rhs.high))
            }
            Divide if rhs.nonzero() => range(self.low / rhs.high, self.high / rhs.low),
            Remainder if rhs.nonzero() => range(0, self.high.min(rhs.high - 1)),
            Mask => range(0, self.high.min(rhs.high)),
            Or => {
                let bits = (self.high | rhs.high).leading_zeros();
                range(
                    self.low.max(rhs.low),
                    u64::MAX.checked_shr(bits).unwrap_or(0),
                )
            }
            RightShift if rhs.high < u64::from(self.width.bits()) => {
                range(self.low >> rhs.high, self.high >> rhs.low)
            }
            Minimum => range(self.low.min(rhs.low), self.high.min(rhs.high)),
            Maximum => range(self.low.max(rhs.low), self.high.max(rhs.high)),
            Select => range(self.low.min(rhs.low), self.high.max(rhs.high)),
            _ => Self::full(self.width),
        };
        Some(result)
    }

    pub fn evaluate(self, op: Binary, rhs: Self) -> Option<Evaluation> {
        use Binary::*;
        let bounds = self.apply(op, rhs)?;
        let reduction = match op {
            _ if let Some(n) = bounds.constant() => Reduction::Constant(n),
            Minimum if self.high <= rhs.low => Reduction::Left,
            Maximum if self.low >= rhs.high => Reduction::Left,
            Maximum if self.high <= rhs.low => Reduction::Right,
            Minimum if self.low >= rhs.high => Reduction::Right,
            Remainder if self.high < rhs.low => Reduction::Left,
            Add | Multiply | Subtract | Divide | Remainder
                if self.width == Width::Wide
                    && self.fits_word()
                    && rhs.fits_word()
                    && bounds.fits_word() =>
            {
                Reduction::Narrow
            }
            _ => Reduction::Keep,
        };
        Some(Evaluation { bounds, reduction })
    }
}
