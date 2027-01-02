use super::instruction::{Instruction, Operation, PlaneOp};
use super::{Assign, Capture, IntoExpand, KernelElement, KernelType, KernelValue, Scope, Symbol};
use naga::{
    Barrier, BinaryOperator as Binary, CollectiveOperation, Literal, MathFunction, Scalar,
    SubgroupOperation, UnaryOperator,
};
use std::fmt::{Debug, Display};

pub trait ShaderPrimitive:
    Copy + Debug + 'static + KernelType<ExpandType = NativeExpand<Self>>
{
    const SCALAR: Scalar;
    const KIND: KernelElement = KernelElement::Scalar(Self::SCALAR);
    fn bits(self) -> i64 {
        0
    }
    fn literal(self) -> KernelValue;
    fn integer(value: i64) -> Self;
    fn __expand_cast_from<T: ShaderPrimitive>(
        scope: &Scope,
        value: NativeExpand<T>,
    ) -> NativeExpand<Self> {
        value.cast(scope)
    }
    fn __expand_reinterpret<T: ShaderPrimitive>(
        scope: &Scope,
        value: NativeExpand<T>,
    ) -> NativeExpand<Self> {
        scope.value(Operation::Bitcast(value.operand(), Self::SCALAR))
    }
    fn __expand_new(_: &Scope, n: i64) -> NativeExpand<Self> {
        NativeExpand::integer(n)
    }
    fn __expand_from_int(_: &Scope, n: NativeExpand<i32>) -> NativeExpand<Self> {
        NativeExpand::integer(n.constant().unwrap() as i64)
    }
    fn __expand_floor(s: &Scope, v: NativeExpand<Self>) -> NativeExpand<Self> {
        v.__expand_floor_method(s)
    }
    fn __expand_ceil(s: &Scope, v: NativeExpand<Self>) -> NativeExpand<Self> {
        v.__expand_ceil_method(s)
    }
    fn __expand_abs(s: &Scope, v: NativeExpand<Self>) -> NativeExpand<Self> {
        v.__expand_abs_method(s)
    }
    fn __expand_leading_zeros(s: &Scope, v: NativeExpand<Self>) -> NativeExpand<u32> {
        s.compound(1, || v.__expand_leading_zeros_method(s).cast(s))
    }
    fn __expand_mul_hi(s: &Scope, a: NativeExpand<u32>, b: NativeExpand<u32>) -> NativeExpand<u32> {
        s.compound(3, || {
            let product = a.cast::<u64>(s).__expand_mul_method(s, b.cast(s));
            product.__expand_shr_method(s, 32u64.into()).cast(s)
        })
    }
}
pub trait Numeric: ShaderPrimitive {
    fn __expand_min_value(s: &Scope) -> NativeExpand<Self>;
    fn __expand_max_value(s: &Scope) -> NativeExpand<Self>;
}

macro_rules! number {
    ($t:ty, $kind:ident, $variant:ident, $repr:ty) => {
        impl KernelType for $t {
            type ExpandType = NativeExpand<Self>;
        }
        impl Numeric for $t {
            fn __expand_min_value(_: &Scope) -> NativeExpand<Self> {
                Self::MIN.into()
            }
            fn __expand_max_value(_: &Scope) -> NativeExpand<Self> {
                Self::MAX.into()
            }
        }
        impl ShaderPrimitive for $t {
            const SCALAR: Scalar = Scalar::$kind;
            fn bits(self) -> i64 {
                self as i64
            }
            fn literal(self) -> KernelValue {
                KernelValue::Literal(Literal::$variant(self as $repr))
            }
            fn integer(n: i64) -> Self {
                n as $t
            }
        }
    };
}
number!(u32, U32, U32, u32);
number!(usize, U32, U32, u32);
number!(i32, I32, I32, i32);
number!(u64, U64, U64, u64);
number!(i64, I64, I64, i64);
number!(f32, F32, F32, f32);
impl KernelType for bool {
    type ExpandType = NativeExpand<bool>;
}
impl ShaderPrimitive for bool {
    const SCALAR: Scalar = Scalar::BOOL;
    fn bits(self) -> i64 {
        self as i64
    }
    fn literal(self) -> KernelValue {
        KernelValue::Literal(Literal::Bool(self))
    }
    fn integer(n: i64) -> Self {
        n != 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NativeExpand<T> {
    Constant(T),
    Value(usize),
    Local(usize),
}
impl<T: ShaderPrimitive> From<T> for NativeExpand<T> {
    fn from(t: T) -> Self {
        Self::Constant(t)
    }
}
impl<T: ShaderPrimitive> IntoExpand for T {
    type Expand = NativeExpand<T>;
    fn into_expand(self, _: &Scope) -> Self::Expand {
        self.into()
    }
}
impl<T: ShaderPrimitive> Display for NativeExpand<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Constant(t) => Debug::fmt(&t, f),
            Self::Value(i) | Self::Local(i) => write!(f, "v{i}"),
        }
    }
}
impl<T: ShaderPrimitive> Symbol for NativeExpand<T> {
    fn capture(&self, s: &Scope, mode: Capture) -> Self {
        match (mode, self) {
            (Capture::Local, _) => s.local(*self),
            (Capture::Declare, _) => s.local(Self::integer(0)),
            (Capture::Read, Self::Local(id)) => {
                s.alias(s.id_value(), *id);
                s.value(Operation::Read(self.operand()))
            }
            _ => *self,
        }
    }
}
impl<T: ShaderPrimitive> Assign for NativeExpand<T> {
    fn __expand_assign_method(&mut self, scope: &Scope, value: Self) {
        let Self::Local(id) = *self else {
            panic!("assignment to immutable GPU value {self}")
        };
        scope.invalidate(id);
        scope.emit(Instruction::Assign {
            id,
            value: value.operand(),
        });
    }
}

macro_rules! binary {
    ($($name:ident => $op:ident),*) => {$(
        pub fn $name(self, s: &Scope, b: Self) -> Self {
            s.value(Operation::Binary(Binary::$op, self.operand(), b.operand()))
        }
    )*}
}
macro_rules! compare {
    ($($name:ident => $op:ident),*) => {$(
        pub fn $name(self, s: &Scope, b: Self) -> NativeExpand<bool> {
            s.value(Operation::Binary(Binary::$op, self.operand(), b.operand()))
        }
    )*}
}
macro_rules! unary {
    ($($name:ident => $op:ident),*) => {$(
        pub fn $name(self, s: &Scope) -> Self {
            s.value(Operation::Math(MathFunction::$op, self.operand(), None, None))
        }
    )*}
}

impl<T: ShaderPrimitive> NativeExpand<T> {
    pub(super) fn operand(self) -> KernelValue {
        match self {
            Self::Constant(t) => t.literal(),
            Self::Local(id) | Self::Value(id) => KernelValue::Id(id),
        }
    }
    pub fn integer(value: i64) -> Self {
        Self::Constant(T::integer(value))
    }
    pub fn constant(self) -> Option<T> {
        match self {
            Self::Constant(v) => Some(v),
            _ => None,
        }
    }
    pub fn cast<U: ShaderPrimitive>(self, s: &Scope) -> NativeExpand<U> {
        match (self, T::KIND, U::KIND) {
            (Self::Constant(t), KernelElement::Scalar(ty), _) if ty != Scalar::F32 => {
                NativeExpand::integer(t.bits())
            }
            (Self::Value(id), a, b) if a == b => NativeExpand::Value(id),
            (_, KernelElement::Scalar(Scalar::BOOL), _) => s.value(Operation::Select {
                condition: self.operand(),
                yes: U::integer(1).literal(),
                no: U::integer(0).literal(),
            }),
            (_, _, KernelElement::Scalar(Scalar::BOOL)) => s.value(Operation::Binary(
                Binary::NotEqual,
                self.operand(),
                T::integer(0).literal(),
            )),
            _ => s.value(Operation::Cast(self.operand(), U::SCALAR)),
        }
    }
    pub fn __expand_eq_method(self, s: &Scope, b: &Self) -> NativeExpand<bool> {
        s.value(Operation::Binary(
            Binary::Equal,
            self.operand(),
            b.operand(),
        ))
    }
    pub fn __expand_ne_method(self, s: &Scope, b: &Self) -> NativeExpand<bool> {
        s.value(Operation::Binary(
            Binary::NotEqual,
            self.operand(),
            b.operand(),
        ))
    }
    pub fn __expand_shl_method(self, s: &Scope, b: Self) -> Self {
        s.value(Operation::Binary(
            Binary::ShiftLeft,
            self.operand(),
            b.cast::<u32>(s).operand(),
        ))
    }
    pub fn __expand_shr_method(self, s: &Scope, b: Self) -> Self {
        s.value(Operation::Binary(
            Binary::ShiftRight,
            self.operand(),
            b.cast::<u32>(s).operand(),
        ))
    }
    pub fn __expand_is_multiple_of_method(self, s: &Scope, b: Self) -> NativeExpand<bool> {
        s.compound(3, || {
            self.__expand_rem_method(s, b)
                .__expand_eq_method(s, &Self::integer(0))
        })
    }
    pub fn __expand_div_ceil_method(self, s: &Scope, b: Self) -> Self {
        s.compound(5, || {
            let quotient = self.__expand_div_method(s, b);
            let extra = self
                .__expand_rem_method(s, b)
                .__expand_ne_method(s, &Self::integer(0));
            quotient.__expand_add_method(s, extra.cast(s))
        })
    }
    pub fn __expand_mod_floor_method(self, s: &Scope, b: Self) -> Self {
        s.compound(4, || {
            self.__expand_rem_method(s, b)
                .__expand_add_method(s, b)
                .__expand_rem_method(s, b)
        })
    }
    pub fn not(self, s: &Scope) -> Self {
        let op = match T::SCALAR {
            Scalar::BOOL => UnaryOperator::LogicalNot,
            _ => UnaryOperator::BitwiseNot,
        };
        s.value(Operation::Unary(op, self.operand()))
    }
    pub fn __expand_neg_method(self, s: &Scope) -> Self {
        s.value(Operation::Unary(UnaryOperator::Negate, self.operand()))
    }
    pub fn __expand_add_assign_method(&mut self, s: &Scope, b: Self) {
        self.__expand_assign_method(s, self.__expand_add_method(s, b));
    }
    pub fn __expand_sub_assign_method(&mut self, s: &Scope, b: Self) {
        self.__expand_assign_method(s, self.__expand_sub_method(s, b));
    }
    binary!(
        __expand_add_method => Add,
        __expand_sub_method => Subtract,
        __expand_mul_method => Multiply,
        __expand_div_method => Divide,
        __expand_rem_method => Modulo,
        __expand_and_method => And,
        __expand_or_method => InclusiveOr,
        __expand_xor_method => ExclusiveOr,
        __expand_both_method => LogicalAnd,
        __expand_either_method => LogicalOr
    );
    compare!(
        __expand_lt_method => Less,
        __expand_le_method => LessEqual,
        __expand_gt_method => Greater,
        __expand_ge_method => GreaterEqual
    );
    unary!(
        __expand_ln_method => Log,
        __expand_exp_method => Exp,
        __expand_leading_zeros_method => CountLeadingZeros,
        __expand_trailing_zeros_method => CountTrailingZeros,
        __expand_count_ones_method => CountOneBits,
        __expand_abs_method => Abs,
        __expand_floor_method => Floor,
        __expand_ceil_method => Ceil,
        __expand_sqrt_method => Sqrt,
        __expand_round_method => Round
    );
}
pub fn min<T: ShaderPrimitive>(
    s: &Scope,
    a: NativeExpand<T>,
    b: NativeExpand<T>,
) -> NativeExpand<T> {
    s.value(Operation::Math(
        MathFunction::Min,
        a.operand(),
        Some(b.operand()),
        None,
    ))
}
pub fn max<T: ShaderPrimitive>(
    s: &Scope,
    a: NativeExpand<T>,
    b: NativeExpand<T>,
) -> NativeExpand<T> {
    s.value(Operation::Math(
        MathFunction::Max,
        a.operand(),
        Some(b.operand()),
        None,
    ))
}
pub fn select<T: ShaderPrimitive>(
    s: &Scope,
    c: NativeExpand<bool>,
    a: NativeExpand<T>,
    b: NativeExpand<T>,
) -> NativeExpand<T> {
    s.value(Operation::Select {
        condition: c.operand(),
        yes: a.operand(),
        no: b.operand(),
    })
}
macro_rules! subgroup {
    ($($name:ident => $op:ident, $kind:ident);*) => {$(
        pub fn $name<T: ShaderPrimitive>(s: &Scope, a: NativeExpand<T>) -> NativeExpand<T> {
            s.positioned();
            s.value(Operation::Plane(PlaneOp::Collective(SubgroupOperation::$op, CollectiveOperation::$kind), T::KIND, a.operand()))
        }
    )*}
}
subgroup!(
    plane_exclusive_sum => Add, ExclusiveScan;
    plane_sum => Add, Reduce;
    plane_min => Min, Reduce;
    plane_max => Max, Reduce;
    plane_inclusive_sum => Add, InclusiveScan;
    plane_any => Any, Reduce;
    plane_all => All, Reduce
);
pub fn plane_shuffle<T: ShaderPrimitive>(
    s: &Scope,
    a: NativeExpand<T>,
    index: NativeExpand<u32>,
) -> NativeExpand<T> {
    s.positioned();
    s.value(Operation::Plane(
        PlaneOp::Shuffle(index.operand()),
        T::KIND,
        a.operand(),
    ))
}
pub fn plane_shuffle_xor<T: ShaderPrimitive>(
    s: &Scope,
    a: NativeExpand<T>,
    index: NativeExpand<u32>,
) -> NativeExpand<T> {
    s.positioned();
    s.value(Operation::Plane(
        PlaneOp::ShuffleXor(index.operand()),
        T::KIND,
        a.operand(),
    ))
}
pub fn sync_group(s: &Scope) {
    s.positioned();
    s.emit(Instruction::Barrier(Barrier::WORK_GROUP))
}
pub fn sync_storage(s: &Scope) {
    s.positioned();
    s.emit(Instruction::Barrier(Barrier::STORAGE))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WordPair([u32; 2]);
impl KernelType for WordPair {
    type ExpandType = NativeExpand<WordPair>;
}
impl ShaderPrimitive for WordPair {
    const SCALAR: Scalar = Scalar::U32;
    const KIND: KernelElement = KernelElement::Pair;
    fn literal(self) -> KernelValue {
        KernelValue::Pair(self.0)
    }
    fn integer(n: i64) -> Self {
        Self([n as u32; 2])
    }
}
impl WordPair {
    pub fn __expand_new(
        s: &Scope,
        low: NativeExpand<u32>,
        high: NativeExpand<u32>,
    ) -> NativeExpand<Self> {
        match (low, high) {
            (NativeExpand::Constant(lo), NativeExpand::Constant(hi)) => {
                NativeExpand::Constant(Self([lo, hi]))
            }
            _ => s.value(Operation::Pair(low.operand(), high.operand())),
        }
    }
}
impl NativeExpand<WordPair> {
    pub fn __expand_extract_method(self, s: &Scope, at: NativeExpand<usize>) -> NativeExpand<u32> {
        s.value(Operation::Extract(self.operand(), at.operand()))
    }
}

pub trait Int: Numeric {
    const BITS: u32;
}
impl Int for u32 {
    const BITS: u32 = 32;
}
impl Int for u64 {
    const BITS: u32 = 64;
}
pub fn clamp<T: ShaderPrimitive>(
    s: &Scope,
    a: NativeExpand<T>,
    low: NativeExpand<T>,
    high: NativeExpand<T>,
) -> NativeExpand<T> {
    s.value(Operation::Math(
        MathFunction::Clamp,
        a.operand(),
        Some(low.operand()),
        Some(high.operand()),
    ))
}
