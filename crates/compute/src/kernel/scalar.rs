use super::{Assign, Capture, IntoExpand, KernelType, Scope, Symbol};
use std::fmt::{Debug, Display};

pub trait ShaderPrimitive:
    Copy + Debug + 'static + KernelType<ExpandType = NativeExpand<Self>>
{
    const NAME: &'static str;
    fn bits(self) -> i64 {
        0
    }
    fn wgsl(self) -> String;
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
        scope.value(format!("bitcast<{}>({value})", Self::NAME))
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
        s.value(format!("u32(countLeadingZeros({v}))"))
    }
    fn __expand_mul_hi(s: &Scope, a: NativeExpand<u32>, b: NativeExpand<u32>) -> NativeExpand<u32> {
        s.value(format!("u32((u64({a}) * u64({b})) >> 32u)"))
    }
}
pub trait Numeric: ShaderPrimitive {
    fn __expand_min_value(s: &Scope) -> NativeExpand<Self>;
    fn __expand_max_value(s: &Scope) -> NativeExpand<Self>;
}

macro_rules! number {
    ($t:ty, $name:literal,$suffix:literal) => {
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
            const NAME: &'static str = $name;
            fn bits(self) -> i64 {
                self as i64
            }
            fn wgsl(self) -> String {
                format!(concat!("{:?}", $suffix), self)
            }
            fn integer(n: i64) -> Self {
                n as $t
            }
        }
    };
}
number!(u32, "u32", "u");
number!(usize, "u32", "u");
number!(i32, "i32", "i");
number!(u64, "u64", "lu");
number!(i64, "i64", "li");
number!(f32, "f32", "f");
impl KernelType for bool {
    type ExpandType = NativeExpand<bool>;
}
impl ShaderPrimitive for bool {
    const NAME: &'static str = "bool";
    fn bits(self) -> i64 {
        self as i64
    }
    fn wgsl(self) -> String {
        self.to_string()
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
            Self::Constant(t) => f.write_str(&t.wgsl()),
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
                s.value(self.to_string())
            }
            _ => *self,
        }
    }
}
impl<T: ShaderPrimitive> Assign for NativeExpand<T> {
    fn __expand_assign_method(&mut self, scope: &Scope, value: Self) {
        assert!(
            matches!(self, Self::Local(_)),
            "assignment to immutable GPU value {self}"
        );
        if let Self::Local(id) = self {
            scope.invalidate(*id);
        }
        scope.emit(format!("{self} = {value};"));
    }
}
macro_rules! binary{
    ($($name:ident => $op:literal),*)=>{$(
        pub fn $name(self,s:&Scope,b:Self)->Self{s.value(format!("{} {} {}",self,$op,b))}
    )*}
}
macro_rules! compare{
    ($($name:ident => $op:literal),*)=>{$(
        pub fn $name(self,s:&Scope,b:Self)->NativeExpand<bool>{s.value(format!("{} {} {}",self,$op,b))}
    )*}
}
macro_rules! unary{
    ($($name:ident => $op:literal),*)=>{$(
        pub fn $name(self,s:&Scope)->Self{s.value(format!("{}({})",$op,self))}
    )*}
}
impl<T: ShaderPrimitive> NativeExpand<T> {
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
        match (self, T::NAME, U::NAME) {
            (Self::Constant(t), a, _) if a != "f32" && a != "vec2<u32>" => {
                NativeExpand::integer(t.bits())
            }
            (Self::Value(id), a, b) if a == b => NativeExpand::Value(id),
            (_, "bool", _) => s.value(format!(
                "select({}, {}, {self})",
                U::integer(0).wgsl(),
                U::integer(1).wgsl()
            )),
            (_, _, "bool") => s.value(format!("{self} != {}", T::integer(0).wgsl())),
            _ => s.value(format!("{}({self})", U::NAME)),
        }
    }
    pub fn __expand_eq_method(self, s: &Scope, b: &Self) -> NativeExpand<bool> {
        s.value(format!("{self} == {b}"))
    }
    pub fn __expand_ne_method(self, s: &Scope, b: &Self) -> NativeExpand<bool> {
        s.value(format!("{self} != {b}"))
    }
    pub fn __expand_shl_method(self, s: &Scope, b: Self) -> Self {
        {
            let shift = b.cast::<u32>(s);
            s.value(format!("{self} << {shift}"))
        }
    }
    pub fn __expand_shr_method(self, s: &Scope, b: Self) -> Self {
        {
            let shift = b.cast::<u32>(s);
            s.value(format!("{self} >> {shift}"))
        }
    }
    pub fn __expand_is_multiple_of_method(self, s: &Scope, b: Self) -> NativeExpand<bool> {
        s.value(format!("({self} % {b}) == {}", T::integer(0).wgsl()))
    }
    pub fn __expand_div_ceil_method(self, s: &Scope, b: Self) -> Self {
        s.value(format!(
            "({self} / {b}) + select({}, {}, ({self} % {b}) != {})",
            T::integer(0).wgsl(),
            T::integer(1).wgsl(),
            T::integer(0).wgsl()
        ))
    }
    pub fn __expand_mod_floor_method(self, s: &Scope, b: Self) -> Self {
        s.value(format!("((({self} % {b}) + {b}) % {b})"))
    }
    pub fn not(self, s: &Scope) -> Self {
        let op = match T::NAME {
            "bool" => "!",
            _ => "~",
        };
        s.value(format!("{op}({self})"))
    }
    pub fn __expand_neg_method(self, s: &Scope) -> Self {
        s.value(format!("-({self})"))
    }
    pub fn __expand_add_assign_method(&mut self, s: &Scope, b: Self) {
        self.__expand_assign_method(s, self.__expand_add_method(s, b));
    }
    pub fn __expand_sub_assign_method(&mut self, s: &Scope, b: Self) {
        self.__expand_assign_method(s, self.__expand_sub_method(s, b));
    }
    binary!(__expand_add_method=>"+",__expand_sub_method=>"-",__expand_mul_method=>"*",__expand_div_method=>"/",__expand_rem_method=>"%",__expand_and_method=>"&",__expand_or_method=>"|",__expand_xor_method=>"^",__expand_both_method=>"&&",__expand_either_method=>"||");
    compare!(__expand_lt_method=>"<",__expand_le_method=>"<=",__expand_gt_method=>">",__expand_ge_method=>">=");
    unary!(__expand_ln_method=>"log",__expand_exp_method=>"exp",__expand_leading_zeros_method=>"countLeadingZeros",__expand_trailing_zeros_method=>"countTrailingZeros",__expand_count_ones_method=>"countOneBits",__expand_abs_method=>"abs",__expand_floor_method=>"floor",__expand_ceil_method=>"ceil",__expand_sqrt_method=>"sqrt",__expand_round_method=>"round");
}
pub fn min<T: ShaderPrimitive>(
    s: &Scope,
    a: NativeExpand<T>,
    b: NativeExpand<T>,
) -> NativeExpand<T> {
    s.value(format!("min({a},{b})"))
}
pub fn max<T: ShaderPrimitive>(
    s: &Scope,
    a: NativeExpand<T>,
    b: NativeExpand<T>,
) -> NativeExpand<T> {
    s.value(format!("max({a},{b})"))
}
pub fn select<T: ShaderPrimitive>(
    s: &Scope,
    c: NativeExpand<bool>,
    a: NativeExpand<T>,
    b: NativeExpand<T>,
) -> NativeExpand<T> {
    s.value(format!("select({b},{a},{c})"))
}
macro_rules! subgroup{
    ($($name:ident => $op:literal),*)=>{$(
        pub fn $name<T:ShaderPrimitive>(s:&Scope,a:NativeExpand<T>)->NativeExpand<T>{
            s.positioned();
            s.value(format!("{}({a})",$op))
        }
    )*}
}
subgroup!(plane_exclusive_sum=>"subgroupExclusiveAdd",plane_sum=>"subgroupAdd",plane_min=>"subgroupMin",plane_max=>"subgroupMax",plane_inclusive_sum=>"subgroupInclusiveAdd",plane_any=>"subgroupAny",plane_all=>"subgroupAll");
pub fn plane_shuffle<T: ShaderPrimitive>(
    s: &Scope,
    a: NativeExpand<T>,
    index: NativeExpand<u32>,
) -> NativeExpand<T> {
    s.positioned();
    s.value(format!("subgroupShuffle({a},{index})"))
}
pub fn plane_shuffle_xor<T: ShaderPrimitive>(
    s: &Scope,
    a: NativeExpand<T>,
    index: NativeExpand<u32>,
) -> NativeExpand<T> {
    s.positioned();
    s.value(format!("subgroupShuffleXor({a},{index})"))
}
pub fn sync_group(s: &Scope) {
    s.positioned();
    s.emit("workgroupBarrier();".into())
}
pub fn sync_storage(s: &Scope) {
    s.positioned();
    s.emit("storageBarrier();".into())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WordPair([u32; 2]);
impl KernelType for WordPair {
    type ExpandType = NativeExpand<WordPair>;
}
impl ShaderPrimitive for WordPair {
    const NAME: &'static str = "vec2<u32>";
    fn wgsl(self) -> String {
        format!("vec2<u32>({}u,{}u)", self.0[0], self.0[1])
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
            _ => s.value(format!("vec2<u32>({low},{high})")),
        }
    }
}
impl NativeExpand<WordPair> {
    pub fn __expand_extract_method(self, s: &Scope, at: NativeExpand<usize>) -> NativeExpand<u32> {
        s.value(format!("{self}[{at}]"))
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
    s.value(format!("clamp({a},{low},{high})"))
}
