use super::{Effect, Value, block};
use crate::columns::type_name;
use bad_econ_ir::{Binary, Unsigned, Width};
use syn::{BinOp, Expr, Lit, Type};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::model) enum Scalar {
    Integer(Unsigned),
    Bool,
    Signed,
    #[default]
    Unknown,
}

impl Scalar {
    pub fn declared(ty: &Type) -> Self {
        match type_name(ty).as_str() {
            "u32" => Self::Integer(Unsigned::full(Width::Word)),
            "u64" => Self::Integer(Unsigned::full(Width::Wide)),
            "bool" => Self::Bool,
            "i32" => Self::Signed,
            _ => Self::Unknown,
        }
    }

    pub fn wide(self) -> bool {
        matches!(self, Self::Integer(n) if n.width()==Width::Wide)
    }

    pub fn words(self) -> usize {
        1 + usize::from(self.wide() || self == Self::Unknown)
    }

    pub fn compact(self) -> bool {
        matches!(self, Self::Integer(n) if n.width()==Width::Wide && n.fits_word())
    }

    pub(super) fn cast(self, ty: &Type) -> Self {
        match (Self::declared(ty), self) {
            (Self::Integer(dest), Self::Integer(n)) => Self::Integer(n.cast(dest.width())),
            (Self::Integer(dest), Self::Bool) => {
                let zero = Unsigned::literal(dest.width(), 0).expect("zero");
                let one = Unsigned::literal(dest.width(), 1).expect("one");
                Self::Integer(zero.apply(Binary::Select, one).expect("same width"))
            }
            (ty, _) => ty,
        }
    }

    fn combine(self, op: Binary, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::Integer(a), Self::Integer(b)) => {
                a.apply(op, b).map_or(Self::Unknown, Self::Integer)
            }
            (Self::Unknown, Self::Integer(b)) if matches!(op, Binary::Mask | Binary::Remainder) => {
                Unsigned::full(b.width())
                    .apply(op, b)
                    .map_or(Self::Unknown, Self::Integer)
            }
            _ => Self::Unknown,
        }
    }

    pub(super) fn binary(op: &BinOp, left: Self, right: Self) -> Self {
        match op {
            BinOp::Eq(_)
            | BinOp::Ne(_)
            | BinOp::Lt(_)
            | BinOp::Le(_)
            | BinOp::Gt(_)
            | BinOp::Ge(_)
            | BinOp::And(_)
            | BinOp::Or(_) => Self::Bool,
            BinOp::BitAnd(_) | BinOp::BitAndAssign(_) => left.combine(Binary::Mask, right),
            BinOp::BitOr(_) | BinOp::BitOrAssign(_) => left.combine(Binary::Or, right),
            BinOp::Rem(_) | BinOp::RemAssign(_) => left.combine(Binary::Remainder, right),
            BinOp::Div(_) | BinOp::DivAssign(_) => left.combine(Binary::Divide, right),
            BinOp::Add(_) | BinOp::AddAssign(_) => left.combine(Binary::Add, right),
            BinOp::Sub(_) | BinOp::SubAssign(_) => left.combine(Binary::Subtract, right),
            BinOp::Mul(_) | BinOp::MulAssign(_) => left.combine(Binary::Multiply, right),
            BinOp::Shr(_) | BinOp::ShrAssign(_) if matches!(right,Self::Integer(n) if n.upper()<32) => {
                left.combine(Binary::RightShift, right)
            }
            _ => Self::Unknown,
        }
    }

    pub(super) fn infer(source: &Expr, inputs: &[Value<'_>]) -> Self {
        match (source, inputs) {
            (Expr::Lit(lit), _) => match &lit.lit {
                Lit::Int(n) if matches!(n.suffix(), "u32" | "u64") => {
                    let width = match n.suffix() {
                        "u32" => Width::Word,
                        _ => Width::Wide,
                    };
                    n.base10_parse()
                        .ok()
                        .and_then(|n| Unsigned::literal(width, n))
                        .map_or(Self::Unknown, Self::Integer)
                }
                Lit::Bool(_) => Self::Bool,
                _ => Self::Unknown,
            },
            (Expr::Cast(c), [value]) => value.scalar.cast(&c.ty),
            (Expr::Paren(_) | Expr::Group(_), [inner]) => inner.scalar,
            (Expr::Binary(binary), [a, b]) => Self::binary(&binary.op, a.scalar, b.scalar),
            (Expr::Block(b), [.., v]) if block::expression(&b.block) && b.label.is_none() => {
                v.scalar
            }
            (Expr::If(b), [condition, .., yes, no])
                if condition.effect < Effect::Dynamic
                    && b.else_branch.is_some()
                    && block::expression(&b.then_branch) =>
            {
                yes.scalar.combine(Binary::Select, no.scalar)
            }
            _ => Self::Unknown,
        }
    }
}
