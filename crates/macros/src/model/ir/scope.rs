use super::Scalar;
use bad_econ_ir::{Unsigned, Width};
use std::collections::BTreeMap;
use syn::{BinOp, Expr, FnArg, Ident, Lit, Pat, Signature};

#[derive(Clone, Copy)]
pub(in crate::model) enum Arm {
    Then,
    Else,
}

#[derive(Clone, Default)]
pub(in crate::model) struct Scope {
    locals: BTreeMap<Ident, Scalar>,
    lengths: BTreeMap<Ident, Unsigned>,
}

impl Scope {
    pub fn parameters(sig: &Signature) -> Self {
        let mut scope = Self::default();
        for param in &sig.inputs {
            if let FnArg::Typed(param) = param {
                scope.bind(&param.pat, Scalar::declared(&param.ty));
            }
        }
        scope
    }

    pub(super) fn define(&mut self, name: Ident, ty: Scalar, length: Option<Unsigned>) {
        if let Some(length) = length {
            self.lengths.insert(name.clone(), length);
        }
        self.locals.insert(name, ty);
    }

    pub fn get(&self, name: &Ident) -> Scalar {
        self.locals.get(name).copied().unwrap_or_default()
    }

    pub fn bind(&mut self, pat: &Pat, value: Scalar) {
        match pat {
            Pat::Ident(binding) if binding.subpat.is_none() => {
                match (binding.by_ref, binding.mutability) {
                    (None, None) => {
                        self.locals.insert(binding.ident.clone(), value);
                    }
                    _ => {
                        self.locals.remove(&binding.ident);
                    }
                }
            }
            Pat::Type(typed) => self.bind(&typed.pat, Scalar::declared(&typed.ty)),
            Pat::Wild(_) => (),
            _ => self.locals.clear(),
        }
    }

    pub fn arm(&self, condition: &Expr, arm: Arm) -> Self {
        let mut scope = self.clone();
        scope.refine(condition, arm);
        scope
    }

    fn refine(&mut self, condition: &Expr, arm: Arm) {
        match condition {
            Expr::Paren(p) => self.refine(&p.expr, arm),
            Expr::Let(_) => self.locals.clear(),
            Expr::Binary(test)
                if matches!(
                    (&test.op, arm),
                    (BinOp::And(_), Arm::Then) | (BinOp::Or(_), Arm::Else)
                ) =>
            {
                self.refine(&test.left, arm);
                self.refine(&test.right, arm);
            }
            Expr::Binary(test) => {
                for side in [Side::Left, Side::Right] {
                    if let Some(bound) = self.bound(test, arm, side) {
                        self.locals.insert(bound.name, Scalar::Integer(bound.range));
                    }
                }
            }
            _ => (),
        }
    }

    fn operand(&self, expr: &Expr, width: Width) -> Option<Unsigned> {
        match expr {
            Expr::Paren(p) => self.operand(&p.expr, width),
            Expr::Lit(l) if let Lit::Int(n) = &l.lit => {
                Unsigned::literal(width, n.base10_parse().ok()?)
            }
            Expr::Path(p)
                if let Scalar::Integer(n) = self.get(p.path.get_ident()?)
                    && n.width() == width =>
            {
                Some(n)
            }
            Expr::MethodCall(call)
                if call.method == "len"
                    && call.args.is_empty()
                    && let Expr::Path(p) = &*call.receiver =>
            {
                self.lengths.get(p.path.get_ident()?).copied()
            }
            _ => None,
        }
    }

    fn bound(&self, test: &syn::ExprBinary, arm: Arm, side: Side) -> Option<Bound> {
        use BinOp::*;
        let (path, other) = match side {
            Side::Left => (&*test.left, &*test.right),
            Side::Right => (&*test.right, &*test.left),
        };
        let Expr::Path(path) = path else { None? };
        let name = path.path.get_ident()?;
        let Scalar::Integer(range) = self.get(name) else {
            None?
        };
        let rhs = self.operand(other, range.width())?;
        let limit = range.width().limit();
        let range = match (&test.op, arm, side) {
            (Lt(_), Arm::Then, Side::Left)
            | (Ge(_), Arm::Else, Side::Left)
            | (Gt(_), Arm::Then, Side::Right)
            | (Le(_), Arm::Else, Side::Right) => range.intersect(0, rhs.upper().checked_sub(1)?),
            (Le(_), Arm::Then, Side::Left)
            | (Gt(_), Arm::Else, Side::Left)
            | (Ge(_), Arm::Then, Side::Right)
            | (Lt(_), Arm::Else, Side::Right) => range.intersect(0, rhs.upper()),
            (Gt(_), Arm::Then, Side::Left)
            | (Le(_), Arm::Else, Side::Left)
            | (Lt(_), Arm::Then, Side::Right)
            | (Ge(_), Arm::Else, Side::Right) => {
                range.intersect(rhs.lower().checked_add(1)?, limit)
            }
            (Ge(_), Arm::Then, Side::Left)
            | (Lt(_), Arm::Else, Side::Left)
            | (Le(_), Arm::Then, Side::Right)
            | (Gt(_), Arm::Else, Side::Right) => range.intersect(rhs.lower(), limit),
            (Eq(_), Arm::Then, _) | (Ne(_), Arm::Else, _) => {
                range.intersect(rhs.lower(), rhs.upper())
            }
            (Ne(_), Arm::Then, _) | (Eq(_), Arm::Else, _) if rhs.constant() == Some(0) => {
                range.intersect(1, limit)
            }
            _ => None,
        }?;
        Some(Bound {
            name: name.clone(),
            range,
        })
    }

    pub fn iteration(&self, walk: &syn::ExprForLoop) -> Self {
        let mut scope = self.clone();
        scope.bind(
            &walk.pat,
            loop_range(&walk.expr).map_or(Scalar::Unknown, Scalar::Integer),
        );
        scope
    }

    pub fn names(&self) -> impl Iterator<Item = &Ident> {
        self.locals.keys()
    }
}

enum Side {
    Left,
    Right,
}

struct Bound {
    name: Ident,
    range: Unsigned,
}

fn loop_range(expr: &Expr) -> Option<Unsigned> {
    let Expr::Range(range) = expr else { None? };
    let Expr::Lit(first) = range.start.as_deref()? else {
        None?
    };
    let Expr::Lit(last) = range.end.as_deref()? else {
        None?
    };
    let (Lit::Int(first), Lit::Int(last)) = (&first.lit, &last.lit) else {
        None?
    };
    let width = match (first.suffix(), last.suffix()) {
        ("u32", "" | "u32") | ("", "u32") => Width::Word,
        ("u64", "" | "u64") | ("", "u64") => Width::Wide,
        _ => None?,
    };
    let last = last.base10_parse::<u64>().ok()?;
    let high = match range.limits {
        syn::RangeLimits::HalfOpen(_) => last.checked_sub(1)?,
        syn::RangeLimits::Closed(_) => last,
    };
    Unsigned::full(width).intersect(first.base10_parse().ok()?, high)
}
