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
            Expr::Binary(test) if let Some(bound) = self.bound(test, arm) => {
                self.locals.insert(bound.name, Scalar::Integer(bound.range));
            }
            _ => (),
        }
    }

    fn bound(&self, test: &syn::ExprBinary, arm: Arm) -> Option<Bound> {
        use BinOp::*;
        let (path, literal, op) = match (&*test.left, &*test.right) {
            (Expr::Path(name), Expr::Lit(n)) => (name, n, &test.op),
            _ => None?,
        };
        let name = path.path.get_ident()?;
        let Scalar::Integer(range) = self.get(name) else {
            None?
        };
        let Lit::Int(n) = &literal.lit else { None? };
        let n = n.base10_parse::<u64>().ok()?;
        let limit = range.width().limit();
        let range = match (op, arm) {
            (Lt(_), Arm::Then) | (Ge(_), Arm::Else) => range.intersect(0, n.checked_sub(1)?),
            (Le(_), Arm::Then) | (Gt(_), Arm::Else) => range.intersect(0, n),
            (Gt(_), Arm::Then) | (Le(_), Arm::Else) => range.intersect(n.checked_add(1)?, limit),
            (Ge(_), Arm::Then) | (Lt(_), Arm::Else) => range.intersect(n, limit),
            (Eq(_), Arm::Then) | (Ne(_), Arm::Else) => range.intersect(n, n),
            (Ne(_), Arm::Then) | (Eq(_), Arm::Else) if n == 0 => range.intersect(1, limit),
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
