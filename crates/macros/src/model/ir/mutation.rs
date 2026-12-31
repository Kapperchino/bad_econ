use super::assignment;
use syn::Expr;

#[derive(Clone, Copy)]
pub(in crate::model) enum Mutation<'a> {
    Assign { target: &'a Expr, value: &'a Expr },
    Update { target: &'a Expr, value: &'a Expr },
    Borrow(&'a Expr),
    Action,
}

impl<'a> Mutation<'a> {
    pub fn of(expr: &'a Expr) -> Option<Self> {
        match expr {
            Expr::Assign(a) => Some(Self::Assign {
                target: &a.left,
                value: &a.right,
            }),
            Expr::Binary(b) if assignment(&b.op) => Some(Self::Update {
                target: &b.left,
                value: &b.right,
            }),
            Expr::Reference(r) if r.mutability.is_some() => Some(Self::Borrow(&r.expr)),
            Expr::MethodCall(call) if super::Call::of(&call.method) == super::Call::Action => {
                Some(Self::Action)
            }
            _ => None,
        }
    }

    pub fn target(self) -> Option<&'a Expr> {
        match self {
            Self::Assign { target, .. } | Self::Update { target, .. } | Self::Borrow(target) => {
                Some(target)
            }
            Self::Action => None,
        }
    }

    pub fn per_entry(self) -> bool {
        let mut root = self.target();
        while let Some(Expr::Field(field)) = root {
            root = Some(&field.base);
        }
        matches!(root, Some(Expr::Index(_)))
            || matches!(root, Some(Expr::Path(p)) if p.path.is_ident("__query_acc"))
    }
}
