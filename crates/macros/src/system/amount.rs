use super::Collection;
use quote::quote;
use syn::{
    Block, Error, Expr, ExprMethodCall, Ident, Pat, Result, Stmt,
    ext::IdentExt,
    visit::{self, Visit},
};

struct Projections<'a> {
    name: &'a Ident,
    receivers: usize,
    amounts: usize,
}

impl Projections<'_> {
    fn reads(&self, call: &ExprMethodCall) -> bool {
        matches!(&*call.receiver, Expr::Path(path) if path.path.is_ident(self.name))
    }

    fn amount(&self, expr: &Expr) -> bool {
        matches!(expr, Expr::MethodCall(call) if self.reads(call)
            && call.method == "amount" && call.args.is_empty() && call.attrs.is_empty())
    }

    fn posted(&self, statement: &Stmt) -> bool {
        match statement {
            Stmt::Expr(Expr::MethodCall(call), Some(_)) if call.attrs.is_empty() => {
                call.args.iter().any(|arg| self.amount(arg))
            }
            Stmt::Local(local) if local.attrs.is_empty() && matches!(local.pat, Pat::Ident(_)) => {
                local.init.as_ref().is_some_and(|init| match &*init.expr {
                    Expr::Call(call) if call.attrs.is_empty() => {
                        call.args.iter().any(|arg| self.amount(arg))
                    }
                    Expr::Struct(record) if record.attrs.is_empty() => record
                        .fields
                        .iter()
                        .any(|field| field.attrs.is_empty() && self.amount(&field.expr)),
                    _ => false,
                })
            }
            _ => false,
        }
    }
}

impl<'ast> Visit<'ast> for Projections<'_> {
    fn visit_expr_method_call(&mut self, call: &'ast ExprMethodCall) {
        if self.reads(call) {
            self.receivers += 1;
            self.amounts += usize::from(call.method.unraw() == "amount");
        }
        visit::visit_expr_method_call(self, call);
    }
}

pub(super) fn check(pattern: &Pat, block: &Block, statements: &[Stmt]) -> Result<()> {
    let name = match pattern {
        Pat::Ident(binding) if binding.mutability.is_none() && binding.subpat.is_none() => {
            Ok(&binding.ident)
        }
        _ => Err(Error::new_spanned(
            pattern,
            "bind the collected invoice to an immutable name",
        )),
    }?;
    let mut seen = Projections {
        name,
        receivers: 0,
        amounts: 0,
    };
    statements
        .iter()
        .for_each(|statement| seen.visit_stmt(statement));
    let uses = Collection { name }.uses(quote!(#(#statements)*))?;
    match (
        seen.amounts,
        uses == seen.receivers,
        statements.iter().any(|statement| seen.posted(statement)),
    ) {
        (1, true, true) => Ok(()),
        _ => Err(Error::new_spanned(
            block,
            "pass the collected amount directly to one unconditional posting without aliasing the collection",
        )),
    }
}
