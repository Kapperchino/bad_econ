use super::{Chain, Fold, Input, Source};
use proc_macro2::TokenStream;
use quote::quote;
use std::collections::BTreeSet;
use syn::{
    Error, Expr, Ident, Local, Pat, Result,
    visit::{self, Visit},
};

#[derive(Default)]
pub(super) struct Reads {
    names: BTreeSet<Ident>,
    error: Option<Error>,
}

impl Reads {
    pub(super) fn accepts(expr: &Expr) -> bool {
        let mut reads = Self::default();
        reads.visit_expr(expr);
        reads.error.is_none()
    }
}

impl<'ast> Visit<'ast> for Reads {
    fn visit_expr_path(&mut self, path: &'ast syn::ExprPath) {
        self.names.extend(path.path.get_ident().cloned());
    }

    fn visit_expr(&mut self, expr: &'ast Expr) {
        let writes = match expr {
            Expr::Assign(_) | Expr::Closure(_) | Expr::Return(_) | Expr::Macro(_) => true,
            Expr::MethodCall(call) => matches!(
                call.method.to_string().as_str(),
                "spawn"
                    | "despawn"
                    | "claim"
                    | "transfer"
                    | "produce"
                    | "consume"
                    | "list"
                    | "emit"
            ),
            Expr::Reference(reference) => reference.mutability.is_some(),
            Expr::Binary(binary) => matches!(
                binary.op,
                syn::BinOp::AddAssign(_)
                    | syn::BinOp::SubAssign(_)
                    | syn::BinOp::MulAssign(_)
                    | syn::BinOp::DivAssign(_)
                    | syn::BinOp::RemAssign(_)
                    | syn::BinOp::ShlAssign(_)
                    | syn::BinOp::ShrAssign(_)
                    | syn::BinOp::BitOrAssign(_)
                    | syn::BinOp::BitAndAssign(_)
                    | syn::BinOp::BitXorAssign(_)
            ),
            _ => false,
        };
        match writes {
            true => {
                self.error = Some(Error::new_spanned(
                    expr,
                    "queries read values, make changes after the query",
                ))
            }
            false => visit::visit_expr(self, expr),
        }
    }
}

pub(super) struct Query {
    pub chain: Chain,
    result: Ident,
    reads: BTreeSet<Ident>,
}

impl Query {
    pub fn new(local: &Local, chain: Chain) -> Result<Self> {
        let result = match &local.pat {
            Pat::Ident(binding) if binding.mutability.is_none() => Ok(binding.ident.clone()),
            pat => Err(Error::new_spanned(
                pat,
                "bind a query to one immutable name",
            )),
        }?;
        let mut reads = Reads::default();
        if let Source::Range { first, past } = &chain.source {
            reads.visit_expr(first);
            reads.visit_expr(past);
        }
        for expression in chain.filters.iter().chain(&chain.value) {
            reads.visit_expr(expression);
        }
        if let Some(grouping) = &chain.grouping {
            reads.visit_expr(&grouping.key);
            reads.visit_expr(&grouping.count);
        }
        if let Some(error) = reads.error {
            Err(error)?;
        }
        Ok(Self {
            chain,
            result,
            reads: reads.names,
        })
    }

    pub fn compatible(&self, pending: &[Self]) -> bool {
        pending.iter().all(|prev| {
            self.chain.source == prev.chain.source
                && self.result != prev.result
                && !self.reads.contains(&prev.result)
        })
    }
}

#[derive(Default)]
pub(super) struct Scan {
    pub begin: TokenStream,
    pub update: TokenStream,
    pub finish: TokenStream,
}

impl Scan {
    pub fn compile(queries: &[Query], inputs: &mut BTreeSet<Input>) -> Result<Self> {
        let mut scan = Self::default();
        for same in queries.chunk_by(|a, b| a.chain.filters == b.chain.filters) {
            let mut step = TokenStream::new();
            for query in same {
                let fold = Fold::compile(&query.chain, &query.result, inputs)?;
                scan.begin.extend(fold.begin);
                step.extend(fold.update);
                scan.finish.extend(fold.finish);
            }
            let update = same[0]
                .chain
                .filters
                .iter()
                .rev()
                .fold(step, |inner, condition| quote!(if #condition { #inner }));
            scan.update.extend(update);
        }
        Ok(scan)
    }
}
