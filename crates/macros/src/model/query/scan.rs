use super::{Chain, Fold, Input, Source, chain::Reduction};
use proc_macro2::TokenStream;
use quote::quote;
use std::collections::BTreeSet;
use syn::{
    Error, Expr, Ident, Local, Pat, Result,
    visit::{self, Visit},
};

pub(in crate::model) fn assignment(op: &syn::BinOp) -> bool {
    matches!(
        op,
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
    )
}

#[derive(Default)]
pub(in crate::model) struct Reads {
    names: BTreeSet<Ident>,
    error: Option<Error>,
}

impl Reads {
    fn source(&mut self, source: &Source) {
        match source {
            Source::Range { first, past } => {
                self.visit_expr(first);
                self.visit_expr(past);
            }
            Source::Expand { left, first, past } => {
                self.source(left);
                self.visit_expr(first);
                self.visit_expr(past);
            }
            Source::Matching {
                left, key: link, ..
            }
            | Source::Join { left, link, .. } => {
                self.source(left);
                self.visit_expr(link);
            }
            Source::Flat {
                left,
                inner,
                adapters,
                prefix,
                ..
            } => {
                self.source(left);
                self.source(inner);
                for step in prefix.iter().chain(adapters) {
                    self.visit_expr(step.expression());
                }
            }
            Source::Zip { left, right } | Source::Concat { left, right } => {
                self.source(left);
                self.source(right);
            }
            Source::Full { .. }
            | Source::Rows(_)
            | Source::Sorted { .. }
            | Source::Related { .. } => (),
        }
    }

    pub(in crate::model) fn accepts(expr: &Expr) -> bool {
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
                "transaction"
                    | "batch_transaction"
                    | "batch_lots"
                    | "batch_lots_by"
                    | "batch_transaction_by"
                    | "schedule"
                    | "cancel"
                    | "spawn"
                    | "despawn"
                    | "claim"
                    | "transfer"
                    | "produce"
                    | "consume"
                    | "list"
                    | "emit"
            ),
            Expr::Reference(reference) => reference.mutability.is_some(),
            Expr::Binary(binary) => assignment(&binary.op),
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

#[derive(Default)]
struct Updates {
    shared: bool,
}

impl Updates {
    fn target(&mut self, expr: &Expr) {
        match expr {
            Expr::Index(_) => (),
            Expr::Field(field) => self.target(&field.base),
            Expr::Path(path) if path.path.is_ident("__query_acc") => (),
            _ => self.shared = true,
        }
    }
}

impl<'ast> Visit<'ast> for Updates {
    fn visit_expr(&mut self, expr: &'ast Expr) {
        match expr {
            Expr::Assign(assign) => self.target(&assign.left),
            Expr::Binary(binary) if assignment(&binary.op) => self.target(&binary.left),
            Expr::Reference(reference) if reference.mutability.is_some() => {
                self.target(&reference.expr)
            }
            Expr::MethodCall(call)
                if matches!(
                    call.method.to_string().as_str(),
                    "transaction"
                        | "batch_transaction"
                        | "batch_lots"
                        | "batch_lots_by"
                        | "batch_transaction_by"
                        | "schedule"
                        | "cancel"
                        | "spawn"
                        | "despawn"
                        | "produce"
                        | "consume"
                        | "transfer"
                ) =>
            {
                self.shared = true
            }
            _ => (),
        }
        visit::visit_expr(self, expr);
    }
}

pub(super) struct Query {
    pub chain: Chain,
    result: Ident,
    reads: BTreeSet<Ident>,
}

impl Query {
    pub fn each(chain: Chain) -> Result<Self> {
        Self::build(syn::parse_quote!(__each), chain)
    }

    pub fn new(local: &Local, chain: Chain) -> Result<Self> {
        let result = match &local.pat {
            Pat::Ident(binding) if binding.mutability.is_none() => Ok(binding.ident.clone()),
            pat => Err(Error::new_spanned(
                pat,
                "bind a query to one immutable name",
            )),
        }?;
        Self::build(result, chain)
    }

    pub fn build(result: Ident, chain: Chain) -> Result<Self> {
        let mut reads = Reads::default();
        reads.source(&chain.source);
        if let Reduction::Fold(initial) | Reduction::Reduce(initial) = &chain.reduction {
            reads.visit_expr(initial);
        }
        if !matches!(
            chain.reduction,
            Reduction::Each | Reduction::Sequential | Reduction::Reduce(_)
        ) && let Some(value) = &chain.value
        {
            reads.visit_expr(value);
        }
        for adapter in &chain.adapters {
            reads.visit_expr(adapter.expression());
            if let super::lazy::Adapter::Window { key, .. } = adapter {
                reads.visit_expr(key);
            }
        }
        for expression in chain.before_join.iter().chain(&chain.filters) {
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

    pub fn independent(&self) -> bool {
        let mut updates = Updates::default();
        if matches!(self.chain.reduction, Reduction::Each | Reduction::Reduce(_))
            && let Some(body) = &self.chain.value
        {
            updates.visit_expr(body);
        }
        self.chain.cursor.is_none()
            && !updates.shared
            && !matches!(
                self.chain.reduction,
                Reduction::Sequential | Reduction::Vector(_)
            )
    }

    fn live_words(&self) -> usize {
        match (&self.chain.reduction, &self.chain.grouping) {
            (_, Some(_)) | (Reduction::Ranked { .. }, _) => 8,
            (Reduction::WideSum | Reduction::Sum | Reduction::Minimum | Reduction::Maximum, _) => 2,
            _ => 1,
        }
    }

    pub fn compatible(&self, pending: &[Self]) -> bool {
        let pressure = pending.iter().map(Self::live_words).sum::<usize>() + self.live_words();
        pressure <= 16
            && pending.iter().all(|prev| {
                !self.chain.pulls()
                    && !prev.chain.pulls()
                    && !self.chain.reduction.isolated()
                    && !prev.chain.reduction.isolated()
                    && self.chain.source == prev.chain.source
                    && self.chain.before_join == prev.chain.before_join
                    && self.result != prev.result
                    && !self.reads.contains(&prev.result)
            })
    }
}

#[derive(Default)]
pub(super) struct Scan {
    pub resume: Option<Ident>,
    pub before_join: Vec<Expr>,
    pub begin: TokenStream,
    pub update: TokenStream,
    pub finish: TokenStream,
}

impl Scan {
    pub fn compile(
        queries: &mut [Query],
        inputs: &mut BTreeSet<Input>,
        sources: &super::Sources<'_>,
        sample: Option<&Expr>,
    ) -> Result<Self> {
        let mut scan = Self {
            before_join: queries[0].chain.before_join.clone(),
            ..Self::default()
        };
        for same in queries.chunk_by_mut(|a, b| {
            a.chain.filters == b.chain.filters && a.chain.adapters == b.chain.adapters
        }) {
            let mut step = shared_values(same);
            for query in same.iter() {
                if let Some(cursor) = &query.chain.cursor {
                    let cursor = &cursor.position;
                    if query.chain.nested_cursor() {
                        scan.resume = Some(quote::format_ident!("{cursor}_inner"));
                    }
                    scan.begin.extend(quote!(__query_pos = #cursor;));
                    scan.finish.extend(quote!(#cursor = __query_pos;));
                }
                if query
                    .chain
                    .adapters
                    .iter()
                    .any(|a| matches!(a, super::lazy::Adapter::Window { .. }))
                {
                    inputs.insert(Input::QueryFaults);
                }
                let fold = Fold::compile(&query.chain, &query.result, inputs, sources)?;
                scan.begin.extend(fold.begin);
                step.extend(fold.update);
                scan.finish.extend(fold.finish);
            }
            if let Some(count) = sample
                && same[0].chain.filtered()
            {
                let kept = quote::format_ident!("__kept_{}", same[0].result);
                inputs.insert(Input::Selectivity);
                scan.begin.extend(quote!(let mut #kept = 0u32;));
                step.extend(quote!(#kept += 1;));
                scan.finish
                    .extend(quote!(__selectivity.report(&__query_group, #count, #kept);));
            }
            let step = same[0].chain.adapters.iter().enumerate().rev().fold(
                step,
                |inner, (at, adapter)| {
                    adapter.wrap(at, same[0].chain.cursor.as_ref(), &mut scan.begin, inner)
                },
            );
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

fn projection(expr: &Expr) -> Option<&syn::ExprMethodCall> {
    match expr {
        Expr::Cast(c) => projection(&c.expr),
        Expr::Paren(p) => projection(&p.expr),
        Expr::MethodCall(call)
            if call.args.is_empty()
                && call.turbofish.is_none()
                && matches!(&*call.receiver,Expr::Path(path) if path.path.is_ident("__query_entry")) =>
        {
            Some(call)
        }
        _ => None,
    }
}

fn substitute(expr: &mut Expr, name: &Ident) {
    match expr {
        Expr::Cast(c) => substitute(&mut c.expr, name),
        Expr::Paren(p) => substitute(&mut p.expr, name),
        _ => *expr = syn::parse_quote!(#name),
    }
}

fn shared_values(queries: &mut [Query]) -> TokenStream {
    let mut bindings = TokenStream::new();
    let mut columns = std::collections::BTreeMap::<Ident, Vec<usize>>::new();
    for (index, query) in queries.iter().enumerate() {
        if matches!(
            query.chain.reduction,
            Reduction::Minimum | Reduction::Maximum | Reduction::Sum | Reduction::WideSum
        ) && query.chain.grouping.is_none()
            && let Some(call) = query.chain.value.as_ref().and_then(projection)
        {
            columns.entry(call.method.clone()).or_default().push(index);
        }
    }
    for (field, uses) in columns.into_iter().filter(|(_, slots)| slots.len() > 1) {
        let name = quote::format_ident!("__read_{}_{}", queries[uses[0]].result, field);
        bindings.extend(quote!(let #name = __query_entry.#field();));
        for at in uses {
            substitute(
                queries[at].chain.value.as_mut().expect("projected field"),
                &name,
            );
        }
    }
    bindings
}
