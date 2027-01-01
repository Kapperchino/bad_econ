use super::{Fold, Input, Query, Reduction};
use proc_macro2::TokenStream;
use quote::quote;
use std::collections::BTreeSet;
use syn::{Expr, Ident, Result};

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
        sources: &mut super::Sources<'_>,
        sample: Option<&Expr>,
    ) -> Result<Self> {
        let mut scan = Self {
            before_join: queries[0].chain.before_join.clone(),
            ..Self::default()
        };
        for group in queries.chunk_by_mut(|a, b| {
            a.chain.filters == b.chain.filters
                && a.chain.adapters.first() == b.chain.adapters.first()
        }) {
            let first = &group[0].chain;
            let shared = match first.adapters.first() {
                Some(super::Adapter::Map(expr))
                    if first.filters.is_empty()
                        && group
                            .iter()
                            .any(|query| query.chain.adapters != first.adapters)
                        && let Some(name) = super::packing::reusable(expr, sources) =>
                {
                    sources
                        .spaces
                        .decisions
                        .push(format!("shared {name} across {} reductions", group.len()));
                    Some(expr.clone())
                }
                _ => None,
            };
            let mut updates = TokenStream::new();
            for same in group.chunk_by_mut(|a, b| a.chain.adapters == b.chain.adapters) {
                updates.extend(scan.step(
                    same,
                    inputs,
                    sources,
                    sample,
                    usize::from(shared.is_some()),
                )?);
            }
            scan.update.extend(match shared {
                Some(value) => quote!({ let __query_entry = #value; #updates }),
                None => updates,
            });
        }
        Ok(scan)
    }

    fn step(
        &mut self,
        same: &mut [Query],
        inputs: &mut BTreeSet<Input>,
        sources: &super::Sources<'_>,
        sample: Option<&Expr>,
        skip: usize,
    ) -> Result<TokenStream> {
        let mut step = shared_values(same);
        for query in same.iter() {
            if let Some(cursor) = &query.chain.cursor {
                let cursor = &cursor.position;
                if query.chain.nested_cursor() {
                    self.resume = Some(quote::format_ident!("{cursor}_inner"));
                }
                self.begin.extend(quote!(__query_pos = #cursor;));
                self.finish.extend(quote!(#cursor = __query_pos;));
            }
            if query
                .chain
                .adapters
                .iter()
                .any(|a| matches!(a, super::Adapter::Window { .. }))
            {
                inputs.insert(Input::QueryFaults);
            }
            let fold = Fold::compile(&query.chain, &query.result, inputs, sources)?;
            self.begin.extend(fold.begin);
            step.extend(fold.update);
            self.finish.extend(fold.finish);
        }
        if let Some(count) = sample
            && same[0].chain.filtered()
        {
            let kept = quote::format_ident!("__kept_{}", same[0].result);
            inputs.insert(Input::Selectivity);
            self.begin.extend(quote!(let mut #kept = 0u32;));
            step.extend(quote!(#kept += 1;));
            self.finish
                .extend(quote!(__selectivity.report(&__query_group, #count, #kept);));
        }
        let step = same[0]
            .chain
            .adapters
            .iter()
            .enumerate()
            .skip(skip)
            .rev()
            .fold(step, |inner, (at, adapter)| {
                super::lazy::wrap(
                    adapter,
                    at,
                    same[0].chain.cursor.as_ref(),
                    &mut self.begin,
                    inner,
                )
            });
        let update = same[0]
            .chain
            .filters
            .iter()
            .rev()
            .fold(step, |inner, condition| quote!(if #condition { #inner }));
        Ok(update)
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
