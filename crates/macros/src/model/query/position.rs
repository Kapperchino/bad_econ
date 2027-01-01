use super::{Adapter, Delegation, Input, Query, Reduction, Source, Sources, Step, type_name};
use proc_macro2::TokenStream;
use quote::quote;
use std::collections::BTreeSet;
use syn::{Expr, Stmt, parse_quote};

enum Lookup {
    Count,
    First,
    Last,
}

impl Lookup {
    fn of(query: &Query, sources: &Sources<'_>) -> Option<Self> {
        let chain = &query.chain;
        let indexed = match &chain.source {
            Source::Rows(list) => !sources.sparse.contains(list),
            Source::Range { .. } | Source::Related { .. } | Source::Sorted { .. } => true,
            _ => false,
        };
        (indexed
            && chain.cursor.is_none()
            && chain.candidates.is_none()
            && chain.grouping.is_none()
            && chain.before_join.is_empty()
            && chain.ordered.is_empty()
            && chain.filters.is_empty())
        .then_some(())?;
        match (&chain.reduction, &chain.value) {
            (Reduction::Count, None) => Some(Self::Count),
            (Reduction::Last, None) => Some(Self::Last),
            (Reduction::Find, Some(Expr::Lit(literal))) if matches!(&literal.lit, syn::Lit::Bool(flag) if flag.value) => {
                Some(Self::First)
            }
            _ => None,
        }
    }

    fn unordered(&self, source: &Source, sources: &Sources<'_>) -> Option<Source> {
        let (Self::Count, Source::Sorted { list, column, tie }) = (self, source) else {
            None?
        };
        let table = sources.population(list)?.entity();
        let sortable = |key| {
            sources
                .model
                .analysis_types
                .column_type(table, key)
                .is_some_and(|ty| matches!(type_name(ty).as_str(), "u32" | "i32" | "u64"))
        };
        (sortable(column) && tie.as_ref().is_none_or(sortable)).then(|| Source::Rows(list.clone()))
    }
}

fn bound(adapter: &Adapter) -> Option<TokenStream> {
    match adapter {
        Adapter::Skip(n) => Some(quote! {
            let __skip: u32 = #n;
            let __start = __start + min(__skip, __end - __start);
        }),
        Adapter::Take(n) => Some(quote! {
            let __take: u32 = #n;
            let __end = __start + min(__take, __end - __start);
        }),
        _ => None,
    }
}

pub(super) fn simplify(
    steps: &mut [Step],
    sources: &mut Sources<'_>,
    inputs: &mut BTreeSet<Input>,
) {
    for step in steps {
        if let Step::Query {
            query,
            delegation: Delegation::None,
            ..
        } = step
            && let Some(stmt) = lookup(query, sources, inputs)
        {
            *step = Step::statement(stmt);
        }
    }
}

pub(super) fn lookup(
    query: &Query,
    sources: &mut Sources<'_>,
    inputs: &mut BTreeSet<Input>,
) -> Option<Stmt> {
    let lookup = Lookup::of(query, sources)?;
    let bounds = query
        .chain
        .adapters
        .iter()
        .map(bound)
        .collect::<Option<TokenStream>>()?;
    let result = &query.result;
    let unordered = lookup.unordered(&query.chain.source, sources);
    let source = unordered.as_ref().unwrap_or(&query.chain.source);
    let read = sources.read(source, inputs, "position");
    let setup = read.setup;
    let count = read.count;
    let index = read.index;
    let value = match lookup {
        Lookup::Count => quote!(__end - __start),
        position => {
            let at = match position {
                Lookup::Last => quote!(__end - 1u32),
                _ => quote!(__start),
            };
            quote!({
                let __index = if __start < __end {
                    let __query_pos = #at;
                    #index
                } else {
                    const { u32::MAX }
                };
                ::bad_econ_core::model::query::Match { index: __index, key: __index }
            })
        }
    };
    sources
        .spaces
        .decisions
        .push(format!("direct lookup for {result}"));
    Some(parse_quote!(let #result = {
        #setup
        let __start = 0u32;
        let __end = #count;
        #bounds
        #value
    };))
}
