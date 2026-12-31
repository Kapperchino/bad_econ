use super::super::ir;
use super::{Chain, Reduction, Source, Sources};
use proc_macro2::TokenStream;
use quote::quote;
use syn::{Expr, Lit, Stmt};

fn constant(expr: &Expr) -> Option<u32> {
    match expr {
        Expr::Lit(literal) => match &literal.lit {
            Lit::Int(n) => n.base10_parse().ok(),
            _ => None,
        },
        Expr::Paren(paren) => constant(&paren.expr),
        Expr::Const(block) => match block.block.stmts.as_slice() {
            [Stmt::Expr(value, None)] => constant(value),
            _ => None,
        },
        _ => None,
    }
}

fn bound(source: &Source) -> Option<u32> {
    match source {
        Source::Range { first, past } => Some(constant(past)?.saturating_sub(constant(first)?)),
        Source::Concat { .. }
        | Source::Full { .. }
        | Source::Flat { .. }
        | Source::Sorted { .. }
        | Source::Matching { .. }
        | Source::Expand { .. } => None,
        Source::Join { left, .. } => bound(left),
        Source::Zip { left, right } => bound(left).into_iter().chain(bound(right)).min(),
        Source::Related { .. } | Source::Rows(_) => None,
    }
}

fn cost(expr: &Expr) -> u128 {
    ir::cost(expr) as u128
}

#[derive(PartialOrd, Ord, PartialEq, Eq)]
pub(super) enum Execution {
    Serial,
    Search,
    Whole,
}

impl Execution {
    pub fn estimate(query: &Chain, sources: &Sources<'_>) -> Self {
        Self::for_size(query, sources, bound(&query.source))
    }

    pub fn runtime(query: &Chain, sources: &Sources<'_>) -> Option<TokenStream> {
        let (name, owners) = match &query.source {
            Source::Rows(name) | Source::Sorted { list: name, .. } => (name, quote!(None)),
            Source::Related { list, .. } => {
                let owner = sources.owner;
                (
                    list,
                    quote!(Some(<#owner as ::bad_econ_core::table::TableName>::NAME)),
                )
            }
            _ => None?,
        };
        let entity = sources.population(name)?.entity();
        let serial = (4u32..=32)
            .rev()
            .find(|rows| Self::for_size(query, sources, Some(*rows)) == Self::Serial)?;
        let tuning = match query.reduction {
            Reduction::Count
            | Reduction::Any
            | Reduction::All
            | Reduction::Find
            | Reduction::Accumulate(_)
            | Reduction::Sum
            | Reduction::WideSum
            | Reduction::Minimum
            | Reduction::Maximum => match query.filtered() {
                true => quote!(Filtered),
                false => quote!(Measured),
            },
            _ => quote!(Population),
        };
        Some(quote!(bad_econ_compute::system::QueryWork {
            tuning: bad_econ_compute::system::QueryTuning::#tuning,
            source: <#entity as ::bad_econ_core::table::TableName>::NAME,
            owners: #owners,
            serial_through: #serial,
        }))
    }

    fn for_size(query: &Chain, sources: &Sources<'_>, size: Option<u32>) -> Self {
        match (&query.reduction, &query.source, size) {
            _ if query.pulls() => Self::Serial,
            (
                Reduction::Fold(_)
                | Reduction::Sequential
                | Reduction::Vector(_)
                | Reduction::Collect(_),
                _,
                _,
            ) => Self::Serial,
            (_, Source::Rows(list), _) if sources.sparse.contains(list) => Self::Whole,
            (_, _, None) => Self::Search,
            (_, _, Some(rows)) => {
                let mut remaining = u128::from(rows);
                let read = match query.source {
                    Source::Join { .. } => 8,
                    Source::Zip { .. } => 2,
                    _ => 1,
                };
                let mut work = remaining * read;
                for filter in &query.filters {
                    work += remaining * cost(filter);
                    let selectivity = match filter {
                        Expr::Lit(lit) if matches!(&lit.lit, Lit::Bool(value) if value.value) => 1,
                        Expr::Binary(test) if matches!(test.op, syn::BinOp::Eq(_)) => 4,
                        _ => 2,
                    };
                    remaining = remaining.div_ceil(selectivity);
                }
                work += remaining
                    * query
                        .adapters
                        .iter()
                        .map(|adapter| cost(adapter.expression()))
                        .sum::<u128>();
                let reduction_cost = match &query.reduction {
                    Reduction::Ranked { limit, .. } => u128::from(constant(limit).unwrap_or(1)),
                    _ => 1,
                };
                work += remaining * (reduction_cost + query.value.as_ref().map_or(0, cost));
                match (rows, work) {
                    (0..=4, _) | (_, 0..=32) => Self::Serial,
                    (512.., 8192..) => Self::Whole,
                    _ => Self::Search,
                }
            }
        }
    }
}
