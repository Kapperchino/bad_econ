use super::{
    Query,
    chain::{Reduction, Source},
};
use std::collections::BTreeSet;
use syn::{Expr, Ident, Lit, Stmt};

pub(in crate::model) fn constant(expr: &Expr) -> Option<u32> {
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

pub(in crate::model) fn bound(source: &Source) -> Option<u32> {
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

#[derive(Clone, Copy, PartialOrd, Ord, PartialEq, Eq)]
pub(in crate::model) enum Execution {
    Serial,
    Search,
    Whole,
}

pub(in crate::model) struct Thresholds {
    pub serial_through: u32,
    pub workgroup_from: u32,
}

impl Execution {
    const WHOLE_WORK: u32 = 8192;

    pub fn thresholds(query: &Query, sparse: &BTreeSet<Ident>) -> Thresholds {
        let first = |target| {
            let mut lower = 0;
            let mut upper = Self::WHOLE_WORK;
            while lower < upper {
                let middle = lower + (upper - lower) / 2;
                match Self::for_size(query, sparse, Some(middle)) < target {
                    true => lower = middle + 1,
                    false => upper = middle,
                }
            }
            lower
        };
        Thresholds {
            serial_through: first(Self::Search).saturating_sub(1),
            workgroup_from: first(Self::Whole),
        }
    }

    pub fn estimate(query: &Query, sparse: &BTreeSet<Ident>) -> Self {
        Self::for_size(query, sparse, bound(&query.chain.source))
    }

    fn for_size(query: &Query, sparse: &BTreeSet<Ident>, size: Option<u32>) -> Self {
        match (&query.chain.reduction, &query.chain.source, size) {
            _ if query.chain.pulls() => Self::Serial,
            (reduction, _, _) if reduction.serial() => Self::Serial,
            (_, Source::Rows(list), _) if sparse.contains(list) => Self::Whole,
            (_, _, None) => Self::Search,
            (_, _, Some(rows)) => {
                let mut remaining = u128::from(rows);
                let read = match query.chain.source {
                    Source::Join { .. } => 8,
                    Source::Zip { .. } => 2,
                    _ => 1,
                };
                let mut work = remaining * read;
                for filter in &query.filters {
                    work += remaining * filter.cost;
                    remaining = remaining.div_ceil(filter.divisor);
                }
                let reduction_cost = match &query.chain.reduction {
                    Reduction::Ranked { limit, .. } => u128::from(constant(limit).unwrap_or(1)),
                    _ => 1,
                };
                work += remaining * (reduction_cost + query.body_cost as u128);
                match (rows, work) {
                    (0..=4, _) | (_, 0..=32) => Self::Serial,
                    (512.., amount) if amount >= u128::from(Self::WHOLE_WORK) => Self::Whole,
                    _ => Self::Search,
                }
            }
        }
    }
}
