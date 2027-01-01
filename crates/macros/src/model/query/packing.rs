use super::{Query, Reduction, Source, Sources, Step};
use crate::model::ir::{Adapter, Delegation, Effect, Symbols};
use syn::{Expr, Ident, Pat, Stmt};

pub(super) fn safe(expr: &Expr, source: Option<&Ident>, sources: &Sources<'_>) -> bool {
    let pure = |expr| safe(expr, source, sources);
    match expr {
        Expr::Lit(_) | Expr::Path(_) => true,
        Expr::Paren(p) => pure(&p.expr),
        Expr::Group(g) => pure(&g.expr),
        Expr::Cast(c) => pure(&c.expr),
        Expr::Unary(u) if !matches!(u.op, syn::UnOp::Deref(_)) => pure(&u.expr),
        Expr::Binary(b)
            if !matches!(
                b.op,
                syn::BinOp::Div(_) | syn::BinOp::Rem(_) | syn::BinOp::Shl(_) | syn::BinOp::Shr(_)
            ) && !super::assignment(&b.op) =>
        {
            pure(&b.left) && pure(&b.right)
        }
        Expr::MethodCall(call)
            if call.args.is_empty()
                && call.turbofish.is_none()
                && matches!(&*call.receiver, Expr::Path(p) if p.path.is_ident("__query_entry")) =>
        {
            source.is_some_and(|table| sources.model.analysis_types.column(table, &call.method))
        }
        _ => false,
    }
}

pub(super) fn reusable(weight: &Expr, sources: &Sources<'_>) -> Option<Ident> {
    let Expr::Call(call) = weight else { None? };
    let Expr::Path(path) = &*call.func else { None? };
    let helper = sources
        .model
        .analysis_types
        .function(path, call.args.len())?;
    (helper.effect <= Effect::Checked
        && helper.columns.is_empty()
        && call.args.iter().all(|arg| safe(arg, None, sources)))
    .then_some(path.path.segments.last()?.ident.clone())
}

fn plain(query: &Query, sources: &Sources<'_>) -> bool {
    let table = match &query.chain.source {
        Source::Rows(list) | Source::Related { list, .. } => {
            sources.population(list).map(|p| p.entity())
        }
        _ => None,
    };
    let simple = |e| safe(e, table, sources);
    let chain = &query.chain;
    let eligible = match &chain.source {
        Source::Range { first, past } => simple(first) && simple(past),
        _ => table.is_some(),
    };
    eligible
        && query.independent()
        && !chain.pulls()
        && chain.grouping.is_none()
        && chain.ordered.is_empty()
        && chain.candidates.is_none()
        && chain.before_join.is_empty()
        && matches!(
            chain.reduction,
            Reduction::Sum
                | Reduction::WideSum
                | Reduction::Count
                | Reduction::Minimum
                | Reduction::Maximum
        )
        && chain.filters.iter().all(simple)
        && chain
            .adapters
            .iter()
            .all(|a| matches!(a,Adapter::Filter(e)|Adapter::Map(e) if simple(e)))
        && chain.value.as_ref().is_none_or(simple)
}

fn crosses(query: &Query, step: &Step, sources: &Sources<'_>) -> bool {
    match step {
        Step::Statement {
            source,
            delegation: Delegation::None,
        } if let Stmt::Local(local) = &**source
            && local.attrs.is_empty()
            && let Pat::Ident(pat) = &local.pat
            && pat.by_ref.is_none()
            && pat.mutability.is_none()
            && pat.subpat.is_none()
            && let Some(init) = &local.init
            && init.diverge.is_none() =>
        {
            let symbols = Symbols::default();
            let rhs = symbols.lower(&init.expr);
            let mut conflict = false;
            rhs.walk(&mut |value| {
                conflict |=
                    matches!(value.op,crate::model::ir::Op::Name(name) if *name==query.result)
            });
            rhs.effect == Effect::Pure
                && safe(&init.expr, None, sources)
                && !conflict
                && pat.ident != query.result
                && !query.depends_on(&pat.ident)
        }
        Step::Query {
            query: prior,
            delegation: Delegation::None,
            ..
        } => {
            plain(prior, sources)
                && !query.depends_on(&prior.result)
                && !prior.depends_on(&query.result)
                && prior.result != query.result
                && (matches!(prior.chain.reduction, Reduction::Count)
                    || matches!(query.chain.reduction, Reduction::Count))
        }
        _ => false,
    }
}

pub(super) fn group(steps: &mut [Step], sources: &Sources<'_>) {
    for at in 1..steps.len() {
        let destination = match &steps[at] {
            Step::Query {
                query,
                delegation: Delegation::None,
                ..
            } if plain(query, sources) => {
                let previous = &steps[..at];
                let slot = previous.iter().rposition(|step| {
                    matches!(step,Step::Query{query:other,delegation:Delegation::None,..}
                    if query.compatible(std::slice::from_ref(other)) && plain(other,sources))
                });
                slot.map(|pos| pos + 1).filter(|&start| {
                    start < at
                        && previous[start..]
                            .iter()
                            .all(|step| crosses(query, step, sources))
                })
            }
            _ => None,
        };
        if let Some(start) = destination {
            steps[start..=at].rotate_right(1);
        }
    }
}

pub(super) fn small(queries: &[Query], sources: &Sources<'_>) -> Option<u32> {
    let source = &queries.first()?.chain.source;
    matches!(source, Source::Range { .. }).then_some(())?;
    let count = crate::model::ir::execution::bound(source)?;
    (count <= 4 && queries.iter().all(|query| plain(query, sources))).then_some(count)
}
