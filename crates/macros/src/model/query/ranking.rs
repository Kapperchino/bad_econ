use super::{Input, Query, Reduction, Source, Sources, chain::Ranking};
use crate::columns::type_name;
use syn::{BinOp, Expr, Ident, Lit, parse_quote};

struct Rows<'a> {
    table: &'a Ident,
    model: &'a super::Model,
}

impl<'a> Rows<'a> {
    fn of(sources: &'a Sources<'_>, query: &Query) -> Option<Self> {
        let chain = &query.chain;
        let Source::Rows(list) = &chain.source else {
            None?
        };
        let table = sources.population(list)?.entity();
        (table != sources.owner
            && chain.candidates.is_none()
            && chain.adapters.is_empty()
            && chain.grouping.is_none()
            && chain.cursor.is_none()
            && chain.before_join.is_empty()
            && chain.ordered.is_empty())
        .then_some(Self {
            table,
            model: sources.model,
        })
    }

    fn field(&self, expr: &Expr, ty: &str) -> Option<Ident> {
        let mut expr = expr;
        while let Expr::Group(group) = expr {
            expr = &group.expr;
        }
        let Expr::MethodCall(call) = expr else { None? };
        let field = self
            .model
            .analysis_types
            .column_type(self.table, &call.method)?;
        (call.args.is_empty()
            && call.turbofish.is_none()
            && type_name(field) == ty
            && matches!(&*call.receiver,Expr::Path(path) if path.path.is_ident("__query_entry")))
        .then(|| call.method.clone())
    }

    fn gate(&self, expr: &Expr) -> Option<Ident> {
        match expr {
            Expr::Binary(test)
                if matches!(test.op, BinOp::Gt(_) | BinOp::Ne(_))
                    && literal(&test.right) == Some(0) =>
            {
                self.field(&test.left, "u32")
            }
            _ => self.field(expr, "bool"),
        }
    }

    fn score(&self, expr: &Expr) -> Option<Score> {
        match expr {
            Expr::Paren(p) => self.score(&p.expr),
            Expr::Group(g) => self.score(&g.expr),
            Expr::Binary(b) => {
                let a = self.score(&b.left)?;
                let c = self.score(&b.right)?;
                let maximum = match b.op {
                    BinOp::BitAnd(_) => a.maximum.min(c.maximum),
                    BinOp::BitOr(_) | BinOp::BitXor(_) => u32::MAX,
                    BinOp::Add(_) => a.maximum.saturating_add(c.maximum),
                    BinOp::Mul(_) => a.maximum.saturating_mul(c.maximum),
                    _ => None?,
                };
                Some(Score {
                    maximum,
                    cost: a.cost + c.cost + 1,
                })
            }
            _ if let Some(maximum) = literal(expr) => Some(Score { maximum, cost: 0 }),
            _ => self.field(expr, "u32").map(|_| Score {
                maximum: u32::MAX,
                cost: 1,
            }),
        }
    }
}

struct Score {
    maximum: u32,
    cost: usize,
}

fn literal(expr: &Expr) -> Option<u32> {
    let Expr::Lit(l) = expr else { None? };
    let Lit::Int(n) = &l.lit else { None? };
    matches!(n.suffix(), "" | "u32").then_some(())?;
    n.base10_parse().ok()
}

pub(super) fn index(sources: &Sources<'_>, query: &Query) -> Option<Input> {
    let rows = Rows::of(sources, query)?;
    let chain = &query.chain;
    let column = rows.field(chain.value.as_ref()?, "u32")?;
    let gate = match &chain.filters[..] {
        [] => None,
        [filter] => Some(rows.gate(filter)?),
        _ => None?,
    };
    let (order, limit) = match &chain.reduction {
        Reduction::Minimum => (parse_quote!(Lowest), 1),
        Reduction::Maximum => (parse_quote!(Highest), 1),
        Reduction::Ranked { order, limit } => {
            let size = crate::model::ir::execution::constant(limit)?;
            (1..=8).contains(&size).then_some(())?;
            match order {
                Ranking::Bottom => (parse_quote!(Lowest), size),
                Ranking::Top => (parse_quote!(Highest), size),
                Ranking::Sorted => None?,
            }
        }
        _ => None?,
    };
    Some(Input::Ranked {
        entity: rows.table.clone(),
        column,
        gate,
        order,
        limit,
    })
}

fn compatible(a: &Input, b: &Input) -> bool {
    matches!((a,b), (
        Input::Ranked { entity, column, gate, order, .. },
        Input::Ranked { entity: table, column: key, gate: condition, order: direction, .. }
    ) if entity==table && column==key && gate==condition && order==direction)
}

pub(super) fn reserve(
    steps: &[super::Step],
    sources: &mut Sources<'_>,
    inputs: &mut std::collections::BTreeSet<Input>,
) -> Option<super::Plan> {
    struct Request {
        input: Input,
        shared: Vec<Ident>,
    }
    let mut ranks = Vec::<Request>::new();
    let mut only_rankings = true;
    for step in steps {
        if let super::Step::Query { query, .. } = step {
            match index(sources, query) {
                Some(ref input)
                    if let Some(prior) = ranks.iter_mut().find(|r| compatible(&r.input, input))
                        && let Input::Ranked { limit: old, .. } = &mut prior.input
                        && let Input::Ranked { limit, .. } = input =>
                {
                    *old = (*old).max(*limit);
                    prior.shared.push(query.result.clone());
                }
                Some(input) => ranks.push(Request {
                    input,
                    shared: Vec::new(),
                }),
                None => only_rankings = false,
            }
        }
    }
    let assigned = !ranks.is_empty()
        && ranks.into_iter().all(|rank| {
            let bound = binding(inputs, rank.input).is_some();
            if bound {
                sources.spaces.decisions.extend(
                    rank.shared
                        .iter()
                        .map(|name| format!("shared ranking index for {name}")),
                );
            }
            bound
        });
    (assigned && only_rankings).then_some(super::Plan::Serial)
}

struct Selection {
    name: Ident,
    limit: u32,
    eligibility: Option<Ident>,
}

pub(super) fn lookup(
    queries: &[Query],
    sources: &mut Sources<'_>,
    inputs: &mut std::collections::BTreeSet<Input>,
) -> Option<syn::Stmt> {
    let [query] = queries else { None? };
    let input = index(sources, query)?;
    let Selection {
        name,
        limit,
        eligibility,
    } = binding(inputs, input)?;
    let result = &query.result;
    if eligibility
        .as_ref()
        .is_some_and(|gate| sources.model.contributions.produced(gate))
    {
        sources
            .spaces
            .decisions
            .push(format!("incremental eligibility for {result}"));
    }
    sources.spaces.decisions.push(format!(
        "incremental ranking for {result} via direct index read"
    ));
    let count = limit as usize;
    Some(match query.chain.reduction {
        Reduction::Ranked { .. } => parse_quote!(let #result = #name.prefix(comptime!(#count));),
        _ => parse_quote!(let #result = #name.winner();),
    })
}

fn binding(inputs: &mut std::collections::BTreeSet<Input>, candidate: Input) -> Option<Selection> {
    let Input::Ranked { limit, gate, .. } = &candidate else {
        None?
    };
    let ranked = inputs
        .iter()
        .filter(|input| matches!(input, Input::Ranked { .. }));
    let shared = ranked.clone().find(|input| {
        compatible(input, &candidate) && matches!(input,Input::Ranked{limit:k,..} if limit<=k)
    });
    let limit = *limit;
    let eligibility = gate.clone();
    let name = match shared {
        Some(input) => Some(input.binding()),
        None if ranked.count() < 3 => {
            let binding = candidate.binding();
            inputs.insert(candidate);
            Some(binding)
        }
        _ => None,
    }?;
    Some(Selection {
        name,
        limit,
        eligibility,
    })
}

pub(super) fn bound(sources: &Sources<'_>, query: &Query) -> Option<Reduction> {
    let rows = Rows::of(sources, query)?;
    let Expr::Binary(b) = query.chain.value.as_ref()? else {
        None?
    };
    let left = rows.score(&b.left)?;
    let right = rows.score(&b.right)?;
    let cheaper = match left.cost.cmp(&right.cost) {
        std::cmp::Ordering::Less if right.cost >= 4 => b.left.clone(),
        std::cmp::Ordering::Greater if left.cost >= 4 => b.right.clone(),
        _ => None?,
    };
    let cheaper = match *cheaper {
        Expr::Paren(p) => p.expr,
        _ => cheaper,
    };
    match (&query.chain.reduction, &b.op) {
        (Reduction::Minimum, BinOp::BitOr(_)) => Some(Reduction::BoundedMinimum(cheaper)),
        (Reduction::Minimum, BinOp::Add(_))
            if left.maximum.checked_add(right.maximum).is_some() =>
        {
            Some(Reduction::BoundedMinimum(cheaper))
        }
        (Reduction::Maximum, BinOp::BitAnd(_)) => Some(Reduction::BoundedMaximum(cheaper)),
        _ => None,
    }
}
