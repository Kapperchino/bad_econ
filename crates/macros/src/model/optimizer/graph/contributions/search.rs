use super::{
    Column, ColumnRule, Contributions, Formula, Scalar, Schema, binding, member, population, slice,
};
use crate::model::ir::{Pipeline, execution};
use std::collections::{BTreeMap, BTreeSet};
use syn::{Expr, ExprMethodCall, FnArg, Ident, ImplItemFn, Item, Stmt, parse_quote};

#[derive(Clone)]
struct Candidates {
    table: Ident,
    list: Ident,
    condition: Option<Expr>,
}

#[derive(Default)]
struct Sources {
    populations: BTreeMap<Ident, Ident>,
    deferred: BTreeMap<Ident, Candidates>,
}

impl Sources {
    fn candidates(&self, schema: &Schema, expr: &Expr) -> Option<Candidates> {
        let pipeline = Pipeline::read(expr);
        let mut rows = match pipeline.root {
            Expr::MethodCall(iter)
                if iter.method == "iter"
                    && iter.args.is_empty()
                    && let Expr::Path(path) = &*iter.receiver =>
            {
                let list = path.path.get_ident()?;
                Candidates {
                    list: list.clone(),
                    table: self.populations.get(list)?.clone(),
                    condition: None,
                }
            }
            Expr::Path(path) => self.deferred.get(path.path.get_ident()?)?.clone(),
            _ => None?,
        };
        if !pipeline.calls.is_empty() {
            rows.condition = Some(
                super::predicate(schema, &rows.table, &pipeline.calls, rows.condition)?.expression,
            );
        }
        Some(rows)
    }

    fn bind(&mut self, local: &syn::Local, value: Option<Candidates>) {
        match binding(&local.pat) {
            Some(name) => {
                self.populations.remove(name);
                self.deferred
                    .retain(|id, rows| id != name && rows.list != *name);
                if let Some(rows) = value
                    && rows.list != *name
                {
                    self.deferred.insert(name.clone(), rows);
                }
            }
            None => *self = Self::default(),
        }
    }
}

struct Search {
    table: Ident,
    list: Ident,
    condition: ColumnRule,
    score: ColumnRule,
}

impl Search {
    fn read(schema: &Schema, inputs: &Sources, terminal: &ExprMethodCall) -> Option<Self> {
        let source = match terminal.method.to_string().as_str() {
            "min_by" | "max_by" | "min_by_key" | "max_by_key" if terminal.args.len() == 1 => {
                terminal
            }
            "top_k_by" | "bottom_k_by"
                if terminal.args.len() == 2
                    && (1..=8).contains(&execution::constant(&terminal.args[1])?) =>
            {
                terminal
            }
            "min" | "max"
                if terminal.args.is_empty()
                    && let Expr::MethodCall(map) = &*terminal.receiver
                    && map.method == "map"
                    && map.args.len() == 1 =>
            {
                map
            }
            _ => None?,
        };
        let Candidates {
            table,
            list,
            condition,
        } = inputs.candidates(schema, &source.receiver)?;
        let condition = ColumnRule {
            ty: parse_quote!(bool),
            expression: condition?,
            join: None,
        };
        let Expr::Closure(key) = source.args.first()? else {
            None?
        };
        (key.inputs.len() == 1 && key.attrs.is_empty()).then_some(())?;
        let row = binding(key.inputs.first()?)?;
        let expression = Formula {
            schema,
            source: &table,
            row,
            other: None,
        }
        .lower(&key.body)?;
        if let Some(field) = member(&key.body, row) {
            (schema.scalar(&Column::new(&table, &field))? == Scalar::declared(&parse_quote!(u32)))
                .then_some(())?;
            (source.method == "map" || !direct(schema, &table, &condition.expression))
                .then_some(())?;
        }
        Some(Self {
            table,
            list,
            condition,
            score: ColumnRule {
                ty: parse_quote!(u32),
                expression,
                join: None,
            },
        })
    }
}

fn direct(schema: &Schema, table: &Ident, expr: &Expr) -> bool {
    let row = quote::format_ident!("self");
    match expr {
        Expr::Binary(b) if matches!(b.op, syn::BinOp::Ne(_) | syn::BinOp::Gt(_)) => {
            execution::constant(&b.right) == Some(0)
                && member(&b.left, &row).and_then(|name| schema.scalar(&Column::new(table, &name)))
                    == Some(Scalar::declared(&parse_quote!(u32)))
        }
        _ => member(expr, &row).is_some(),
    }
}

pub(super) fn apply(
    schema: &Schema,
    owner: &Ident,
    method: &mut ImplItemFn,
    shared: &mut Contributions,
    reserved: &mut BTreeSet<Ident>,
    stages: &mut Vec<Item>,
) {
    let populations = method
        .sig
        .inputs
        .iter()
        .filter_map(|arg| {
            let FnArg::Typed(param) = arg else { None? };
            let table = population::name(slice(arg)?).ok()?;
            (&table != owner).then_some((binding(&param.pat)?.clone(), table))
        })
        .collect::<BTreeMap<_, _>>();
    let mut inputs = Sources {
        populations,
        ..Sources::default()
    };
    for stmt in &mut method.block.stmts {
        if let Stmt::Local(local) = stmt {
            let deferred = local
                .init
                .as_ref()
                .and_then(|init| inputs.candidates(schema, &init.expr));
            if let Some(init) = &mut local.init
                && init.diverge.is_none()
                && let Expr::MethodCall(terminal) = &mut *init.expr
                && let Some(search) = Search::read(schema, &inputs, terminal)
            {
                let Search {
                    table,
                    list,
                    condition,
                    score,
                } = search;
                let gate = shared.compute(&table, condition, reserved, stages);
                let score = shared.compute(&table, score, reserved, stages);
                terminal.receiver = parse_quote!(#list.iter().filter(|row|row.#gate));
                if terminal.args.is_empty() {
                    terminal.method = quote::format_ident!("{}_by_key", terminal.method);
                    terminal.args.push(parse_quote!(|row| row.#score));
                } else {
                    terminal.args[0] = parse_quote!(|row| row.#score);
                }
            }
            inputs.bind(local, deferred);
        }
    }
}
