use super::{Column, Schema, member, population, slice};
use crate::model::ir::{Pipeline, Relation};
use std::collections::BTreeMap;
use syn::{
    BinOp, Expr, ExprMethodCall, FnArg, Ident, ImplItemFn, Pat, parse_quote,
    visit_mut::{self, VisitMut},
};

struct Relationships<'a> {
    schema: &'a Schema,
    owner: &'a Ident,
    populations: BTreeMap<Ident, Ident>,
}

pub(super) fn infer(schema: &Schema, owner: &Ident, method: &mut ImplItemFn) {
    let populations = method
        .sig
        .inputs
        .iter()
        .filter_map(|input| {
            let table = population::name(slice(input)?).ok()?;
            let FnArg::Typed(param) = input else { None? };
            let Pat::Ident(name) = &*param.pat else { None? };
            Some((name.ident.clone(), table))
        })
        .collect::<BTreeMap<_, _>>();
    if !populations.is_empty() {
        Relationships {
            schema,
            owner,
            populations,
        }
        .visit_block_mut(&mut method.block);
    }
}

fn clauses<'a>(expr: &'a Expr, terms: &mut Vec<&'a Expr>) {
    match expr {
        Expr::Paren(group) => clauses(&group.expr, terms),
        Expr::Binary(and) if matches!(and.op, BinOp::And(_)) => {
            clauses(&and.left, terms);
            clauses(&and.right, terms);
        }
        term => terms.push(term),
    }
}

struct Filter<'a> {
    row: &'a Ident,
    body: &'a Expr,
}

impl<'a> Filter<'a> {
    fn read(call: &'a ExprMethodCall) -> Option<Self> {
        (call.method == "filter"
            && call.args.len() == 1
            && call.attrs.is_empty()
            && call.turbofish.is_none())
        .then_some(())?;
        let Expr::Closure(guard) = call.args.first()? else {
            None?
        };
        (guard.inputs.len() == 1 && guard.attrs.is_empty()).then_some(())?;
        let Pat::Ident(row) = guard.inputs.first()? else {
            None?
        };
        (row.mutability.is_none() && row.by_ref.is_none() && row.subpat.is_none()).then_some(())?;
        Some(Self {
            row: &row.ident,
            body: &guard.body,
        })
    }
}

impl Relationships<'_> {
    fn index(&self, expr: &Expr) -> Option<Expr> {
        let Expr::MethodCall(call) = expr else { None? };
        let Filter { row, body } = Filter::read(call)?;
        let mut terms = Vec::new();
        clauses(body, &mut terms);
        let at = terms
            .iter()
            .position(|term| Relation::key(term).is_some())?;
        let link = member(Relation::key(terms.remove(at))?, row)?;
        let source = Pipeline::read(&call.receiver);
        let Expr::MethodCall(iter) = source.root else {
            None?
        };
        (iter.method == "iter" && iter.args.is_empty()).then_some(())?;
        let Expr::Path(source_list) = &*iter.receiver else {
            None?
        };
        let list = source_list.path.get_ident()?;
        let table = self.populations.get(list)?;
        (self.schema.links.get(&Column::new(table, &link)) == Some(self.owner)).then_some(())?;
        let local = |row, value| super::contributions::local(self.schema, table, row, value);
        terms[..at].iter().try_for_each(|term| local(row, term))?;
        let mut related: Expr = parse_quote!(#list.related(|#row| #row.#link));
        for prior in source.calls.into_iter().rev() {
            let filter = Filter::read(prior)?;
            local(filter.row, filter.body)?;
            let guard = &prior.args;
            related = parse_quote!(#related.filter(#guard));
        }
        let predicate = terms
            .into_iter()
            .cloned()
            .reduce(|a, b| parse_quote!((#a) && (#b)));
        Some(match predicate {
            Some(predicate) => parse_quote!(#related.filter(|#row| #predicate)),
            None => related,
        })
    }
}

impl VisitMut for Relationships<'_> {
    fn visit_pat_ident_mut(&mut self, pat: &mut syn::PatIdent) {
        self.populations.remove(&pat.ident);
        visit_mut::visit_pat_ident_mut(self, pat);
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match self.index(expr) {
            Some(indexed) => *expr = indexed,
            None => visit_mut::visit_expr_mut(self, expr),
        }
    }
}
