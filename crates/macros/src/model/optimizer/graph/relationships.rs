use super::{Column, Scalar, Schema, member, population, slice};
use std::collections::BTreeMap;
use syn::{
    BinOp, Expr, FnArg, Ident, ImplItemFn, Pat, parse_quote,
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

fn equality(expr: &Expr, row: &Ident) -> Option<Ident> {
    let Expr::Binary(eq) = expr else { None? };
    matches!(eq.op, BinOp::Eq(_)).then_some(())?;
    let owner: Expr = parse_quote!(self.index());
    let candidate = match (&*eq.left, &*eq.right) {
        (key, index) | (index, key) if *index == owner => key,
        _ => None?,
    };
    let Expr::MethodCall(call) = candidate else {
        None?
    };
    (call.method == "row" && call.args.is_empty()).then_some(())?;
    member(&call.receiver, row)
}

impl Relationships<'_> {
    fn index(&self, expr: &Expr) -> Option<Expr> {
        let Expr::MethodCall(filter) = expr else {
            None?
        };
        (filter.method == "filter" && filter.args.len() == 1 && filter.attrs.is_empty())
            .then_some(())?;
        let Expr::MethodCall(iter) = &*filter.receiver else {
            None?
        };
        (iter.method == "iter" && iter.args.is_empty()).then_some(())?;
        let Expr::Path(source) = &*iter.receiver else {
            None?
        };
        let list = source.path.get_ident()?;
        let table = self.populations.get(list)?;
        let Expr::Closure(guard) = filter.args.first()? else {
            None?
        };
        (guard.inputs.len() == 1 && guard.attrs.is_empty()).then_some(())?;
        let Pat::Ident(row) = guard.inputs.first()? else {
            None?
        };
        let row = &row.ident;
        let (link, flag) = match &*guard.body {
            Expr::Binary(and) if matches!(and.op, BinOp::And(_)) => {
                let terms = [(&and.left, &and.right), (&and.right, &and.left)];
                terms.into_iter().find_map(|(eq, gate)| {
                    let field = member(gate, row)?;
                    (self.schema.scalar(&Column::new(table, &field)) == Some(Scalar::Bool))
                        .then_some(())?;
                    Some((equality(eq, row)?, Some(field)))
                })?
            }
            value => (equality(value, row)?, None),
        };
        (self.schema.links.get(&Column::new(table, &link)) == Some(self.owner)).then_some(())?;
        Some(match flag {
            Some(flag) => parse_quote!(#list.related(|#row| #row.#link).filter(|#row| #row.#flag)),
            None => parse_quote!(#list.related(|#row| #row.#link)),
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
