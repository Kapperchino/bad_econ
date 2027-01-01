use super::{Pipeline, Scalar};
use crate::columns::type_name;
use syn::{Expr, ExprMethodCall, Ident, Member, Pat};

pub(in crate::model) struct Aggregate {
    pub list: Ident,
    pub link: Ident,
    pub predicate: Option<Ident>,
    pub value: Option<Ident>,
    pub result: Scalar,
}

pub(in crate::model) fn member(expr: &Expr, row: &Ident) -> Option<Ident> {
    match expr {
        Expr::Field(f)
            if let Member::Named(name) = &f.member
                && matches!(&*f.base,Expr::Path(p) if p.path.is_ident(row)) =>
        {
            Some(name.clone())
        }
        Expr::Paren(paren) => member(&paren.expr, row),
        _ => None,
    }
}

fn projection(call: &ExprMethodCall) -> Option<Ident> {
    (call.args.len() == 1).then_some(())?;
    let Expr::Closure(closure) = call.args.first()? else {
        None?
    };
    (closure.inputs.len() == 1).then_some(())?;
    let Pat::Ident(binding) = closure.inputs.first()? else {
        None?
    };
    let body = match &*closure.body {
        Expr::Cast(cast) if call.method == "map" && type_name(&cast.ty) == "u64" => &cast.expr,
        body => body,
    };
    member(body, &binding.ident)
}

pub(in crate::model) struct Relation {
    pub list: Ident,
    pub column: Ident,
}

impl Relation {
    pub fn key(expr: &Expr) -> Option<&Expr> {
        let Expr::Binary(eq) = expr else { None? };
        matches!(eq.op, syn::BinOp::Eq(_)).then_some(())?;
        let owner: Expr = syn::parse_quote!(self.index());
        let key = match (&*eq.left, &*eq.right) {
            (key, index) | (index, key) if *index == owner => key,
            _ => None?,
        };
        let Expr::MethodCall(call) = key else { None? };
        (call.method == "row" && call.args.is_empty() && call.turbofish.is_none())
            .then_some(&call.receiver)
    }

    pub fn of(call: &ExprMethodCall) -> Option<Self> {
        (call.method == "related").then_some(())?;
        let Expr::Path(path) = &*call.receiver else {
            None?
        };
        Some(Self {
            list: path.path.get_ident()?.clone(),
            column: projection(call)?,
        })
    }
}

impl Aggregate {
    pub fn of(sum: &ExprMethodCall) -> Option<Self> {
        sum.args.is_empty().then_some(())?;
        let pipeline = Pipeline::read(&sum.receiver);
        let Expr::MethodCall(root) = pipeline.root else {
            None?
        };
        let Relation { list, column: link } = Relation::of(root)?;
        let (value, filters) = match (sum.method.to_string().as_str(), pipeline.calls.as_slice()) {
            ("count", filters) => (None, filters),
            ("sum", [map, filters @ ..]) if map.method == "map" => {
                (Some(projection(map)?), filters)
            }
            _ => None?,
        };
        let predicate = match filters {
            [] => None,
            [filter] if filter.method == "filter" => Some(projection(filter)?),
            _ => None?,
        };
        let result = match sum.turbofish.as_ref().and_then(|args| args.args.first()) {
            Some(syn::GenericArgument::Type(ty)) => Scalar::declared(ty),
            _ => Scalar::Unknown,
        };
        Some(Self {
            list,
            link,
            predicate,
            value,
            result,
        })
    }

    pub fn incremental(&self) -> bool {
        self.predicate.as_ref() != Some(&self.link)
            && self.value.as_ref().is_none_or(|value| {
                self.result.wide() && self.predicate.as_ref() != Some(value) && self.link != *value
            })
    }
}
