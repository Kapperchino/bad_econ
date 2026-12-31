use super::Scalar;
use crate::columns::type_name;
use syn::{Expr, ExprMethodCall, Ident, Member, Pat};

pub(in crate::model) struct Aggregate {
    pub list: Ident,
    pub link: Ident,
    pub predicate: Option<Ident>,
    pub value: Ident,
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

impl Aggregate {
    pub fn of(sum: &ExprMethodCall) -> Option<Self> {
        (sum.method == "sum" && sum.args.is_empty()).then_some(())?;
        let Expr::MethodCall(map) = &*sum.receiver else {
            None?
        };
        (map.method == "map").then_some(())?;
        let value = projection(map)?;
        let Expr::MethodCall(next) = &*map.receiver else {
            None?
        };
        let (related, predicate) = match &*next.receiver {
            Expr::MethodCall(related) if next.method == "filter" => {
                (related, Some(projection(next)?))
            }
            _ => (next, None),
        };
        (related.method == "related").then_some(())?;
        let link = projection(related)?;
        let Expr::Path(list) = &*related.receiver else {
            None?
        };
        let list = list.path.get_ident()?.clone();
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
        self.result.wide()
            && self.predicate.as_ref() != Some(&self.value)
            && self.predicate.as_ref() != Some(&self.link)
            && self.link != self.value
    }
}
