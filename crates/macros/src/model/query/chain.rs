use super::super::external::Domain;
use quote::format_ident;
use syn::{
    Error, Expr, ExprClosure, ExprMethodCall, GenericArgument, Ident, Pat, Result, Type,
    parse_quote,
    visit_mut::{self, VisitMut},
};

#[derive(Clone, Copy)]
pub(super) enum Storage {
    Population,
    Records,
}

pub(super) enum Reduction {
    Count,
    Any,
    All,
    Find,
    Minimum,
    Maximum,
    Sum,
    WideSum,
}

pub(super) struct Grouping {
    pub key: Expr,
    pub count: Expr,
}

#[derive(PartialEq)]
pub(super) enum Source {
    Rows(Ident),
    Related { list: Ident, column: Ident },
    Range { first: Box<Expr>, past: Box<Expr> },
}

pub(super) struct Chain {
    pub source: Source,
    pub filters: Vec<Expr>,
    pub grouping: Option<Grouping>,
    pub value: Option<Expr>,
    pub reduction: Reduction,
}

struct Parameter {
    name: Ident,
    element: Ident,
}

impl VisitMut for Parameter {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        let element = &self.element;
        match expr {
            Expr::Path(path) if path.path.is_ident(&self.name) => *expr = parse_quote!(#element),
            Expr::MethodCall(call)
                if call.method == "index"
                    && call.args.is_empty()
                    && matches!(&*call.receiver, Expr::Path(path) if path.path.is_ident(&self.name)) =>
            {
                *expr = parse_quote!(__query_index);
            }
            _ => visit_mut::visit_expr_mut(self, expr),
        }
    }
}

fn expression(arg: &Expr, storage: Storage) -> Result<Expr> {
    let closure: &ExprClosure = match arg {
        Expr::Closure(closure) if closure.inputs.len() == 1 => Ok(closure),
        _ => Err(Error::new_spanned(
            arg,
            "use a closure with one row parameter",
        )),
    }?;
    let mut body = (*closure.body).clone();
    let name = match &closure.inputs[0] {
        Pat::Ident(pat) => Ok(pat.ident.clone()),
        _ => Err(Error::new_spanned(closure, "name the row in the query")),
    }?;
    let element = format_ident!("__query_entry");
    Parameter {
        name,
        element: element.clone(),
    }
    .visit_expr_mut(&mut body);
    if matches!(storage, Storage::Population) {
        let mut domain = Domain::default();
        domain.entities.insert(element);
        domain.visit_expr_mut(&mut body);
    }
    Ok(body)
}

impl Chain {
    pub fn parse(expr: &Expr, source: impl Fn(&Ident) -> Option<Storage>) -> Result<Option<Self>> {
        let mut calls = Vec::new();
        let mut receiver = expr;
        while let Expr::MethodCall(call) = receiver {
            calls.push(call);
            receiver = &call.receiver;
        }
        match receiver {
            Expr::Path(path) => {
                let collection = path
                    .path
                    .get_ident()
                    .and_then(|name| source(name).map(|storage| (name, storage)));
                match (collection, calls.pop()) {
                    (Some((name, storage)), Some(first))
                        if first.method == "iter" && first.args.is_empty() =>
                    {
                        Self::build(Source::Rows(name.clone()), storage, calls, expr).map(Some)
                    }
                    _ => Ok(None),
                }
            }
            Expr::Paren(paren)
                if calls.first().is_some_and(|call| {
                    matches!(
                        call.method.to_string().as_str(),
                        "count"
                            | "sum"
                            | "min"
                            | "max"
                            | "any"
                            | "all"
                            | "find"
                            | "min_by"
                            | "max_by"
                    )
                }) =>
            {
                match &*paren.expr {
                    Expr::Range(syn::ExprRange {
                        start: Some(first),
                        end: Some(past),
                        limits: syn::RangeLimits::HalfOpen(_),
                        ..
                    }) => Self::build(
                        Source::Range {
                            first: first.clone(),
                            past: past.clone(),
                        },
                        Storage::Records,
                        calls,
                        expr,
                    )
                    .map(Some),
                    _ => Ok(None),
                }
            }
            _ => Ok(None),
        }
    }

    fn build(
        source: Source,
        storage: Storage,
        mut calls: Vec<&ExprMethodCall>,
        expr: &Expr,
    ) -> Result<Self> {
        let terminal = calls
            .first()
            .copied()
            .ok_or_else(|| Error::new_spanned(expr, "finish the query with a reduction"))?;
        let mut filters = Vec::new();
        let mut grouping = None;
        let mut value = None;
        for call in calls.drain(1..).rev() {
            match call.method.to_string().as_str() {
                "filter" if call.args.len() == 1 && value.is_none() && grouping.is_none() => {
                    filters.push(expression(&call.args[0], storage)?);
                }
                "map" if call.args.len() == 1 && value.is_none() => {
                    value = Some(expression(&call.args[0], storage)?);
                }
                "group_by" if call.args.len() == 2 && grouping.is_none() && value.is_none() => {
                    grouping = Some(Grouping {
                        key: expression(&call.args[0], storage)?,
                        count: call.args[1].clone(),
                    });
                }
                _ => Err(Error::new_spanned(
                    call,
                    "expected filters, an optional group_by and one map",
                ))?,
            }
        }
        let method = terminal.method.to_string();
        let reduction = match (method.as_str(), terminal.args.len(), value.as_ref()) {
            ("count", 0, None) => Reduction::Count,
            ("sum", 0, Some(_)) => match terminal.turbofish.as_ref().map(|t| t.args.first()) {
                None => Reduction::Sum,
                Some(Some(GenericArgument::Type(Type::Path(ty)))) if ty.path.is_ident("u32") => {
                    Reduction::Sum
                }
                Some(Some(GenericArgument::Type(Type::Path(ty)))) if ty.path.is_ident("u64") => {
                    Reduction::WideSum
                }
                _ => Err(Error::new_spanned(terminal, "sum supports u32 or u64"))?,
            },
            ("min", 0, Some(_)) => Reduction::Minimum,
            ("max", 0, Some(_)) => Reduction::Maximum,
            ("any" | "all" | "find" | "min_by" | "max_by", 1, None) => {
                value = Some(expression(&terminal.args[0], storage)?);
                match method.as_str() {
                    "any" => Reduction::Any,
                    "all" => Reduction::All,
                    "find" => Reduction::Find,
                    "min_by" => Reduction::Minimum,
                    _ => Reduction::Maximum,
                }
            }
            _ => Err(Error::new_spanned(
                terminal,
                "expected count, sum, min, max, min_by, max_by, find, any or all",
            ))?,
        };
        Ok(Self {
            source,
            filters,
            grouping,
            value,
            reduction,
        })
    }
}
