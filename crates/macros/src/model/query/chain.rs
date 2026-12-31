use super::{super::external::Domain, ordered::Ordered};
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
    Pair { left: Element, right: Element },
}

#[derive(Clone, Copy)]
pub(super) enum Element {
    Entity,
    Record,
}

impl Storage {
    fn element(self) -> Element {
        match self {
            Self::Population => Element::Entity,
            _ => Element::Record,
        }
    }
}

pub(super) enum Reduction {
    Accumulate(super::accumulate::Accumulator),
    Ranked { order: Ranking, limit: Box<Expr> },
    Count,
    Any,
    All,
    Find,
    Minimum,
    Maximum,
    Sum,
    WideSum,
    Each,
    Sequential,
    Fold(Box<Expr>),
    Reduce(Box<Expr>),
}

pub(super) enum Ranking {
    Sorted,
    Top,
    Bottom,
}

pub(super) struct Grouping {
    pub key: Expr,
    pub count: Expr,
}

#[derive(PartialEq)]
pub(super) enum Source {
    Rows(Ident),
    Join {
        left: Box<Source>,
        right: Ident,
        link: Box<Expr>,
    },
    Zip {
        left: Box<Source>,
        right: Box<Source>,
    },
    Related {
        list: Ident,
        column: Ident,
    },
    Range {
        first: Box<Expr>,
        past: Box<Expr>,
    },
}

pub(super) struct Chain {
    pub source: Source,
    pub ordered: Ordered,
    pub candidates: Option<ExprMethodCall>,
    pub filters: Vec<Expr>,
    pub grouping: Option<Grouping>,
    pub value: Option<Expr>,
    pub reduction: Reduction,
}

impl Reduction {
    pub fn isolated(&self) -> bool {
        matches!(
            self,
            Self::Each | Self::Sequential | Self::Fold(_) | Self::Reduce(_)
        )
    }
}

struct Parameter {
    name: Ident,
    element: Ident,
}

impl VisitMut for Parameter {
    fn visit_block_mut(&mut self, block: &mut syn::Block) {
        let mut shadowed = false;
        for stmt in &mut block.stmts {
            if !shadowed {
                self.visit_stmt_mut(stmt);
                shadowed = matches!(stmt, syn::Stmt::Local(local) if matches!(&local.pat, Pat::Ident(binding) if binding.ident == self.name));
            }
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        let element = &self.element;
        match expr {
            Expr::Path(path) if path.path.is_ident(&self.name) => *expr = parse_quote!(#element),
            Expr::MethodCall(call)
                if call.method == "index"
                    && call.args.is_empty()
                    && matches!(&*call.receiver, Expr::Path(path) if path.path.is_ident(&self.name)) =>
            {
                *expr = match element == "__query_other" {
                    true => parse_quote!(__query_other_index),
                    false => parse_quote!(__query_index),
                };
            }
            _ => visit_mut::visit_expr_mut(self, expr),
        }
    }
}

fn expression(arg: &Expr, storage: Storage) -> Result<Expr> {
    closure(arg, storage, &["__query_entry"])
}

pub(super) fn closure(arg: &Expr, storage: Storage, bindings: &[&str]) -> Result<Expr> {
    let closure: &ExprClosure = match arg {
        Expr::Closure(closure) if closure.inputs.len() == bindings.len() => Ok(closure),
        _ => Err(Error::new_spanned(
            arg,
            format!("expected a closure with {} parameters", bindings.len()),
        )),
    }?;
    let mut body = (*closure.body).clone();
    let mut domain = Domain::default();
    let mut bind = |pat: &Pat, name: &str, kind: Element| -> Result<()> {
        let element = format_ident!("{}", name);
        match pat {
            Pat::Ident(pat) => Parameter {
                name: pat.ident.clone(),
                element: element.clone(),
            }
            .visit_expr_mut(&mut body),
            Pat::Wild(_) => (),
            _ => Err(Error::new_spanned(pat, "name the value in the query"))?,
        }
        if matches!(kind, Element::Entity) {
            domain.entities.insert(element);
        }
        Ok(())
    };
    for (pat, binding) in closure.inputs.iter().zip(bindings) {
        match (*binding, storage) {
            ("__query_entry", Storage::Pair { left, right }) => match pat {
                Pat::Tuple(pair) if pair.elems.len() == 2 => {
                    bind(&pair.elems[0], binding, left)?;
                    bind(&pair.elems[1], "__query_other", right)?;
                }
                Pat::Wild(_) => (),
                _ => Err(Error::new_spanned(
                    pat,
                    "destructure both zipped values as (left, right)",
                ))?,
            },
            ("__query_entry", _) => bind(pat, binding, storage.element())?,
            _ => bind(pat, binding, Element::Record)?,
        }
    }
    domain.visit_expr_mut(&mut body);
    Ok(body)
}

pub(super) struct Collection {
    pub source: Source,
    pub storage: Storage,
}

impl Collection {
    pub fn read(expr: &Expr, lookup: &impl Fn(&Ident) -> Option<Storage>) -> Option<Self> {
        match expr {
            Expr::MethodCall(iter) if iter.method == "iter" && iter.args.is_empty() => {
                match &*iter.receiver {
                    Expr::Path(path) => path.path.get_ident().and_then(|name| {
                        lookup(name).map(|storage| Self {
                            source: Source::Rows(name.clone()),
                            storage,
                        })
                    }),
                    _ => None,
                }
            }
            Expr::Paren(paren) => Self::read(&paren.expr, lookup),
            Expr::Range(syn::ExprRange {
                start: Some(first),
                end: Some(past),
                limits: syn::RangeLimits::HalfOpen(_),
                ..
            }) => Some(Self {
                source: Source::Range {
                    first: first.clone(),
                    past: past.clone(),
                },
                storage: Storage::Records,
            }),
            _ => None,
        }
    }

    fn zip(self, other: Self) -> Self {
        Self {
            source: Source::Zip {
                left: Box::new(self.source),
                right: Box::new(other.source),
            },
            storage: Storage::Pair {
                left: self.storage.element(),
                right: other.storage.element(),
            },
        }
    }
}

fn some(expr: &Expr) -> Option<&Expr> {
    match expr {
        Expr::Call(call)
            if matches!(&*call.func, Expr::Path(path) if path.path.is_ident("Some"))
                && call.args.len() == 1 =>
        {
            call.args.first()
        }
        _ => None,
    }
}

fn filter_map(body: Expr) -> Result<(Expr, Expr)> {
    let expression = match &body {
        Expr::Block(block) if let [syn::Stmt::Expr(value, None)] = block.block.stmts.as_slice() => {
            value
        }
        other => other,
    };
    let mapped = match expression {
        Expr::If(branch)
            if let [syn::Stmt::Expr(value, None)] = branch.then_branch.stmts.as_slice()
                && let Some((_, otherwise)) = &branch.else_branch
                && let Expr::Block(block) = &**otherwise
                && let [syn::Stmt::Expr(Expr::Path(path), None)] = block.block.stmts.as_slice()
                && path.path.is_ident("None") =>
        {
            some(value).map(|value| ((*branch.cond).clone(), value.clone()))
        }
        _ => None,
    };
    mapped.ok_or_else(|| {
        Error::new_spanned(
            body,
            "use filter_map(|row| if condition { Some(value) } else { None })",
        )
    })
}

impl Chain {
    pub fn parse(expr: &Expr, source: impl Fn(&Ident) -> Option<Storage>) -> Result<Option<Self>> {
        let mut calls = Vec::new();
        let mut receiver = expr;
        while let Expr::MethodCall(call) = receiver
            && call.method != "iter"
        {
            calls.push(call);
            receiver = &call.receiver;
        }
        let supported = calls.first().is_some_and(|terminal| {
            matches!(
                terminal.method.to_string().as_str(),
                "count"
                    | "sum"
                    | "min"
                    | "max"
                    | "any"
                    | "all"
                    | "find"
                    | "min_by"
                    | "max_by"
                    | "for_each"
                    | "fold"
                    | "reduce"
                    | "sorted_by"
                    | "top_k_by"
                    | "bottom_k_by"
                    | "distinct_by"
            )
        });
        match Collection::read(receiver, &source) {
            Some(mut collection) if supported => {
                if let Some(join) = calls.last()
                    && join.method == "join"
                    && join.args.len() == 2
                {
                    let right = match Collection::read(&join.args[0], &source) {
                        Some(Collection {
                            source: Source::Rows(name),
                            storage: Storage::Population,
                        }) => Ok(name),
                        _ => Err(Error::new_spanned(
                            join,
                            "join takes an entity iterator and a link",
                        )),
                    }?;
                    let link = expression(&join.args[1], collection.storage)?;
                    collection.source = Source::Join {
                        left: Box::new(collection.source),
                        right,
                        link: Box::new(link),
                    };
                    collection.storage = Storage::Pair {
                        left: collection.storage.element(),
                        right: Element::Entity,
                    };
                    calls.pop();
                } else if let Some(zip) = calls.last()
                    && zip.method == "zip"
                    && zip.args.len() == 1
                {
                    let right = Collection::read(&zip.args[0], &source).ok_or_else(|| {
                        Error::new_spanned(zip, "zip takes a range or a collection iterator")
                    })?;
                    collection = collection.zip(right);
                    calls.pop();
                }
                Self::build(collection.source, collection.storage, calls, expr).map(Some)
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
        let mut ordered = Ordered::default();
        let mut candidates = None;
        let mut filters = Vec::new();
        let mut grouping = None;
        let mut value = None;
        for call in calls.drain(1..).rev() {
            match call.method.to_string().as_str() {
                "candidates"
                    if call.args.len() == 1
                        && call.turbofish.is_some()
                        && candidates.is_none()
                        && ordered.is_empty()
                        && terminal.method == "for_each"
                        && matches!(source, Source::Range { .. }) =>
                {
                    candidates = Some(call.clone());
                }
                "scan" | "allocate"
                    if candidates.is_none()
                        && filters.is_empty()
                        && value.is_none()
                        && grouping.is_none()
                        && (terminal.method == "for_each" || terminal.method == "reduce")
                        && !matches!(
                            source,
                            Source::Related { .. } | Source::Zip { .. } | Source::Join { .. }
                        ) =>
                {
                    ordered.push(call, storage)?;
                }
                _ if !ordered.is_empty() => Err(Error::new_spanned(
                    call,
                    "finish scans and allocations with for_each",
                ))?,
                "filter" if call.args.len() == 1 && value.is_none() && grouping.is_none() => {
                    filters.push(expression(&call.args[0], storage)?);
                }
                "filter_map" if call.args.len() == 1 && value.is_none() && grouping.is_none() => {
                    let (predicate, mapped) = filter_map(expression(&call.args[0], storage)?)?;
                    filters.push(predicate);
                    value = Some(mapped);
                }
                "map" if call.args.len() == 1 && value.is_none() => {
                    value = Some(expression(&call.args[0], storage)?);
                }
                "partition" if call.args.len() == 1 && grouping.is_none() && value.is_none() => {
                    let condition = expression(&call.args[0], storage)?;
                    grouping = Some(Grouping {
                        key: parse_quote!(select(#condition, 1u32, 0u32)),
                        count: parse_quote!(2),
                    });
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
            ("for_each", 1, None) if grouping.is_none() => {
                value = Some(ordered.expression(&terminal.args[0], storage)?);
                Reduction::Each
            }
            ("fold" | "reduce", 2, None) if grouping.is_none() => {
                let initial = Box::new(terminal.args[0].clone());
                value = Some(ordered.bind(
                    &terminal.args[1],
                    storage,
                    &["__query_acc", "__query_entry"],
                )?);
                match method.as_str() {
                    "fold" => Reduction::Fold(initial),
                    _ => Reduction::Reduce(initial),
                }
            }
            ("sorted_by" | "top_k_by" | "bottom_k_by", 2, None) if grouping.is_none() => {
                value = Some(expression(&terminal.args[0], storage)?);
                let order = match method.as_str() {
                    "sorted_by" => Ranking::Sorted,
                    "top_k_by" => Ranking::Top,
                    _ => Ranking::Bottom,
                };
                Reduction::Ranked {
                    order,
                    limit: Box::new(terminal.args[1].clone()),
                }
            }
            ("distinct_by", 2, None) if grouping.is_none() => {
                grouping = Some(Grouping {
                    key: expression(&terminal.args[0], storage)?,
                    count: terminal.args[1].clone(),
                });
                value = Some(parse_quote!(true));
                Reduction::Find
            }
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
                "expected a query reduction or for_each",
            ))?,
        };
        Ok(Self {
            source,
            ordered,
            candidates,
            filters,
            grouping,
            value,
            reduction,
        })
    }
}
