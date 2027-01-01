use super::{super::external::Domain, Adapter, Cursor, Pipeline, Relation, ordered::Ordered};
use quote::format_ident;
use syn::{
    Error, Expr, ExprClosure, ExprMethodCall, GenericArgument, Ident, Pat, Result, Type,
    parse_quote,
    visit_mut::{self, VisitMut},
};

#[derive(Clone, Copy)]
pub(in crate::model) enum Storage {
    Population,
    Records,
    Pair { left: Element, right: Element },
}

#[derive(Clone, Copy)]
pub(in crate::model) enum Element {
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

pub(in crate::model) enum Accumulator {
    Sum32,
    Sum64,
    Any,
    All,
    Minimum,
    Maximum,
}

pub(in crate::model) enum Reduction {
    Accumulate(Accumulator),
    Ranked { order: Ranking, limit: Box<Expr> },
    Count,
    Any,
    All,
    Find,
    Last,
    Minimum,
    BoundedMinimum(Box<Expr>),
    BoundedMaximum(Box<Expr>),
    Maximum,
    Sum,
    WideSum,
    Each,
    Sequential,
    Collect(Box<syn::TypeArray>),
    Vector(Ident),
    Fold(Box<Expr>),
    Reduce(Box<Expr>),
}

pub(in crate::model) enum Ranking {
    Sorted,
    Top,
    Bottom,
}

pub(in crate::model) struct Grouping {
    pub key: Expr,
    pub count: Expr,
}

#[derive(Clone, Copy, PartialEq)]
pub(in crate::model) enum JoinKind {
    Pairs,
    Left,
    Semi,
    Anti,
}

#[derive(PartialEq)]
pub(in crate::model) enum Source {
    Rows(Ident),
    Full {
        left: Ident,
        right: Ident,
        first: Ident,
        second: Ident,
    },
    Concat {
        left: Box<Source>,
        right: Box<Source>,
    },
    Flat {
        outer: Ident,
        prefix: Vec<Adapter>,
        left: Box<Source>,
        inner: Box<Source>,
        adapters: Vec<Adapter>,
    },
    Sorted {
        list: Ident,
        column: Ident,
        tie: Option<Ident>,
    },
    Expand {
        left: Box<Source>,
        first: Box<Expr>,
        past: Box<Expr>,
    },
    Matching {
        kind: JoinKind,
        left: Box<Source>,
        right: Ident,
        key: Box<Expr>,
        column: Ident,
    },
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

pub(in crate::model) struct Chain {
    pub source: Source,
    pub ordered: Ordered,
    pub candidates: Option<ExprMethodCall>,
    pub before_join: Vec<Expr>,
    pub filters: Vec<Expr>,
    pub adapters: Vec<Adapter>,
    pub cursor: Option<Cursor>,
    pub grouping: Option<Grouping>,
    pub value: Option<Expr>,
    pub reduction: Reduction,
}

pub(in crate::model) enum Traversal<'a> {
    Independent,
    Pull,
    PullFold,
    Ordered,
    Rounds(&'a Ordered),
    Candidates(&'a syn::ExprMethodCall),
}

impl Reduction {
    pub fn serial(&self) -> bool {
        matches!(
            self,
            Self::Fold(_) | Self::Sequential | Self::Vector(_) | Self::Collect(_)
        )
    }

    pub fn isolated(&self) -> bool {
        matches!(
            self,
            Self::Each
                | Self::Sequential
                | Self::Vector(_)
                | Self::Collect(_)
                | Self::Fold(_)
                | Self::Reduce(_)
        )
    }
}

struct Parameter {
    name: Ident,
    element: Ident,
}

impl VisitMut for Parameter {
    fn visit_expr_closure_mut(&mut self, closure: &mut ExprClosure) {
        if !closure
            .inputs
            .iter()
            .any(|pat| matches!(pat, Pat::Ident(id) if id.ident == self.name))
        {
            visit_mut::visit_expr_closure_mut(self, closure);
        }
    }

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
                *expr = match element.to_string().as_str() {
                    "__query_other" => parse_quote!(__query_other_index),
                    name if name.starts_with("__outer_") => {
                        let index = format_ident!("{element}_index");
                        parse_quote!(#index)
                    }
                    _ => parse_quote!(__query_index),
                };
            }
            _ => visit_mut::visit_expr_mut(self, expr),
        }
    }
}

fn column(arg: &Expr) -> Result<Ident> {
    direct(expression(arg, Storage::Population)?)
}

fn direct(key: Expr) -> Result<Ident> {
    match key {
        Expr::MethodCall(call)
            if matches!(&*call.receiver, Expr::Path(path) if path.path.is_ident("__query_entry"))
                && call.args.is_empty() =>
        {
            Ok(call.method)
        }
        value => Err(Error::new_spanned(
            value,
            "index a direct field or sort on a pair of fields",
        )),
    }
}

fn expression(arg: &Expr, storage: Storage) -> Result<Expr> {
    closure(arg, storage, &["__query_entry"])
}

pub(in crate::model) fn closure(arg: &Expr, storage: Storage, bindings: &[&str]) -> Result<Expr> {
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

pub(in crate::model) struct Collection {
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
            Expr::MethodCall(call) if let Some(relation) = Relation::of(call) => {
                let storage = lookup(&relation.list)?;
                matches!(storage, Storage::Population).then_some(Self {
                    source: Source::Related {
                        list: relation.list,
                        column: relation.column,
                    },
                    storage,
                })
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

impl Source {
    pub fn depth(&self) -> usize {
        match self {
            Self::Flat { inner, .. } => 1 + inner.depth(),
            Self::Matching {
                kind: JoinKind::Pairs | JoinKind::Left,
                ..
            }
            | Self::Full { .. }
            | Self::Expand { .. } => 1,
            _ => 0,
        }
    }
}

fn flatten(
    parent: Collection,
    prefix: Vec<Adapter>,
    action: &Expr,
    source: &impl Fn(&Ident) -> Option<Storage>,
    depth: usize,
) -> Result<Collection> {
    let outer = format_ident!("__outer_{depth}");
    let mut nested = closure(action, parent.storage, &[&outer.to_string()])?;
    if matches!(parent.storage, Storage::Population) {
        let mut domain = Domain::default();
        domain.entities.insert(outer.clone());
        domain.visit_expr_mut(&mut nested);
    }
    let mut inner = match &nested {
        Expr::Block(block) if let [syn::Stmt::Expr(value, None)] = block.block.stmts.as_slice() => {
            value
        }
        _ => &nested,
    };
    let mut transforms = Vec::new();
    while let Expr::MethodCall(step) = inner
        && matches!(
            step.method.to_string().as_str(),
            "map" | "filter" | "filter_map" | "flat_map"
        )
        && step.args.len() == 1
    {
        transforms.push(step);
        inner = &step.receiver;
    }
    let mut child = Collection::read(inner, source).ok_or_else(|| {
        Error::new_spanned(inner, "flat_map needs a range or a collection iterator")
    })?;
    let mut adapters = Vec::new();
    for step in transforms.into_iter().rev() {
        let arg = &step.args[0];
        match step.method.to_string().as_str() {
            "flat_map" if matches!(child.source, Source::Flat { .. }) => Err(Error::new_spanned(
                step,
                "nest the next flat_map inside the preceding one",
            ))?,
            "flat_map" => {
                child = flatten(child, std::mem::take(&mut adapters), arg, source, depth + 1)?;
            }
            "filter" => adapters.push(Adapter::Filter(expression(arg, child.storage)?)),
            "filter_map" => {
                let (test, value) = filter_map(expression(arg, child.storage)?)?;
                adapters.extend([Adapter::Filter(test), Adapter::Map(value)]);
                child.storage = Storage::Records;
            }
            _ => {
                adapters.push(Adapter::Map(expression(arg, child.storage)?));
                child.storage = Storage::Records;
            }
        }
    }
    Ok(Collection {
        source: Source::Flat {
            outer,
            prefix,
            left: Box::new(parent.source),
            inner: Box::new(child.source),
            adapters,
        },
        storage: child.storage,
    })
}

impl Chain {
    pub fn nested_cursor(&self) -> bool {
        self.source.depth() > 0
    }

    pub fn filtered(&self) -> bool {
        !self.filters.is_empty()
            || self
                .adapters
                .iter()
                .any(|a| matches!(a, Adapter::Filter(_)))
    }

    pub fn pulls(&self) -> bool {
        self.cursor.is_some()
            || self.adapters.iter().any(Adapter::ordered)
            || matches!(
                self.reduction,
                Reduction::Any | Reduction::All | Reduction::Find | Reduction::Last
            )
    }

    pub fn traversal(&self) -> Traversal<'_> {
        match (&self.reduction, &self.candidates) {
            (reduction, _) if reduction.serial() && self.pulls() => Traversal::PullFold,
            _ if self.pulls() => Traversal::Pull,
            (_, Some(source)) => Traversal::Candidates(source),
            (Reduction::Each | Reduction::Reduce(_), _) if !self.ordered.is_empty() => {
                Traversal::Rounds(&self.ordered)
            }
            (reduction, _) if reduction.serial() => Traversal::Ordered,
            _ => Traversal::Independent,
        }
    }

    pub fn parse(expr: &Expr, source: impl Fn(&Ident) -> Option<Storage>) -> Result<Option<Self>> {
        let pipeline = Pipeline::read(expr);
        let supported = pipeline.terminal();
        let mut calls = pipeline.calls;
        match Collection::read(pipeline.root, &source) {
            Some(mut collection) if supported => {
                let mut before_join = Vec::new();
                if let Some(at) = calls.iter().rposition(|call| {
                    matches!(
                        call.method.to_string().as_str(),
                        "join"
                            | "join_by"
                            | "full_join_by"
                            | "left_join_by"
                            | "semi_join_by"
                            | "anti_join_by"
                            | "flat_map"
                    )
                }) {
                    for guard in calls.drain(at + 1..).rev() {
                        if guard.method != "filter" || guard.args.len() != 1 {
                            Err(Error::new_spanned(guard, "only filters can precede a join"))?;
                        }
                        before_join.push(expression(&guard.args[0], collection.storage)?);
                    }
                }
                while let Some(concat) = calls.last()
                    && concat.method == "chain"
                    && concat.args.len() == 1
                {
                    let right = Collection::read(&concat.args[0], &source).ok_or_else(|| {
                        Error::new_spanned(concat, "chain takes a range or an iterator")
                    })?;
                    if std::mem::discriminant(&collection.storage)
                        != std::mem::discriminant(&right.storage)
                    {
                        Err(Error::new_spanned(
                            concat,
                            "chain requires matching element types",
                        ))?;
                    }
                    collection.source = Source::Concat {
                        left: Box::new(collection.source),
                        right: Box::new(right.source),
                    };
                    calls.pop();
                }
                if let Some(sort) = calls.last()
                    && sort.method == "sort_by_key"
                    && sort.args.len() == 1
                    && let Source::Rows(list) = &collection.source
                    && matches!(collection.storage, Storage::Population)
                {
                    let key = expression(&sort.args[0], Storage::Population)?;
                    let (column, tie) = match key {
                        Expr::Tuple(pair) if pair.elems.len() == 2 => (
                            direct(pair.elems[0].clone())?,
                            Some(direct(pair.elems[1].clone())?),
                        ),
                        key => (direct(key)?, None),
                    };
                    collection.source = Source::Sorted {
                        list: list.clone(),
                        column,
                        tie,
                    };
                    calls.pop();
                } else if let Some(expand) = calls.last()
                    && expand.method == "flat_map"
                    && expand.args.len() == 1
                {
                    let range = expression(&expand.args[0], collection.storage)?;
                    match range {
                        Expr::Range(syn::ExprRange {
                            start: Some(first),
                            end: Some(past),
                            limits: syn::RangeLimits::HalfOpen(_),
                            ..
                        }) => {
                            collection.source = Source::Expand {
                                left: Box::new(collection.source),
                                first,
                                past,
                            };
                            collection.storage = Storage::Records;
                            calls.pop();
                        }
                        _ => {
                            collection =
                                flatten(collection, Vec::new(), &expand.args[0], &source, 0)?;
                            calls.pop();
                        }
                    }
                } else if let Some(join) = calls.last()
                    && join.method == "full_join_by"
                    && join.args.len() == 3
                {
                    let (
                        Source::Rows(left),
                        Storage::Population,
                        Some(Collection {
                            source: Source::Rows(right),
                            storage: Storage::Population,
                        }),
                    ) = (
                        &collection.source,
                        collection.storage,
                        Collection::read(&join.args[0], &source),
                    )
                    else {
                        Err(Error::new_spanned(
                            join,
                            "full_join_by needs two population iterators",
                        ))?
                    };
                    if !before_join.is_empty() {
                        Err(Error::new_spanned(
                            join,
                            "apply filters to the pairs after a full join",
                        ))?;
                    }
                    collection.source = Source::Full {
                        left: left.clone(),
                        right,
                        first: column(&join.args[1])?,
                        second: column(&join.args[2])?,
                    };
                    collection.storage = Storage::Pair {
                        left: Element::Record,
                        right: Element::Record,
                    };
                    calls.pop();
                } else if let Some(join) = calls.last()
                    && matches!(
                        (join.method.to_string().as_str(), join.args.len()),
                        ("join", 2)
                            | (
                                "join_by" | "left_join_by" | "semi_join_by" | "anti_join_by",
                                3
                            )
                    )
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
                    let left = Box::new(collection.source);
                    let link = Box::new(link);
                    let kind = match join.method.to_string().as_str() {
                        "left_join_by" => JoinKind::Left,
                        "semi_join_by" => JoinKind::Semi,
                        "anti_join_by" => JoinKind::Anti,
                        _ => JoinKind::Pairs,
                    };
                    collection.source = match join.args.get(2) {
                        Some(key) => Source::Matching {
                            kind,
                            left,
                            right,
                            key: link,
                            column: column(key)?,
                        },
                        None => Source::Join { left, right, link },
                    };
                    if matches!(kind, JoinKind::Pairs | JoinKind::Left) {
                        collection.storage = Storage::Pair {
                            left: collection.storage.element(),
                            right: match kind {
                                JoinKind::Left => Element::Record,
                                _ => Element::Entity,
                            },
                        };
                    }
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
                let mut chain = Self::build(collection.source, collection.storage, calls, expr)?;
                chain.before_join = before_join;
                Ok(Some(chain))
            }
            _ => Ok(None),
        }
    }

    fn build(
        source: Source,
        mut storage: Storage,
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
        let mut adapters = Vec::new();
        let mut cursor = None;
        let mut grouping = None;
        let mut value = None;
        for call in calls.drain(1..).rev() {
            match call.method.to_string().as_str() {
                "__resume" if cursor.is_none() && ordered.is_empty() && candidates.is_none() => {
                    cursor = match call.args.first() {
                        Some(Expr::Path(path)) => {
                            path.path.get_ident().cloned().map(|position| Cursor {
                                position,
                                stages: adapters.len(),
                            })
                        }
                        _ => None,
                    };
                }
                "candidates"
                    if cursor.is_none()
                        && call.args.len() == 1
                        && call.turbofish.is_some()
                        && candidates.is_none()
                        && ordered.is_empty()
                        && (terminal.method == "for_each"
                            || (filters.is_empty()
                                && adapters.is_empty()
                                && matches!(
                                    terminal.method.to_string().as_str(),
                                    "min_by" | "min_by_key" | "max_by" | "max_by_key"
                                )))
                        && matches!(source, Source::Range { .. }) =>
                {
                    candidates = Some(call.clone());
                }
                "scan" | "allocate" if cursor.is_some() => Err(Error::new_spanned(
                    call,
                    "consume the full iterator before a parallel scan",
                ))?,
                "scan" | "allocate"
                    if candidates.is_none()
                        && filters.is_empty()
                        && adapters.is_empty()
                        && value.is_none()
                        && grouping.is_none()
                        && (terminal.method == "for_each" || terminal.method == "reduce")
                        && !matches!(
                            source,
                            Source::Related { .. }
                                | Source::Sorted { .. }
                                | Source::Full { .. }
                                | Source::Matching { .. }
                                | Source::Expand { .. }
                                | Source::Concat { .. }
                                | Source::Flat { .. }
                                | Source::Zip { .. }
                                | Source::Join { .. }
                        ) =>
                {
                    ordered.push(call, storage)?;
                }
                _ if !ordered.is_empty() => Err(Error::new_spanned(
                    call,
                    "finish scans and allocations with for_each",
                ))?,
                "filter" | "filter_map" | "map" | "take" | "skip" | "take_while" | "skip_while"
                    if call.args.len() == 1 && grouping.is_none() && candidates.is_none() =>
                {
                    let arg = &call.args[0];
                    let mut predicate = |test| {
                        if adapters.is_empty() {
                            filters.push(test);
                        } else {
                            adapters.push(Adapter::Filter(test));
                        }
                    };
                    match call.method.to_string().as_str() {
                        "filter" => predicate(expression(arg, storage)?),
                        "filter_map" => {
                            let (test, mapped) = filter_map(expression(arg, storage)?)?;
                            predicate(test);
                            adapters.push(Adapter::Map(mapped));
                            storage = Storage::Records;
                        }
                        "map" => {
                            adapters.push(Adapter::Map(expression(arg, storage)?));
                            storage = Storage::Records;
                        }
                        "take" => adapters.push(Adapter::Take(arg.clone())),
                        "skip" => adapters.push(Adapter::Skip(arg.clone())),
                        "take_while" => {
                            adapters.push(Adapter::TakeWhile(expression(arg, storage)?))
                        }
                        _ => adapters.push(Adapter::SkipWhile(expression(arg, storage)?)),
                    }
                }
                "map" if call.args.len() == 1 && value.is_none() => {
                    value = Some(expression(&call.args[0], storage)?);
                }
                "window_sum_by" | "window_min_by" | "window_max_by" | "window_mean_by"
                | "window_lag_by"
                    if call.args.len() == 4 && grouping.is_none() =>
                {
                    let operation = match call.method.to_string().as_str() {
                        "window_min_by" => "least",
                        "window_max_by" => "greatest",
                        "window_mean_by" => "mean",
                        "window_lag_by" => "lag",
                        _ => "include",
                    };
                    adapters.push(Adapter::Window {
                        operation: format_ident!("{operation}"),
                        groups: Box::new(call.args[0].clone()),
                        width: Box::new(call.args[1].clone()),
                        key: Box::new(expression(&call.args[2], storage)?),
                        amount: Box::new(expression(&call.args[3], storage)?),
                    });
                    storage = Storage::Records;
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
                    "unsupported adapter order for this query",
                ))?,
            }
        }
        let method = terminal.method.to_string();
        if matches!(method.as_str(), "sum" | "min" | "max") && value.is_none() {
            value = Some(parse_quote!(__query_entry));
        }
        let reduction = match (method.as_str(), terminal.args.len(), value.as_ref()) {
            ("collect", 0, None) if grouping.is_none() => {
                match terminal.turbofish.as_ref().and_then(|t| t.args.first()) {
                    Some(GenericArgument::Type(Type::Array(array))) => {
                        value = Some(parse_quote!(__query_entry));
                        Reduction::Collect(Box::new(array.clone()))
                    }
                    Some(GenericArgument::Type(ty))
                        if let Some(element) = crate::columns::argument(ty, "Vec") =>
                    {
                        let ty = super::super::population::name(element)?;
                        value = Some(parse_quote!(__query_entry));
                        Reduction::Vector(ty)
                    }
                    _ => Err(Error::new_spanned(
                        terminal,
                        "use collect::<[T; CAPACITY]>() to store a variable number of values",
                    ))?,
                }
            }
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
            ("first" | "next", 0, None) | ("nth", 1, None) if grouping.is_none() => {
                if let Some(offset) = terminal.args.first() {
                    adapters.push(Adapter::Skip(offset.clone()));
                }
                value = Some(parse_quote!(true));
                Reduction::Find
            }
            ("last", 0, None) if grouping.is_none() => Reduction::Last,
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
            ("min_by_bounded", 2, None) if grouping.is_none() => {
                let lower = expression(&terminal.args[0], storage)?;
                value = Some(expression(&terminal.args[1], storage)?);
                Reduction::BoundedMinimum(Box::new(lower))
            }
            ("min", 0, Some(_)) => Reduction::Minimum,
            ("max", 0, Some(_)) => Reduction::Maximum,
            (
                "any" | "all" | "find" | "min_by" | "max_by" | "min_by_key" | "max_by_key",
                1,
                None,
            ) => {
                value = Some(expression(&terminal.args[0], storage)?);
                match method.as_str() {
                    "any" => Reduction::Any,
                    "all" => Reduction::All,
                    "find" => Reduction::Find,
                    "min_by" | "min_by_key" => Reduction::Minimum,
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
            before_join: Vec::new(),
            filters,
            adapters,
            cursor,
            grouping,
            value,
            reduction,
        })
    }
}
