use super::{Chain, Sources, chain::Collection};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::BTreeMap;
use syn::{
    Block, Expr, Ident, Pat, Stmt, parse_quote,
    visit::{self, Visit},
    visit_mut::{self, VisitMut},
};

struct Capture<'a> {
    name: &'a Ident,
    found: bool,
}

impl<'ast> Visit<'ast> for Capture<'_> {
    fn visit_expr_path(&mut self, path: &'ast syn::ExprPath) {
        self.found |= path.path.is_ident(self.name);
    }

    fn visit_expr_closure(&mut self, closure: &'ast syn::ExprClosure) {
        if !closure
            .inputs
            .iter()
            .any(|pat| matches!(pat, Pat::Ident(binding) if binding.ident == *self.name))
        {
            visit::visit_expr_closure(self, closure);
        }
    }
}

pub(super) struct Deferred<'a, 'm> {
    next: usize,
    sources: &'a Sources<'m>,
    bindings: BTreeMap<Ident, Expr>,
    error: Option<syn::Error>,
}

impl<'a, 'm> Deferred<'a, 'm> {
    pub fn expand(sources: &'a Sources<'m>, block: &mut Block) -> syn::Result<()> {
        let mut state = Self {
            error: None,
            next: 0,
            sources,
            bindings: BTreeMap::new(),
        };
        state.visit_block_mut(block);
        state.error.map_or(Ok(()), Err)
    }

    fn pipeline(&self, expr: &Expr) -> bool {
        let mut source = expr;
        while let Expr::MethodCall(call) = source
            && matches!(
                call.method.to_string().as_str(),
                "map"
                    | "filter"
                    | "filter_map"
                    | "take"
                    | "skip"
                    | "take_while"
                    | "skip_while"
                    | "zip"
                    | "chain"
                    | "full_join_by"
                    | "left_join_by"
                    | "join"
                    | "join_by"
                    | "semi_join_by"
                    | "anti_join_by"
                    | "flat_map"
                    | "sort_by_key"
                    | "window_sum_by"
                    | "window_min_by"
                    | "window_max_by"
                    | "window_mean_by"
                    | "window_lag_by"
                    | "group_by"
                    | "partition"
                    | "scan"
                    | "allocate"
                    | "distribute"
                    | "or_else"
                    | "candidates"
            )
        {
            source = &call.receiver;
        }
        matches!(expr, Expr::MethodCall(_) | Expr::Range(_) | Expr::Paren(_))
            && Collection::read(source, &|name| self.sources.storage(name)).is_some()
    }

    fn shadow(&mut self, pat: &mut Pat) {
        match pat {
            Pat::Ident(binding) => {
                let name = binding.ident.clone();
                self.bindings.remove(&name);
                let mut capture = Capture {
                    name: &name,
                    found: false,
                };
                for plan in self.bindings.values() {
                    capture.visit_expr(plan);
                }
                if capture.found {
                    self.next += 1;
                    let fresh = format_ident!("__local_{}_{name}", self.next);
                    binding.ident = fresh.clone();
                    self.bindings.insert(name, parse_quote!(#fresh));
                }
            }
            Pat::Type(typed) => self.shadow(&mut typed.pat),
            Pat::Tuple(tuple) => tuple.elems.iter_mut().for_each(|pat| self.shadow(pat)),
            _ => (),
        }
    }
}

impl VisitMut for Deferred<'_, '_> {
    fn visit_block_mut(&mut self, block: &mut Block) {
        let outer = self.bindings.clone();
        for mut stmt in std::mem::take(&mut block.stmts) {
            self.visit_stmt_mut(&mut stmt);
            match &stmt {
                Stmt::Local(local)
                    if let Pat::Ident(binding) = &local.pat
                        && let Some(init) = &local.init
                        && self.pipeline(&init.expr) =>
                {
                    let name = &binding.ident;
                    let source = match &*init.expr {
                        Expr::Range(range) => parse_quote!((#range)),
                        value => value.clone(),
                    };
                    let pipeline = match binding.mutability {
                        None => source,
                        Some(_) => {
                            let position = format_ident!("__cursor_{name}");
                            block.stmts.push(parse_quote!(let mut #position = 0u32;));
                            let probe = parse_quote!(#source.count());
                            if let Ok(Some(chain)) =
                                Chain::parse(&probe, |name| self.sources.storage(name))
                            {
                                let mut inner = position.clone();
                                for _ in 0..chain.source.depth() {
                                    inner = format_ident!("{inner}_inner");
                                    block.stmts.push(parse_quote!(let mut #inner = 0u32;));
                                }
                                for (at, adapter) in chain.adapters.iter().enumerate() {
                                    let state = Cursor::state(&position, at);
                                    let setup = adapter.setup(&state);
                                    let init: Block = parse_quote!({ #setup });
                                    block.stmts.extend(init.stmts);
                                }
                            }
                            parse_quote!(#source.__resume(#position))
                        }
                    };
                    self.bindings.insert(name.clone(), pipeline);
                }
                _ => {
                    if let Stmt::Local(local) = &mut stmt {
                        self.shadow(&mut local.pat);
                    }
                    block.stmts.push(stmt);
                }
            }
        }
        self.bindings = outer;
    }

    fn visit_field_value_mut(&mut self, field: &mut syn::FieldValue) {
        if field.colon_token.is_none()
            && let syn::Member::Named(name) = &field.member
            && self.bindings.contains_key(name)
        {
            field.colon_token = Some(Default::default());
        }
        visit_mut::visit_field_value_mut(self, field);
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match expr {
            Expr::MethodCall(call)
                if call.method == "related"
                    && let Expr::Path(path) = &*call.receiver
                    && let Some(name) = path.path.get_ident()
                    && let Some(source) = self.sources.population(name) =>
            {
                let target = self.sources.model.links.get(source.entity());
                let field = match call.args.first() {
                    Some(Expr::Closure(relation))
                        if call.args.len() == 1
                            && relation.inputs.len() == 1
                            && let Some(Pat::Ident(row)) = relation.inputs.first()
                            && let Expr::Field(field) = &*relation.body
                            && let Expr::Path(path) = &*field.base
                            && path.path.is_ident(&row.ident)
                            && let syn::Member::Named(column) = &field.member =>
                    {
                        Some(column)
                    }
                    _ => None,
                };
                match field {
                    Some(column)
                        if target.and_then(|links| links.get(column))
                            == Some(self.sources.owner) =>
                    {
                        *expr = parse_quote!(#name.iter().filter(|__related| __related.#column.row() == self.index()));
                    }
                    _ => {
                        self.error = Some(syn::Error::new_spanned(
                            call,
                            "use rows.related(|r| r.link) with a Ref to the current population",
                        ))
                    }
                }
            }
            Expr::Path(path)
                if let Some(name) = path.path.get_ident()
                    && let Some(plan) = self.bindings.get(name) =>
            {
                *expr = plan.clone()
            }
            Expr::Closure(closure) => {
                let outer = self.bindings.clone();
                for pat in &mut closure.inputs {
                    self.shadow(pat);
                }
                self.visit_expr_mut(&mut closure.body);
                self.bindings = outer;
            }
            Expr::ForLoop(walk) => {
                self.visit_expr_mut(&mut walk.expr);
                let outer = self.bindings.clone();
                self.shadow(&mut walk.pat);
                self.visit_block_mut(&mut walk.body);
                self.bindings = outer;
            }
            _ => visit_mut::visit_expr_mut(self, expr),
        }
    }
}

pub(super) struct Cursor {
    pub position: Ident,
    pub stages: usize,
}

impl Cursor {
    fn state(position: &Ident, at: usize) -> Ident {
        format_ident!("{position}_{at}")
    }
}

#[derive(PartialEq, Clone)]
pub(super) enum Adapter {
    Window {
        operation: Ident,
        groups: Box<Expr>,
        width: Box<Expr>,
        key: Box<Expr>,
        amount: Box<Expr>,
    },
    Filter(Expr),
    Map(Expr),
    Take(Expr),
    Skip(Expr),
    TakeWhile(Expr),
    SkipWhile(Expr),
}

impl Adapter {
    pub fn expression(&self) -> &Expr {
        match self {
            Self::Window { amount, .. } => amount,
            Self::Filter(expr)
            | Self::Map(expr)
            | Self::Take(expr)
            | Self::Skip(expr)
            | Self::TakeWhile(expr)
            | Self::SkipWhile(expr) => expr,
        }
    }

    pub fn ordered(&self) -> bool {
        !matches!(self, Self::Map(_) | Self::Filter(_))
    }

    fn setup(&self, state: &Ident) -> TokenStream {
        match self {
            Self::Window { groups, width, .. } => quote! {
                let mut #state = ::bad_econ_core::model::query::Windows::new(
                    comptime!(const { ::bad_econ_core::model::query::capacity(#groups) }),
                    comptime!(const { ::bad_econ_core::model::query::capacity(#width) })
                );
            },
            Self::Filter(_) | Self::Map(_) => quote!(),
            Self::TakeWhile(_) | Self::SkipWhile(_) => quote!(let mut #state = true;),
            Self::Take(limit) | Self::Skip(limit) => {
                quote!(let mut #state = 0u32; #state += #limit;)
            }
        }
    }

    pub fn wrap(
        &self,
        at: usize,
        cursor: Option<&Cursor>,
        begin: &mut TokenStream,
        next: TokenStream,
    ) -> TokenStream {
        let state = match cursor {
            Some(cursor) if at < cursor.stages => Cursor::state(&cursor.position, at),
            _ => {
                let state = format_ident!("__remaining_{at}");
                begin.extend(self.setup(&state));
                state
            }
        };
        match self {
            Self::Window {
                operation,
                key,
                amount,
                ..
            } => quote!({
                let __query_entry = #state.#operation(#key, #amount, &mut __query_faults);
                #next
            }),
            Self::Filter(predicate) => quote!(if #predicate { #next }),
            Self::Map(value) => quote!({ let __query_entry = #value; #next }),
            Self::Take(_) => {
                begin.extend(quote!(__pull = __pull && #state > 0;));
                quote! {
                    #state -= 1;
                    __pull = __pull && #state > 0;
                    #next
                }
            }
            Self::Skip(_) => quote! { if #state > 0 { #state -= 1; } else { #next } },
            Self::TakeWhile(predicate) => {
                begin.extend(quote!(__pull = __pull && #state;));
                quote! { if #predicate { #next } else { #state = false; __pull = false; } }
            }
            Self::SkipWhile(predicate) => {
                quote! {
                    if #state { #state = #predicate; }
                    if !#state { #next }
                }
            }
        }
    }
}
