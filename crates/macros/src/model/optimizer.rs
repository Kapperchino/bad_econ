use super::population::{self, Population};
use proc_macro2::TokenStream;
use quote::quote;
use std::collections::{BTreeMap, BTreeSet};
use syn::{
    Block, Error, Expr, FnArg, Ident, ImplItem, ImplItemFn, ItemImpl, Member, Pat, Result,
    ReturnType, Stmt, Type, parse_quote,
    visit::{self, Visit},
    visit_mut::{self, VisitMut},
};

fn field(expr: &Expr) -> Option<&Ident> {
    match expr {
        Expr::Field(f)
            if matches!(&*f.base, Expr::Path(p) if p.path.is_ident("self"))
                && let Member::Named(name) = &f.member =>
        {
            Some(name)
        }
        _ => None,
    }
}

fn expression(block: &Block) -> Option<&Expr> {
    match block.stmts.as_slice() {
        [Stmt::Expr(expr, None)] => Some(expr),
        _ => None,
    }
}

fn slice(arg: &FnArg) -> Option<&Type> {
    match arg {
        FnArg::Typed(arg)
            if let Type::Reference(r) = &*arg.ty
                && r.mutability.is_none()
                && let Type::Slice(s) = &*r.elem =>
        {
            Some(&s.elem)
        }
        _ => None,
    }
}

#[derive(Default)]
struct Effects {
    fields: BTreeSet<Ident>,
    write: Option<Error>,
    dynamic: bool,
}

impl<'ast> Visit<'ast> for Effects {
    fn visit_expr(&mut self, expr: &'ast Expr) {
        match expr {
            Expr::Assign(_)
            | Expr::Reference(syn::ExprReference {
                mutability: Some(_),
                ..
            }) => {
                self.write = Some(Error::new_spanned(
                    expr,
                    "population calculations must be read-only",
                ));
            }
            Expr::Binary(binary) if super::query::assignment(&binary.op) => {
                self.write = Some(Error::new_spanned(expr, "use a read-only expression here"));
            }
            Expr::Field(_) if let Some(column) = field(expr) => {
                self.fields.insert(column.clone());
            }
            Expr::MethodCall(call)
                if matches!(&*call.receiver, Expr::Path(path) if path.path.is_ident("self"))
                    && call.method != "index"
                    && !matches!(
                        call.method.to_string().as_str(),
                        "transaction"
                            | "batch_transaction"
                            | "batch_lots"
                            | "batch_lots_by"
                            | "batch_transaction_by"
                            | "spawn"
                            | "despawn"
                    ) =>
            {
                self.dynamic = true;
            }
            Expr::MethodCall(call) => match call.method.to_string().as_str() {
                "transaction"
                | "batch_transaction"
                | "batch_lots"
                | "batch_lots_by"
                | "batch_transaction_by"
                | "transfer"
                | "consume"
                | "produce"
                | "claim"
                | "spawn"
                | "despawn"
                | "schedule"
                | "cancel" => {
                    self.write = Some(Error::new_spanned(
                        call,
                        "perform mutations in a rule after the calculation",
                    ));
                }
                "len" | "index" | "related" | "row" | "iter" | "map" | "filter" | "filter_map"
                | "take" | "skip" | "take_while" | "skip_while" | "sum" | "count" | "any"
                | "all" | "find" | "max_by" | "min_by" | "index_or" | "key_or" | "found"
                | "join" | "join_by" | "semi_join_by" | "anti_join_by" | "sort_by_key"
                | "flat_map" | "shortest_path" | "max_flow" | "component" | "reachable" => (),
                _ => self.dynamic = true,
            },
            Expr::Path(_)
            | Expr::Lit(_)
            | Expr::Binary(_)
            | Expr::Unary(_)
            | Expr::Paren(_)
            | Expr::Field(_)
            | Expr::Cast(_)
            | Expr::Closure(_)
            | Expr::Index(_)
            | Expr::Range(_) => (),
            _ => self.dynamic = true,
        }
        visit::visit_expr(self, expr);
    }
}

struct Substitute {
    args: BTreeMap<Ident, Ident>,
    error: Option<Error>,
}

impl VisitMut for Substitute {
    fn visit_expr_path_mut(&mut self, path: &mut syn::ExprPath) {
        if let Some(name) = path.path.get_ident()
            && let Some(arg) = self.args.get(name)
        {
            path.path = parse_quote!(#arg);
        }
    }

    fn visit_pat_ident_mut(&mut self, pat: &mut syn::PatIdent) {
        if self.args.contains_key(&pat.ident) || self.args.values().any(|arg| arg == &pat.ident) {
            self.error = Some(Error::new_spanned(
                pat,
                "choose a binding distinct from the helper's population arguments",
            ));
        }
    }
}

struct Inline<'a> {
    helpers: &'a BTreeMap<Ident, ImplItemFn>,
    parameters: &'a syn::Signature,
    active: BTreeSet<Ident>,
    error: Option<Error>,
}

impl Inline<'_> {
    fn call(&self, call: &syn::ExprMethodCall, helper: &ImplItemFn) -> Result<Expr> {
        let mut args = BTreeMap::new();
        if self.active.contains(&call.method) || helper.sig.inputs.len() != call.args.len() + 1 {
            Err(Error::new_spanned(
                call,
                "a population calculation must be nonrecursive and receive all its arguments",
            ))?;
        }
        for (param, arg) in helper.sig.inputs.iter().skip(1).zip(&call.args) {
            let name = match arg {
                Expr::Path(path) => path.path.get_ident(),
                _ => None,
            }
            .ok_or_else(|| Error::new_spanned(arg, "pass a population by name"))?;
            let source = self.parameters.inputs.iter().find(|input| {
                matches!(input, FnArg::Typed(input) if matches!(&*input.pat, Pat::Ident(pat) if pat.ident == *name))
            }).ok_or_else(|| Error::new_spanned(arg, "use a slice parameter from this rule"))?;
            let population = Population::parse(source)?;
            let expected = population::name(slice(param).expect("slice"))?;
            if !population.is_some_and(|p| p.entity() == &expected) {
                Err(Error::new_spanned(
                    arg,
                    format!("expected a population of {expected}"),
                ))?;
            }
            match param {
                FnArg::Typed(input) if let Pat::Ident(binding) = &*input.pat => {
                    args.insert(binding.ident.clone(), name.clone());
                }
                _ => Err(Error::new_spanned(param, "name the population"))?,
            }
        }
        let mut value = expression(&helper.block).cloned().unwrap_or_else(|| {
            let block = &helper.block;
            parse_quote!(#block)
        });
        let mut effects = Effects::default();
        effects.visit_expr(&value);
        if let Some(error) = effects.write {
            Err(error)?;
        }
        let mut bind = Substitute { args, error: None };
        bind.visit_expr_mut(&mut value);
        bind.error.map_or(Ok(value), Err)
    }
}

impl VisitMut for Inline<'_> {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match expr {
            Expr::MethodCall(call)
                if matches!(&*call.receiver, Expr::Path(p) if p.path.is_ident("self"))
                    && let Some(helper) = self.helpers.get(&call.method) =>
            {
                match self.call(call, helper) {
                    Ok(mut value) => {
                        let name = call.method.clone();
                        self.active.insert(name.clone());
                        self.visit_expr_mut(&mut value);
                        self.active.remove(&name);
                        *expr = value;
                    }
                    Err(error) => self.error = Some(error),
                }
            }
            _ => visit_mut::visit_expr_mut(self, expr),
        }
    }
}

#[derive(Default)]
pub(super) struct Optimizer {
    helpers: BTreeMap<Ident, ImplItemFn>,
    pure: BTreeMap<Ident, BTreeSet<Ident>>,
    available: Vec<Computed>,
}

struct Computed {
    value: Expr,
    target: Ident,
    dependencies: BTreeSet<Ident>,
}

impl Computed {
    fn worth_storing(&self) -> bool {
        match &self.value {
            Expr::MethodCall(_) => true,
            Expr::Binary(_) => !self.dependencies.is_empty(),
            _ => false,
        }
    }
}

struct Reuse<'a>(&'a [Computed]);

impl VisitMut for Reuse<'_> {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match self.0.iter().rev().find(|cached| cached.value == *expr) {
            Some(cached) => {
                let field = &cached.target;
                *expr = parse_quote!(self.#field);
            }
            None => visit_mut::visit_expr_mut(self, expr),
        }
    }
}

impl Optimizer {
    pub fn new(block: &ItemImpl) -> Self {
        let mut plan = Self::default();
        for item in &block.items {
            if let ImplItem::Fn(method) = item
                && matches!(method.sig.output, ReturnType::Type(..))
                && method
                    .sig
                    .receiver()
                    .is_some_and(|r| r.reference.is_some() && r.mutability.is_none())
                && method.attrs.iter().all(|a| a.path().is_ident("doc"))
            {
                let name = &method.sig.ident;
                match method.sig.inputs.len() {
                    1 => {
                        if let Some(fields) =
                            expression(&method.block).and_then(|value| plan.reads(value))
                        {
                            plan.pure.insert(name.clone(), fields);
                        }
                    }
                    _ if method
                        .sig
                        .inputs
                        .iter()
                        .skip(1)
                        .all(|arg| slice(arg).is_some()) =>
                    {
                        plan.helpers.insert(name.clone(), method.clone());
                    }
                    _ => (),
                }
            }
        }
        plan
    }

    fn reads(&self, value: &Expr) -> Option<BTreeSet<Ident>> {
        match value {
            Expr::Lit(_) => Some(BTreeSet::new()),
            Expr::Field(_) => Some(BTreeSet::from([field(value)?.clone()])),
            Expr::Paren(p) => self.reads(&p.expr),
            Expr::Cast(c) => self.reads(&c.expr),
            Expr::Unary(u) => self.reads(&u.expr),
            Expr::Binary(b) if super::query::Reads::accepts(value) => {
                let mut reads = self.reads(&b.left)?;
                reads.extend(self.reads(&b.right)?);
                Some(reads)
            }
            Expr::MethodCall(call)
                if matches!(&*call.receiver, Expr::Path(p) if p.path.is_ident("self"))
                    && call.args.is_empty() =>
            {
                self.pure.get(&call.method).cloned()
            }
            _ => None,
        }
    }

    fn computed(&self, method: &ImplItemFn) -> Option<Computed> {
        match method.block.stmts.as_slice() {
            [Stmt::Expr(Expr::Assign(assign), _)]
                if method.sig.inputs.len() == 1
                    && method.attrs.iter().all(|attr| attr.path().is_ident("doc")) =>
            {
                let target = field(&assign.left)?.clone();
                let dependencies = self.reads(&assign.right)?;
                (!dependencies.contains(&target)).then(|| Computed {
                    value: (*assign.right).clone(),
                    target,
                    dependencies,
                })
            }
            _ => None,
        }
    }

    fn summary(method: &ImplItemFn, owner: &Type) -> Option<Ident> {
        let immutable = method
            .sig
            .inputs
            .iter()
            .skip(1)
            .all(|arg| slice(arg).is_some_and(|ty| ty != owner));
        let daily = method.attrs.iter().all(|attr| attr.path().is_ident("doc"));
        let mut effects = Effects::default();
        let target = match method.block.stmts.as_slice() {
            [prefix @ .., Stmt::Expr(Expr::Assign(assign), _)] if immutable && daily => {
                for stmt in prefix {
                    match stmt {
                        Stmt::Local(local)
                            if let Pat::Ident(binding) = &local.pat
                                && binding.mutability.is_none()
                                && let Some(init) = &local.init
                                && init.diverge.is_none() =>
                        {
                            effects.visit_expr(&init.expr)
                        }
                        _ => None?,
                    }
                }
                effects.visit_expr(&assign.right);
                field(&assign.left)
            }
            _ => None,
        }?;
        (effects.write.is_none() && !effects.dynamic && !effects.fields.contains(target))
            .then(|| target.clone())
    }

    pub fn helper(&self, method: &ImplItemFn) -> bool {
        self.helpers.contains_key(&method.sig.ident)
    }

    pub fn plan(&mut self, method: &mut ImplItemFn, owner: &Type) -> Result<Option<TokenStream>> {
        let mut inline = Inline {
            helpers: &self.helpers,
            parameters: &method.sig,
            active: BTreeSet::new(),
            error: None,
        };
        inline.visit_block_mut(&mut method.block);
        if let Some(error) = inline.error {
            Err(error)?;
        }
        if matches!(method.sig.output, ReturnType::Default) {
            match self.computed(method) {
                Some(current) => {
                    self.available.retain(|cached| {
                        cached.target != current.target
                            && !cached.dependencies.contains(&current.target)
                    });
                    if let [Stmt::Expr(Expr::Assign(assign), _)] = method.block.stmts.as_mut_slice()
                    {
                        Reuse(&self.available).visit_expr_mut(&mut assign.right);
                    }
                    if current.worth_storing() {
                        self.available.push(current);
                    }
                }
                None => self.available.clear(),
            }
        }
        let tracked = self
            .computed(method)
            .map(|mut value| {
                value.dependencies.insert(value.target);
                value.dependencies
            })
            .or_else(|| Self::summary(method, owner).map(|name| BTreeSet::from([name])));
        Ok(tracked.map(|targets| {
            let fields = targets.into_iter();
            quote!(vec![#(::bad_econ_core::table::ColumnId {
                table: <#owner as ::bad_econ_core::table::TableName>::NAME,
                name: stringify!(#fields),
            }),*])
        }))
    }
}
