use super::population::{self, Population};
mod graph;
mod group;
pub(super) use group::Group;
mod layout;
pub(super) use layout::Layout;
mod scalar;
mod shared;
pub(super) use graph::Graph;
pub(super) use scalar::named;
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
                | "all" | "find" | "last" | "max_by" | "min_by" | "min_by_key" | "max_by_key"
                | "index_or" | "key_or" | "found" | "join" | "join_by" | "semi_join_by"
                | "anti_join_by" | "sort_by_key" | "flat_map" | "shortest_path" | "max_flow"
                | "component" | "reachable" => (),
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
    receivers: BTreeSet<Ident>,
    settings: BTreeSet<Ident>,
    scalars: BTreeMap<Ident, ImplItemFn>,
    helpers: BTreeMap<Ident, ImplItemFn>,
    pure: BTreeMap<Ident, BTreeSet<Ident>>,
    available: Vec<Computed>,
}

enum Target {
    Local(Ident),
    Field(Ident),
}

#[derive(Default)]
struct Names(BTreeSet<Ident>);

impl<'ast> Visit<'ast> for Names {
    fn visit_expr_path(&mut self, path: &'ast syn::ExprPath) {
        self.0.extend(path.path.get_ident().cloned());
    }
}

struct Computed {
    value: Expr,
    parameters: Vec<FnArg>,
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

struct Reuse<'a> {
    available: &'a [Computed],
    parameters: &'a [FnArg],
}

impl VisitMut for Reuse<'_> {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        let cached = self.available.iter().rev().find(|cached| {
            (cached.parameters.is_empty() || cached.parameters == self.parameters)
                && cached.value == *expr
        });
        match cached {
            Some(cached) => {
                let field = &cached.target;
                *expr = parse_quote!(self.#field);
            }
            None => visit_mut::visit_expr_mut(self, expr),
        }
    }

    fn visit_expr_closure_mut(&mut self, _: &mut syn::ExprClosure) {}
}

struct Derivation {
    outputs: BTreeSet<Ident>,
    inputs: BTreeSet<Ident>,
}

fn local(stmt: &Stmt) -> Option<&syn::LocalInit> {
    match stmt {
        Stmt::Local(binding)
            if let Pat::Ident(name) = &binding.pat
                && name.mutability.is_none()
                && name.subpat.is_none()
                && name.by_ref.is_none() =>
        {
            binding.init.as_ref().filter(|init| init.diverge.is_none())
        }
        _ => None,
    }
}

impl Optimizer {
    pub fn new(block: &ItemImpl, settings: &BTreeSet<Ident>) -> Self {
        let mut plan = Self {
            receivers: BTreeSet::from([Ident::new("self", proc_macro2::Span::call_site())]),
            settings: settings.clone(),
            ..Self::default()
        };
        let helpers = block.items.iter().filter_map(|item| match item {
            ImplItem::Fn(method)
                if matches!(method.sig.output, ReturnType::Type(..))
                    && method
                        .sig
                        .receiver()
                        .is_some_and(|r| r.reference.is_some() && r.mutability.is_none())
                    && method.attrs.iter().all(|a| a.path().is_ident("doc")) =>
            {
                Some(method)
            }
            _ => None,
        });
        for method in helpers.clone().filter(|method| method.sig.inputs.len() > 1) {
            if method
                .sig
                .inputs
                .iter()
                .skip(1)
                .all(|arg| slice(arg).is_some())
            {
                plan.helpers
                    .insert(method.sig.ident.clone(), method.clone());
            }
        }
        let mut count = None;
        while count != Some(plan.pure.len()) {
            count = Some(plan.pure.len());
            for method in helpers
                .clone()
                .filter(|method| method.sig.inputs.len() == 1)
            {
                if let Some(fields) = expression(&method.block).and_then(|value| plan.reads(value))
                {
                    plan.pure.insert(method.sig.ident.clone(), fields);
                    plan.scalars
                        .entry(method.sig.ident.clone())
                        .or_insert_with(|| method.clone());
                }
            }
        }
        plan
    }

    fn column<'a>(&self, expr: &'a Expr) -> Option<&'a Ident> {
        match expr {
            Expr::Field(f)
                if let Expr::Path(path) = &*f.base
                    && self.receivers.contains(path.path.get_ident()?)
                    && let Member::Named(name) = &f.member =>
            {
                Some(name)
            }
            _ => None,
        }
    }

    fn reads(&self, value: &Expr) -> Option<BTreeSet<Ident>> {
        match value {
            Expr::Lit(_) => Some(BTreeSet::new()),
            Expr::Field(_) => Some(BTreeSet::from([self.column(value)?.clone()])),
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

    fn derivation(&self, method: &ImplItemFn, owner: &Type) -> Option<Derivation> {
        let immutable = method.sig.inputs.iter().skip(1).all(|arg| match arg {
            FnArg::Typed(input) if let Type::Path(path) = &*input.ty => path
                .path
                .get_ident()
                .is_some_and(|name| self.settings.contains(name)),
            _ => slice(arg).is_some_and(|ty| ty != owner),
        });
        let daily = method.attrs.iter().all(|attr| attr.path().is_ident("doc"));
        (immutable && daily && matches!(method.sig.output, ReturnType::Default)).then_some(())?;
        let mut inputs = BTreeSet::new();
        let mut outputs = BTreeSet::new();
        for stmt in &method.block.stmts {
            let value = match stmt {
                Stmt::Expr(Expr::Assign(assign), _) => &assign.right,
                _ => &local(stmt)?.expr,
            };
            let reads = self.reads(value).or_else(|| {
                let mut effects = Effects::default();
                effects.visit_expr(value);
                (effects.write.is_none() && !effects.dynamic).then_some(effects.fields)
            })?;
            inputs.extend(reads.difference(&outputs).cloned());
            if let Stmt::Expr(Expr::Assign(assign), _) = stmt {
                let target = field(&assign.left)?;
                (!inputs.contains(target) && outputs.insert(target.clone())).then_some(())?;
            }
        }
        (!outputs.is_empty()).then_some(Derivation { inputs, outputs })
    }

    fn reuse(&mut self, method: &mut ImplItemFn, graph: &Derivation) {
        self.available.retain(|cached| {
            !graph.outputs.contains(&cached.target)
                && cached.dependencies.is_disjoint(&graph.outputs)
        });
        let parameters = method
            .sig
            .inputs
            .iter()
            .skip(1)
            .cloned()
            .collect::<Vec<_>>();
        let mut locals = BTreeMap::<Ident, Expr>::new();
        let mut temporary = Vec::<(Expr, Ident)>::new();
        let mut outputs = Vec::new();
        for stmt in &mut method.block.stmts {
            let (value, target) = match stmt {
                Stmt::Local(binding) => {
                    let Pat::Ident(name) = &binding.pat else {
                        continue;
                    };
                    let init = binding.init.as_mut().expect("derived binding");
                    (&mut *init.expr, Target::Local(name.ident.clone()))
                }
                Stmt::Expr(Expr::Assign(assign), _) => {
                    let column = field(&assign.left).expect("derived output").clone();
                    (&mut *assign.right, Target::Field(column))
                }
                _ => continue,
            };
            let original = match &*value {
                Expr::Path(path) => path
                    .path
                    .get_ident()
                    .and_then(|name| locals.get(name))
                    .cloned(),
                _ => None,
            }
            .unwrap_or_else(|| value.clone());
            let mut names = Names::default();
            names.visit_expr(&original);
            let closed = !locals.keys().any(|name| names.0.contains(name));
            let reads = self.reads(&original);
            let mut rewrite = Reuse {
                available: &self.available,
                parameters: &parameters,
            };
            if closed {
                rewrite.visit_expr_mut(value);
            }
            match target {
                Target::Local(name) => {
                    if closed
                        && !locals.contains_key(&name)
                        && matches!(original, Expr::MethodCall(_) | Expr::Binary(_))
                    {
                        match temporary.iter().find(|(expr, _)| *expr == original) {
                            Some((_, prior)) => *value = parse_quote!(#prior),
                            None => temporary.push((original.clone(), name.clone())),
                        }
                    }
                    temporary.retain(|(_, prior)| *prior != name || !locals.contains_key(&name));
                    locals.insert(name, original);
                }
                Target::Field(target) => {
                    let computed = Computed {
                        value: original,
                        target,
                        parameters: match &reads {
                            Some(_) => Vec::new(),
                            None => parameters.clone(),
                        },
                        dependencies: reads.unwrap_or_else(|| graph.inputs.clone()),
                    };
                    if closed
                        && computed.worth_storing()
                        && computed.dependencies.is_disjoint(&graph.outputs)
                    {
                        outputs.push(computed);
                    }
                }
            }
        }
        self.available.extend(outputs);
    }

    pub fn helper(&self, method: &ImplItemFn) -> bool {
        self.helpers.contains_key(&method.sig.ident)
    }

    fn expand(&self, method: &mut ImplItemFn) -> Result<()> {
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
        Ok(())
    }

    fn plan(&mut self, method: &mut ImplItemFn, owner: &Type) -> Option<Derivation> {
        match self.derivation(method, owner) {
            Some(graph) => {
                self.reuse(method, &graph);
                self.derivation(method, owner)
            }
            None => {
                if matches!(method.sig.output, ReturnType::Default) {
                    self.available.clear();
                }
                None
            }
        }
    }
}

impl Optimizer {
    fn stage_costs(&self, method: &ImplItemFn, owner: &Type) -> Option<Vec<usize>> {
        const SPLIT_AT: usize = 48;
        (method.block.stmts.len() > 1).then_some(())?;
        let costs = method
            .block
            .stmts
            .iter()
            .map(|stmt| {
                let Stmt::Expr(Expr::Assign(assign), _) = stmt else {
                    None?
                };
                Some(3 + super::query::expression_cost(&assign.right))
            })
            .collect::<Option<Vec<_>>>()?;
        (costs.iter().sum::<usize>() > SPLIT_AT).then_some(())?;
        self.derivation(method, owner)?;
        method.block.stmts.iter().all(|stmt| {
            matches!(stmt,Stmt::Expr(Expr::Assign(assign),_) if self.reads(&assign.right).is_some())
        }).then_some(costs)
    }

    fn partition(&self, block: &mut ItemImpl) {
        const STAGE_BUDGET: usize = 32;
        let mut stages = Vec::new();
        for item in std::mem::take(&mut block.items) {
            match item {
                ImplItem::Fn(mut method)
                    if let Some(costs) = self.stage_costs(&method, &block.self_ty) =>
                {
                    let mut work = 0;
                    let mut groups = vec![Vec::new()];
                    for (stmt, cost) in std::mem::take(&mut method.block.stmts)
                        .into_iter()
                        .zip(costs)
                    {
                        if work > 0 && work + cost > STAGE_BUDGET {
                            groups.push(Vec::new());
                            work = 0;
                        }
                        groups.last_mut().expect("first stage").push(stmt);
                        work += cost;
                    }
                    for (at, group) in groups.into_iter().enumerate() {
                        let mut part = method.clone();
                        if at > 0 {
                            part.sig.ident = quote::format_ident!(
                                "{}_part_{at}",
                                method.sig.ident,
                                span = method.sig.ident.span()
                            );
                        }
                        part.block.stmts = group;
                        stages.push(ImplItem::Fn(part));
                    }
                }
                item => stages.push(item),
            }
        }
        block.items = stages;
    }
}
