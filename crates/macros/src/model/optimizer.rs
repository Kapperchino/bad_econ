use super::{
    ir::{Effect, Functions, Program, Scalar, Symbols, Target as Store},
    population::{self, Population},
};
mod graph;
mod group;
pub(super) use group::Group;
mod layout;
pub(super) use layout::Layout;
mod projection;
pub(super) use projection::project;
mod scalar;
mod shared;
pub(super) use graph::{Contributions, Graph, Total};
pub(super) use scalar::named;
use std::collections::{BTreeMap, BTreeSet};
use syn::{
    Block, Error, Expr, FnArg, Ident, ImplItem, ImplItemFn, ItemImpl, Member, Pat, Result,
    ReturnType, Stmt, Type, parse_quote,
    visit::Visit,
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
        if Symbols::default().lower(&value).effect == Effect::Write {
            Err(Error::new_spanned(
                &value,
                "population calculations must be read-only",
            ))?;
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
    symbols: Symbols,
    settings: BTreeSet<Ident>,
    helpers: BTreeMap<Ident, ImplItemFn>,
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

    fn visit_block_mut(&mut self, block: &mut Block) {
        if block
            .stmts
            .iter()
            .all(|stmt| matches!(stmt, Stmt::Expr(_, _)))
        {
            visit_mut::visit_block_mut(self, block);
        }
    }

    fn visit_expr_closure_mut(&mut self, _: &mut syn::ExprClosure) {}
}

struct Derived<'a> {
    signature: &'a syn::Signature,
    program: Program<'a>,
    summary: Derivation,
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
    pub fn new(
        block: &ItemImpl,
        settings: &BTreeSet<Ident>,
        fields: BTreeMap<Ident, Scalar>,
        functions: &Functions,
    ) -> Self {
        let mut plan = Self {
            symbols: Symbols {
                functions: functions.clone(),
                ..Symbols::inline(fields)
            },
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
        plan.symbols.methods(helpers);
        plan
    }

    fn reads(&self, value: &Expr) -> Option<BTreeSet<Ident>> {
        self.symbols.lower(value).fixed_columns()
    }

    fn derivation<'a>(&'a self, method: &'a ImplItemFn, owner: &Type) -> Option<Derived<'a>> {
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
        let program = Program::lower(&self.symbols, &method.block);
        for step in &program.steps {
            let value = step.value.as_ref()?;
            (value.effect < Effect::Dynamic).then_some(())?;
            inputs.extend(value.columns().difference(&outputs).cloned());
            match step.target {
                Store::Column(target) => {
                    (!inputs.contains(target) && outputs.insert(target.clone())).then_some(())?;
                }
                Store::Local(_) => (),
                Store::Other | Store::Result => None?,
            }
        }
        (!outputs.is_empty()).then_some(Derived {
            signature: &method.sig,
            program,
            summary: Derivation { inputs, outputs },
        })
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

    fn plan<'a>(&'a mut self, method: &'a mut ImplItemFn, owner: &Type) -> Option<Derived<'a>> {
        match self
            .derivation(method, owner)
            .map(|derived| derived.summary)
        {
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

#[derive(Default)]
struct StageCost {
    statements: usize,
    work: usize,
    columns: BTreeMap<Ident, usize>,
    peak: usize,
}

impl StageCost {
    fn add(&mut self, next: &Self) {
        self.statements += next.statements;
        self.work += next.work;
        self.columns.extend(next.columns.clone());
        self.peak = self.peak.max(next.peak);
    }

    fn pressure(&self) -> usize {
        self.columns.values().sum::<usize>() + self.peak
    }

    fn crowded(&self, next: &Self) -> bool {
        let additional = next
            .columns
            .iter()
            .filter(|(name, _)| !self.columns.contains_key(*name))
            .map(|(_, width)| width)
            .sum::<usize>();
        self.columns.values().sum::<usize>() + additional + self.peak.max(next.peak) > 24
    }
}

impl Optimizer {
    fn stage_costs(&self, method: &ImplItemFn, owner: &Type) -> Option<Vec<StageCost>> {
        (method.block.stmts.len() > 1).then_some(())?;
        let mut total = StageCost::default();
        let steps = self.derivation(method, owner)?.program.steps;
        let mut last = BTreeMap::new();
        for (at, step) in steps.iter().enumerate() {
            step.value.as_ref()?.walk(&mut |value| {
                if let super::ir::Op::Name(name) = value.op {
                    last.insert(name.clone(), at);
                }
            });
        }
        let mut defined = BTreeSet::new();
        let mut live = BTreeMap::new();
        let mut costs = Vec::new();
        let mut chunk = StageCost::default();
        for (at, step) in steps.into_iter().enumerate() {
            let rhs = step.value?;
            rhs.closed_over(&defined).then_some(())?;
            let retained = live.values().sum::<usize>();
            chunk.peak = chunk.peak.max(retained + rhs.peak_words());
            chunk.work += rhs.cost;
            chunk.statements += 1;
            let mut columns = rhs.columns();
            match step.target {
                Store::Column(name) => {
                    chunk.work += 3;
                    columns.insert(name.clone());
                }
                Store::Local(name) => {
                    defined.insert(name.clone()).then_some(())?;
                    live.insert(name.clone(), rhs.scalar.words());
                }
                _ => None?,
            }
            for field in columns {
                let width = self.symbols.fields.get(&field).copied()?.words();
                chunk.columns.insert(field, width);
            }
            live.retain(|name, _| last.get(name).is_some_and(|end| *end > at));
            if live.is_empty() && matches!(step.target, Store::Column(_)) {
                total.add(&chunk);
                costs.push(std::mem::take(&mut chunk));
            }
        }
        (chunk.statements == 0 && costs.len() > 1).then_some(())?;
        (total.work > 48 || total.pressure() > 24).then_some(costs)
    }

    fn partial_stores(&self, method: &mut ImplItemFn) {
        method.block.stmts = std::mem::take(&mut method.block.stmts)
            .into_iter()
            .filter_map(|stmt| match &stmt {
                Stmt::Expr(Expr::Assign(assignment), _)
                    if assignment.attrs.is_empty()
                        && let Some(name) = field(&assignment.left)
                        && self
                            .symbols
                            .fields
                            .get(name)
                            .is_some_and(|kind| *kind != Scalar::Unknown) =>
                {
                    match &*assignment.right {
                        Expr::If(branch)
                            if branch.attrs.is_empty()
                                && let Some((_, other)) = &branch.else_branch
                                && let Expr::Block(identity) = &**other
                                && identity.attrs.is_empty()
                                && identity.label.is_none()
                                && expression(&identity.block) == Some(&assignment.left) =>
                        {
                            let guard = &branch.cond;
                            let changed = &branch.then_branch;
                            Some(parse_quote!(if #guard { self.#name = #changed; }))
                        }
                        unchanged if field(unchanged) == Some(name) => None,
                        _ => Some(stmt),
                    }
                }
                _ => Some(stmt),
            })
            .collect();
    }

    fn guarded(&self, method: &ImplItemFn, owner: &Type) -> Option<[ImplItemFn; 2]> {
        let [Stmt::Expr(Expr::If(branch), _)] = method.block.stmts.as_slice() else {
            None?
        };
        let Expr::Block(other) = &*branch.else_branch.as_ref()?.1 else {
            None?
        };
        (method.sig.inputs.len() == 1
            && branch.attrs.is_empty()
            && other.attrs.is_empty()
            && other.label.is_none())
        .then_some(())?;
        let test = self.symbols.lower(&branch.cond);
        let watched = test.fixed_columns()?;
        (test.effect == Effect::Pure && !watched.is_empty()).then_some(())?;
        let cost = |block: &Block| {
            let mut arm = method.clone();
            arm.block = block.clone();
            let derived = self.derivation(&arm, owner)?;
            derived
                .summary
                .outputs
                .is_disjoint(&watched)
                .then_some(())?;
            derived.program.steps.iter().try_fold(0usize, |work, step| {
                let value = step.value.as_ref()?;
                (value.effect == Effect::Pure && value.closed()).then_some(work + value.cost)
            })
        };
        let left = cost(&branch.then_branch)?;
        let right = cost(&other.block)?;
        (left.max(right) >= 48 && left.max(right) >= 4 * (left.min(right) + test.cost))
            .then_some(())?;
        let mut yes = method.clone();
        let mut no = method.clone();
        let cond = &branch.cond;
        let body = &branch.then_branch;
        let otherwise = &other.block;
        yes.block = parse_quote!({ if #cond #body });
        no.block = parse_quote!({ if !(#cond) #otherwise });
        no.sig.ident = quote::format_ident!("{}_otherwise", method.sig.ident);
        Some([yes, no])
    }

    fn partition(&self, block: &mut ItemImpl) {
        const STAGE_BUDGET: usize = 32;
        let mut stages = Vec::new();
        for item in std::mem::take(&mut block.items) {
            match item {
                ImplItem::Fn(method) if let Some(arms) = self.guarded(&method, &block.self_ty) => {
                    stages.extend(arms.into_iter().map(ImplItem::Fn));
                }
                ImplItem::Fn(mut method)
                    if let Some(costs) = self.stage_costs(&method, &block.self_ty) =>
                {
                    let mut stage = StageCost::default();
                    let mut groups = vec![Vec::new()];
                    let mut statements = std::mem::take(&mut method.block.stmts).into_iter();
                    for cost in costs {
                        if stage.work > 0
                            && (stage.work + cost.work > STAGE_BUDGET || stage.crowded(&cost))
                        {
                            groups.push(Vec::new());
                            stage = StageCost::default();
                        }
                        groups
                            .last_mut()
                            .expect("first stage")
                            .extend(statements.by_ref().take(cost.statements));
                        stage.add(&cost);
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
