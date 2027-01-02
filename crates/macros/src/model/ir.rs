pub(super) mod flow;
mod helper;
pub(super) use helper::{Functions, Helper};
pub(super) mod execution;
pub(super) use execution::Execution;
mod sequence;
pub(super) use sequence::{Delegation, Plan, Sequence, Step};
mod scope;
pub(super) use scope::{Arm, Scope};
mod adapter;
pub(super) use adapter::{Adapter, Cursor};
pub(super) mod chain;
pub(super) mod ordered;
mod pipeline;
pub(super) use pipeline::{Method, Pipeline};
mod mutation;
pub(super) use mutation::Mutation;
mod query;
pub(super) use query::{Query, Reads};
mod block;
pub(super) mod row;
pub(super) use block::{Program, Target, references};
mod aggregate;
pub(super) use aggregate::{Aggregate, Relation, member};
mod number;
pub(super) use number::Scalar;
use std::collections::{BTreeMap, BTreeSet};
use syn::{
    BinOp, Expr, Ident, Member,
    visit::{self, Visit},
};

pub(super) fn assignment(op: &syn::BinOp) -> bool {
    matches!(
        op,
        syn::BinOp::AddAssign(_)
            | syn::BinOp::SubAssign(_)
            | syn::BinOp::MulAssign(_)
            | syn::BinOp::DivAssign(_)
            | syn::BinOp::RemAssign(_)
            | syn::BinOp::ShlAssign(_)
            | syn::BinOp::ShrAssign(_)
            | syn::BinOp::BitOrAssign(_)
            | syn::BinOp::BitAndAssign(_)
            | syn::BinOp::BitXorAssign(_)
    )
}

#[derive(Default)]
pub(super) struct Symbols {
    pub rows: BTreeSet<Ident>,
    pub fields: BTreeMap<Ident, Scalar>,
    pub helpers: BTreeMap<Ident, Helper>,
    pub functions: Functions,
}

impl Symbols {
    pub fn inline(fields: BTreeMap<Ident, Scalar>) -> Self {
        Self {
            rows: BTreeSet::from([Ident::new("self", proc_macro2::Span::call_site())]),
            fields,
            ..Self::default()
        }
    }

    pub fn field<'a>(&self, expr: &'a Expr) -> Option<&'a Ident> {
        match expr {
            Expr::Field(f)
                if let Expr::Path(path) = &*f.base
                    && self.rows.contains(path.path.get_ident()?)
                    && let Member::Named(name) = &f.member =>
            {
                Some(name)
            }
            _ => None,
        }
    }

    pub fn methods<'a>(&mut self, methods: impl Iterator<Item = &'a syn::ImplItemFn> + Clone) {
        let mut count = None;
        while count != Some(self.helpers.len()) {
            count = Some(self.helpers.len());
            for method in methods.clone() {
                if !self.helpers.contains_key(&method.sig.ident)
                    && let Some(summary) = Helper::summarize(self, &method.sig, &method.block)
                {
                    self.helpers.insert(method.sig.ident.clone(), summary);
                }
            }
        }
    }

    pub fn lower<'a>(&'a self, expr: &'a Expr) -> Value<'a> {
        Value::lower(self, &Scope::default(), expr)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Effect {
    Pure,
    Checked,
    Dynamic,
    Write,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Call {
    Iterator,
    Action,
    Read,
    Opaque,
}

impl Call {
    pub fn of(method: &Ident) -> Self {
        match method.to_string().as_str() {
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
            | "cancel"
            | "list"
            | "emit" => Self::Action,
            _ if matches!(
                Method::of(method),
                Method::Source | Method::Adapter | Method::Terminal
            ) =>
            {
                Self::Iterator
            }
            "len" | "index" | "row" | "index_or" | "key_or" | "found" | "shortest_path"
            | "max_flow" | "component" | "reachable" => Self::Read,
            _ => Self::Opaque,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Op<'a> {
    Literal,
    Name(&'a Ident),
    Load(&'a Ident),
    Project,
    Helper(&'a Helper),
    Call(Call),
    Cast,
    Binary(&'a BinOp),
    Unary,
    Index,
    Closure,
    Range,
    Group,
    Branch,
    Block,
    Match,
    Loop,
    Store(Mutation<'a>),
    Control,
    Opaque,
}

impl<'a> Op<'a> {
    fn of(symbols: &'a Symbols, expr: &'a Expr) -> Self {
        match expr {
            Expr::Lit(_) => Self::Literal,
            Expr::Path(path) if let Some(name) = path.path.get_ident() => Self::Name(name),
            Expr::Field(_) => symbols.field(expr).map_or(Self::Project, Self::Load),
            _ if let Some(write) = Mutation::of(expr) => Self::Store(write),
            Expr::MethodCall(call) => {
                let on_self = matches!(&*call.receiver,Expr::Path(p) if p.path.is_ident("self"));
                match Call::of(&call.method) {
                    _ if on_self
                        && call.turbofish.is_none()
                        && let Some(helper) = symbols.helpers.get(&call.method)
                        && call.args.len() == helper.arity =>
                    {
                        Self::Helper(helper)
                    }
                    _ if on_self && call.method != "index" => Self::Call(Call::Opaque),
                    kind => Self::Call(kind),
                }
            }
            Expr::Call(call)
                if let Expr::Path(path) = &*call.func
                    && path.qself.is_none()
                    && let Some(helper) =
                        symbols.functions.resolve(&path.path, call.args.len()) =>
            {
                Self::Helper(helper)
            }
            Expr::Call(_) => Self::Call(Call::Opaque),
            Expr::Binary(b) => Self::Binary(&b.op),
            Expr::Cast(_) => Self::Cast,
            Expr::Unary(u) if !matches!(u.op, syn::UnOp::Deref(_)) => Self::Unary,
            Expr::Paren(_) | Expr::Group(_) => Self::Group,
            Expr::Index(_) => Self::Index,
            Expr::Closure(_) => Self::Closure,
            Expr::Range(_) => Self::Range,
            Expr::If(_) => Self::Branch,
            Expr::Block(_) => Self::Block,
            Expr::Match(_) => Self::Match,
            Expr::ForLoop(_) | Expr::While(_) | Expr::Loop(_) => Self::Loop,
            Expr::Return(_) | Expr::Macro(_) | Expr::Break(_) | Expr::Continue(_) => Self::Control,
            _ => Self::Opaque,
        }
    }

    fn cost(self) -> usize {
        match self {
            Self::Index => 8,
            Self::Helper(h) => h.cost,
            Self::Call(_) => 4,
            Self::Load(_) | Self::Project | Self::Binary(_) | Self::Cast => 1,
            _ => 0,
        }
    }

    fn effect(self) -> Effect {
        match self {
            Self::Store(_) => Effect::Write,
            Self::Control
            | Self::Opaque
            | Self::Call(Call::Opaque)
            | Self::Match
            | Self::Loop
            | Self::Branch
            | Self::Block => Effect::Dynamic,
            Self::Binary(BinOp::Div(_) | BinOp::Rem(_))
            | Self::Index
            | Self::Call(_)
            | Self::Range
            | Self::Closure
            | Self::Project => Effect::Checked,
            Self::Helper(h) => h.effect,
            _ => Effect::Pure,
        }
    }
}

pub(super) struct Value<'a> {
    pub source: &'a Expr,
    pub op: Op<'a>,
    pub inputs: Vec<Value<'a>>,
    pub scalar: Scalar,
    pub effect: Effect,
    pub cost: usize,
}

struct Operands<'a, 'b> {
    symbols: &'a Symbols,
    locals: &'b Scope,
    inputs: Vec<Value<'a>>,
}

impl<'a> Operands<'a, '_> {
    fn block(&mut self, block: &'a syn::Block, mut scope: Scope) {
        for stmt in &block.stmts {
            let mut step = Operands {
                symbols: self.symbols,
                locals: &scope,
                inputs: Vec::new(),
            };
            step.visit_stmt(stmt);
            let inputs = step.inputs;
            if let syn::Stmt::Local(local) = stmt {
                let scalar = match (&local.init, inputs.as_slice()) {
                    (Some(init), [value]) if init.diverge.is_none() => value.scalar,
                    _ => Scalar::Unknown,
                };
                scope.bind(&local.pat, scalar);
            }
            self.inputs.extend(inputs);
        }
    }
}

impl<'a> Visit<'a> for Operands<'a, '_> {
    fn visit_expr(&mut self, expr: &'a Expr) {
        self.inputs
            .push(Value::lower(self.symbols, self.locals, expr));
    }

    fn visit_block(&mut self, block: &'a syn::Block) {
        self.block(block, self.locals.clone());
    }

    fn visit_expr_if(&mut self, branch: &'a syn::ExprIf) {
        self.visit_expr(&branch.cond);
        self.block(
            &branch.then_branch,
            self.locals.arm(&branch.cond, Arm::Then),
        );
        if let Some((_, other)) = &branch.else_branch {
            let scope = self.locals.arm(&branch.cond, Arm::Else);
            self.inputs.push(Value::lower(self.symbols, &scope, other));
        }
    }

    fn visit_expr_for_loop(&mut self, walk: &'a syn::ExprForLoop) {
        self.visit_expr(&walk.expr);
        self.block(&walk.body, self.locals.iteration(walk));
    }

    fn visit_expr_closure(&mut self, closure: &'a syn::ExprClosure) {
        let mut scope = self.locals.clone();
        for pat in &closure.inputs {
            scope.bind(pat, Scalar::Unknown);
        }
        self.inputs
            .push(Value::lower(self.symbols, &scope, &closure.body));
    }

    fn visit_arm(&mut self, arm: &'a syn::Arm) {
        let mut scope = self.locals.clone();
        scope.bind(&arm.pat, Scalar::Unknown);
        if let Some((_, guard)) = &arm.guard {
            self.inputs.push(Value::lower(self.symbols, &scope, guard));
        }
        self.inputs
            .push(Value::lower(self.symbols, &scope, &arm.body));
    }
}

impl<'a> Value<'a> {
    pub fn lower(symbols: &'a Symbols, locals: &Scope, source: &'a Expr) -> Self {
        let op = Op::of(symbols, source);
        let mut operands = Operands {
            symbols,
            locals,
            inputs: Vec::new(),
        };
        visit::visit_expr(&mut operands, source);
        let inputs = operands.inputs;
        let base = match source {
            Expr::If(branch)
                if branch.else_branch.is_some() && block::expression(&branch.then_branch) =>
            {
                Effect::Checked
            }
            Expr::Block(body) if body.label.is_none() && block::expression(&body.block) => {
                Effect::Checked
            }
            _ => op.effect(),
        };
        let arguments = match op {
            Op::Helper(_) => &inputs[1..],
            _ => inputs.as_slice(),
        };
        let effect = arguments.iter().fold(base, |e, v| e.max(v.effect));
        let cost = inputs
            .iter()
            .fold(op.cost(), |c, v| c.saturating_add(v.cost));
        let scalar = match op {
            Op::Name(name) => locals.get(name),
            Op::Load(name) => symbols.fields.get(name).copied().unwrap_or_default(),
            Op::Helper(h) => h.specialize(arguments.iter().map(|v| v.scalar)),
            _ => Scalar::infer(source, &inputs),
        };
        Self {
            source,
            op,
            inputs,
            scalar,
            effect,
            cost,
        }
    }

    pub fn peak_words(&self) -> usize {
        let mut retained = 0;
        let mut peak = self.scalar.words();
        for child in &self.inputs {
            peak = peak.max(retained + child.peak_words());
            retained += child.scalar.words();
        }
        peak
    }

    pub fn walk(&self, visit: &mut impl FnMut(&Self)) {
        visit(self);
        for child in &self.inputs {
            child.walk(visit);
        }
    }

    pub fn columns(&self) -> BTreeSet<Ident> {
        let mut fields = BTreeSet::new();
        self.walk(&mut |value| match value.op {
            Op::Load(name) => {
                fields.insert(name.clone());
            }
            Op::Helper(h) => fields.extend(h.columns.iter().cloned()),
            _ => (),
        });
        fields
    }

    pub fn closed(&self) -> bool {
        self.closed_over(&BTreeSet::new())
    }

    pub(in crate::model) fn closed_over(&self, bindings: &BTreeSet<Ident>) -> bool {
        match self.op {
            Op::Name(name) => bindings.contains(name),
            Op::Literal | Op::Load(_) => true,
            Op::Helper(_) => self
                .inputs
                .iter()
                .skip(1)
                .all(|arg| arg.closed_over(bindings)),
            Op::Branch
                if let Expr::If(branch) = self.source
                    && let [test, yes @ .., no] = &self.inputs[..] =>
            {
                branch.else_branch.is_some()
                    && test.closed_over(bindings)
                    && block::closed(&branch.then_branch, yes, bindings)
                    && no.closed_over(bindings)
            }
            Op::Block
                if let Expr::Block(body) = self.source
                    && body.label.is_none() =>
            {
                block::closed(&body.block, &self.inputs, bindings)
            }
            Op::Group | Op::Unary | Op::Binary(_) | Op::Cast => {
                self.inputs.iter().all(|input| input.closed_over(bindings))
            }
            _ => false,
        }
    }

    pub fn fixed_columns(&self) -> Option<BTreeSet<Ident>> {
        self.closed().then(|| self.columns())
    }
}
