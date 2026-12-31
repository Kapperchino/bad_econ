mod block;
pub(super) use block::{Program, Target, references};
mod aggregate;
pub(super) use aggregate::{Aggregate, member};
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
}

pub(super) struct Helper {
    pub result: syn::Type,
    pub columns: BTreeSet<Ident>,
    pub scalar: Scalar,
    pub cost: usize,
    pub effect: Effect,
}

impl Helper {
    pub fn summarize(symbols: &Symbols, body: &syn::Block, result: &syn::Type) -> Option<Self> {
        let program = Program::lower(symbols, body);
        let (last, bindings) = program.steps.split_last()?;
        let mut locals = BTreeSet::new();
        let mut columns = BTreeSet::new();
        let mut cost = 0usize;
        let mut effect = Effect::Pure;
        for binding in bindings {
            let Target::Local(id) = binding.target else {
                None?
            };
            let value = binding.value.as_ref()?;
            value.closed_over(&locals).then_some(())?;
            columns.extend(value.columns());
            cost = cost.saturating_add(value.cost);
            effect = effect.max(value.effect);
            locals.insert(id.clone());
        }
        matches!(last.target, Target::Result).then_some(())?;
        let value = last.value.as_ref()?;
        value.closed_over(&locals).then_some(())?;
        columns.extend(value.columns());
        Some(Self {
            columns,
            result: result.clone(),
            scalar: value.scalar,
            effect: effect.max(value.effect),
            cost: cost.saturating_add(value.cost),
        })
    }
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

    pub fn lower<'a>(&'a self, expr: &'a Expr) -> Value<'a> {
        Value::lower(self, &BTreeMap::new(), expr)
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
            "iter" | "related" | "map" | "filter" | "filter_map" | "take" | "skip"
            | "take_while" | "skip_while" | "sum" | "count" | "any" | "all" | "find" | "last"
            | "max_by" | "min_by" | "min_by_key" | "max_by_key" | "join" | "join_by"
            | "semi_join_by" | "anti_join_by" | "sort_by_key" | "flat_map" => Self::Iterator,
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
    Store,
    Control,
    Opaque,
}

impl<'a> Op<'a> {
    fn of(symbols: &'a Symbols, expr: &'a Expr) -> Self {
        match expr {
            Expr::Lit(_) => Self::Literal,
            Expr::Path(path) if let Some(name) = path.path.get_ident() => Self::Name(name),
            Expr::Field(_) => symbols.field(expr).map_or(Self::Project, Self::Load),
            Expr::MethodCall(call) => {
                let on_self = matches!(&*call.receiver,Expr::Path(p) if p.path.is_ident("self"));
                match Call::of(&call.method) {
                    Call::Action => Self::Store,
                    _ if on_self
                        && call.args.is_empty()
                        && call.turbofish.is_none()
                        && let Some(helper) = symbols.helpers.get(&call.method) =>
                    {
                        Self::Helper(helper)
                    }
                    _ if on_self && call.method != "index" => Self::Call(Call::Opaque),
                    kind => Self::Call(kind),
                }
            }
            Expr::Call(_) => Self::Call(Call::Opaque),
            Expr::Assign(_) => Self::Store,
            Expr::Reference(r) if r.mutability.is_some() => Self::Store,
            Expr::Binary(b) if assignment(&b.op) => Self::Store,
            Expr::Binary(b) => Self::Binary(&b.op),
            Expr::Cast(_) => Self::Cast,
            Expr::Unary(u) if !matches!(u.op, syn::UnOp::Deref(_)) => Self::Unary,
            Expr::Paren(_) | Expr::Group(_) => Self::Group,
            Expr::Index(_) => Self::Index,
            Expr::Closure(_) => Self::Closure,
            Expr::Range(_) => Self::Range,
            Expr::If(_) => Self::Branch,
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
            Self::Store => Effect::Write,
            Self::Control | Self::Opaque | Self::Call(Call::Opaque) | Self::Branch => {
                Effect::Dynamic
            }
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
    locals: &'b BTreeMap<Ident, Scalar>,
    inputs: Vec<Value<'a>>,
}

impl<'a> Visit<'a> for Operands<'a, '_> {
    fn visit_expr(&mut self, expr: &'a Expr) {
        self.inputs
            .push(Value::lower(self.symbols, self.locals, expr));
    }
}

impl<'a> Value<'a> {
    pub fn lower(symbols: &'a Symbols, locals: &BTreeMap<Ident, Scalar>, source: &'a Expr) -> Self {
        let op = Op::of(symbols, source);
        let mut operands = Operands {
            symbols,
            locals,
            inputs: Vec::new(),
        };
        visit::visit_expr(&mut operands, source);
        let inputs = operands.inputs;
        let effect = inputs.iter().fold(op.effect(), |e, v| e.max(v.effect));
        let cost = inputs
            .iter()
            .fold(op.cost(), |c, v| c.saturating_add(v.cost));
        let scalar = match op {
            Op::Name(name) => locals.get(name).copied().unwrap_or_default(),
            Op::Load(name) => symbols.fields.get(name).copied().unwrap_or_default(),
            Op::Helper(h) => h.scalar,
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

    fn closed_over(&self, bindings: &BTreeSet<Ident>) -> bool {
        match self.op {
            Op::Name(name) => bindings.contains(name),
            Op::Literal | Op::Load(_) | Op::Helper(_) => true,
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

pub(super) fn cost(expr: &Expr) -> usize {
    Symbols::default().lower(expr).cost
}
