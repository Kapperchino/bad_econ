use super::{
    Sources,
    chain::{Chain, Collection, Reduction, closure},
    scan::{Query, Reads},
};
use syn::{BinOp, Expr, Ident, Lit, Local, Pat, Stmt, parse_quote};

pub(super) enum Accumulator {
    Sum32,
    Sum64,
    Any,
    All,
    Minimum,
    Maximum,
}

fn named(expr: &Expr, name: &Ident) -> bool {
    matches!(expr, Expr::Path(path) if path.path.is_ident(name))
}

fn independent(expr: &Expr, name: &Ident) -> bool {
    let read = |expr| independent(expr, name);
    match expr {
        Expr::Path(_) => !named(expr, name),
        Expr::Lit(_) => true,
        Expr::Field(field) => read(&field.base),
        Expr::Index(index) => read(&index.expr) && read(&index.index),
        Expr::Cast(cast) => read(&cast.expr),
        Expr::Paren(paren) => read(&paren.expr),
        Expr::Unary(unary) => read(&unary.expr),
        Expr::Binary(binary) => read(&binary.left) && read(&binary.right),
        Expr::MethodCall(call) => {
            matches!(
                call.method.to_string().as_str(),
                "index" | "row" | "day" | "len" | "count" | "iter" | "at" | "holds"
            ) && read(&call.receiver)
                && call.args.iter().all(read)
        }
        Expr::Call(call) => {
            matches!(&*call.func, Expr::Path(p) if p.path.is_ident("min") || p.path.is_ident("max"))
                && call.args.iter().all(read)
        }
        Expr::Range(range) => {
            range.start.as_deref().is_some_and(read) && range.end.as_deref().is_some_and(read)
        }
        _ => false,
    }
}

enum Seed {
    Zero32,
    Zero64,
    Maximum,
    False,
    True,
}

impl Seed {
    fn of(local: &Local) -> Option<Self> {
        let expr = &*local.init.as_ref()?.expr;
        match expr {
            Expr::Lit(literal) => match &literal.lit {
                Lit::Bool(value) if value.value => Some(Self::True),
                Lit::Bool(_) => Some(Self::False),
                Lit::Int(value) if value.base10_parse::<u64>().ok()? == 0 => match value.suffix() {
                    "u32" => Some(Self::Zero32),
                    "u64" => Some(Self::Zero64),
                    "" => match &local.pat {
                        Pat::Type(ty) => match crate::columns::type_name(&ty.ty).as_str() {
                            "u32" => Some(Self::Zero32),
                            "u64" => Some(Self::Zero64),
                            _ => None,
                        },
                        _ => None,
                    },
                    _ => None,
                },
                _ => None,
            },
            Expr::Path(path) if path.path == syn::parse_quote!(u32::MAX) => Some(Self::Maximum),
            _ => None,
        }
    }

    fn sum(self) -> Option<Accumulator> {
        match self {
            Self::Zero32 => Some(Accumulator::Sum32),
            Self::Zero64 => Some(Accumulator::Sum64),
            _ => None,
        }
    }

    fn update<'a>(self, expr: &'a Expr, name: &Ident) -> Option<(Accumulator, &'a Expr)> {
        match expr {
            Expr::Binary(add)
                if matches!(add.op, BinOp::AddAssign(_)) && named(&add.left, name) =>
            {
                Some((self.sum()?, &add.right))
            }
            Expr::Assign(set) if named(&set.left, name) => match &*set.right {
                Expr::Binary(op) if named(&op.left, name) => match (&op.op, self) {
                    (BinOp::BitOr(_), Self::False) => Some((Accumulator::Any, &op.right)),
                    (BinOp::BitAnd(_), Self::True) => Some((Accumulator::All, &op.right)),
                    (BinOp::Add(_), seed) => Some((seed.sum()?, &op.right)),
                    _ => None,
                },
                Expr::Lit(literal) => match (&literal.lit, self) {
                    (Lit::Bool(value), Self::False) if value.value => {
                        Some((Accumulator::Any, &set.right))
                    }
                    (Lit::Bool(value), Self::True) if !value.value => {
                        Some((Accumulator::All, &set.right))
                    }
                    _ => None,
                },
                Expr::Call(call) if call.args.len() == 2 && named(&call.args[0], name) => {
                    match (&*call.func, self) {
                        (Expr::Path(path), Self::Zero32) if path.path.is_ident("max") => {
                            Some((Accumulator::Maximum, &call.args[1]))
                        }
                        (Expr::Path(path), Self::Maximum) if path.path.is_ident("min") => {
                            Some((Accumulator::Minimum, &call.args[1]))
                        }
                        _ => None,
                    }
                }
                _ => None,
            },
            _ => None,
        }
    }
}

fn collection(sources: &Sources<'_>, walk: &syn::ExprForLoop) -> Option<Collection> {
    let source = match &*walk.expr {
        Expr::Path(path) => parse_quote!(#path.iter()),
        other => other.clone(),
    };
    Collection::read(&source, &|ident| sources.storage(ident))
}

pub(super) fn ordered(sources: &Sources<'_>, walk: &syn::ExprForLoop) -> Option<Query> {
    let collection = collection(sources, walk)?;
    matches!(collection.source, super::Source::Rows(_)).then_some(())?;
    let pat = &walk.pat;
    let body = &walk.body;
    let value = closure(
        &parse_quote!(|#pat| #body),
        collection.storage,
        &["__query_entry"],
    )
    .ok()?;
    Query::each(Chain {
        source: collection.source,
        filters: Vec::new(),
        before_join: Vec::new(),
        adapters: Vec::new(),
        cursor: None,
        ordered: Default::default(),
        candidates: None,
        grouping: None,
        value: Some(value),
        reduction: Reduction::Sequential,
    })
    .ok()
}

pub(super) fn recognize(sources: &Sources<'_>, local: &Local, next: &Stmt) -> Option<Query> {
    let walk = match next {
        Stmt::Expr(Expr::ForLoop(walk), _) => Some(walk),
        _ => None,
    }?;
    let seed = Seed::of(local)?;
    let pat = match &local.pat {
        Pat::Type(ty) => &*ty.pat,
        other => other,
    };
    let binding = match pat {
        Pat::Ident(binding) => Some(binding),
        _ => None,
    }?;
    let name = &binding.ident;
    let pat = &walk.pat;
    (binding.mutability.is_some() && binding.by_ref.is_none()
        && walk.label.is_none() && walk.attrs.is_empty() && local.attrs.is_empty()
        && matches!(&**pat, Pat::Ident(p) if p.ident != *name && p.mutability.is_none() && p.by_ref.is_none())
        && independent(&walk.expr, name) && Reads::accepts(&walk.expr)).then_some(())?;
    let collection = collection(sources, walk)?;
    let bind = |expr: &Expr| {
        (independent(expr, name) && Reads::accepts(expr)).then_some(())?;
        closure(
            &parse_quote!(|#pat| #expr),
            collection.storage,
            &["__query_entry"],
        )
        .ok()
    };
    let mut body = walk.body.stmts.as_slice();
    let mut filters = Vec::new();
    while let [Stmt::Expr(Expr::If(branch), _)] = body {
        branch.else_branch.is_none().then_some(())?;
        filters.push(bind(&branch.cond)?);
        body = branch.then_branch.stmts.as_slice();
    }
    let expr = match body {
        [Stmt::Expr(expr, _)] => Some(expr),
        _ => None,
    }?;
    let (accumulator, value) = seed.update(expr, name)?;
    let chain = Chain {
        source: collection.source,
        filters,
        before_join: Vec::new(),
        adapters: Vec::new(),
        cursor: None,
        ordered: Default::default(),
        candidates: None,
        grouping: None,
        value: Some(bind(value)?),
        reduction: Reduction::Accumulate(accumulator),
    };
    Query::build(name.clone(), sources.indexed(chain)).ok()
}
