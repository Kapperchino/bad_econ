use super::{Effect, Scalar, Symbols, Value};
use proc_macro2::TokenTree;
use quote::quote;
use std::collections::{BTreeMap, BTreeSet};
use syn::{Block, Expr, Ident, Pat, Stmt};

pub(in crate::model) enum Target<'a> {
    Local(&'a Ident),
    Column(&'a Ident),
    Result,
    Other,
}

pub(in crate::model) struct Instruction<'a> {
    pub target: Target<'a>,
    pub value: Option<Value<'a>>,
    statement: &'a Stmt,
}

pub(in crate::model) struct Program<'a> {
    pub steps: Vec<Instruction<'a>>,
}

impl<'a> Instruction<'a> {
    fn lower(symbols: &'a Symbols, locals: &BTreeMap<Ident, Scalar>, statement: &'a Stmt) -> Self {
        let (target, rhs) = match statement {
            Stmt::Local(local)
                if let Pat::Ident(id) = &local.pat
                    && id.mutability.is_none()
                    && id.subpat.is_none()
                    && id.by_ref.is_none()
                    && local.attrs.is_empty()
                    && let Some(init) =
                        local.init.as_ref().filter(|init| init.diverge.is_none()) =>
            {
                (Target::Local(&id.ident), Some(&*init.expr))
            }
            Stmt::Expr(Expr::Assign(assign), _)
                if let Some(field) = symbols.field(&assign.left) =>
            {
                (Target::Column(field), Some(&*assign.right))
            }
            Stmt::Expr(expr, None) => (Target::Result, Some(expr)),
            Stmt::Expr(expr, _) => (Target::Other, Some(expr)),
            _ => (Target::Other, None),
        };
        Self {
            target,
            value: rhs.map(|expr| Value::lower(symbols, locals, expr)),
            statement,
        }
    }
}

pub(in crate::model) fn references(tokens: proc_macro2::TokenStream, live: &mut BTreeSet<Ident>) {
    for token in tokens {
        match token {
            TokenTree::Group(group) => references(group.stream(), live),
            TokenTree::Ident(name) => {
                live.insert(name);
            }
            _ => (),
        }
    }
}

impl<'a> Program<'a> {
    pub fn lower(symbols: &'a Symbols, block: &'a Block) -> Self {
        let mut locals = BTreeMap::new();
        let steps = block
            .stmts
            .iter()
            .map(|stmt| {
                let step = Instruction::lower(symbols, &locals, stmt);
                match (&step.target, &step.value) {
                    (Target::Local(name), Some(value)) => {
                        locals.insert((*name).clone(), value.scalar);
                    }
                    (Target::Other, _) => locals.clear(),
                    _ => (),
                }
                step
            })
            .collect();
        Self { steps }
    }

    pub fn eliminate(&self) -> BTreeSet<usize> {
        let mut known = BTreeSet::new();
        let mut unused = BTreeSet::new();
        for (slot, step) in self.steps.iter().enumerate() {
            match (&step.target, &step.value) {
                (Target::Local(id), Some(value))
                    if value.effect == Effect::Pure && value.closed_over(&known) =>
                {
                    known.insert((*id).clone());
                    unused.insert(slot);
                }
                (Target::Local(id), _) => {
                    known.remove(*id);
                }
                (Target::Other, _) => known.clear(),
                _ => (),
            }
        }
        let mut live = BTreeSet::new();
        for (slot, step) in self.steps.iter().enumerate().rev() {
            let dead = matches!(step.target,Target::Local(id) if unused.contains(&slot) && !live.contains(id));
            if !dead {
                unused.remove(&slot);
                let stmt = step.statement;
                references(quote!(#stmt), &mut live);
            }
        }
        unused
    }
}
