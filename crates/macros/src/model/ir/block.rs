use super::{Effect, Mutation, Op, Scope, Symbols, Value};
use proc_macro2::TokenTree;
use quote::quote;
use std::collections::BTreeSet;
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

pub(in crate::model) struct Output<'a> {
    pub field: &'a Ident,
    pub expression: &'a Expr,
}

pub(in crate::model) struct Program<'a> {
    pub steps: Vec<Instruction<'a>>,
}

struct Binding<'a> {
    name: &'a Ident,
    value: &'a Expr,
}

fn binding(local: &syn::Local) -> Option<Binding<'_>> {
    let Pat::Ident(id) = &local.pat else { None? };
    let init = local.init.as_ref()?;
    (id.mutability.is_none()
        && id.subpat.is_none()
        && id.by_ref.is_none()
        && local.attrs.is_empty()
        && init.diverge.is_none())
    .then_some(Binding {
        name: &id.ident,
        value: &init.expr,
    })
}

pub(super) fn expression(block: &Block) -> bool {
    matches!(block.stmts.split_last(), Some((Stmt::Expr(_, None), prefix))
        if prefix.iter().all(|stmt| matches!(stmt, Stmt::Local(local) if binding(local).is_some())))
}

pub(super) fn closed(block: &Block, values: &[Value<'_>], outer: &BTreeSet<Ident>) -> bool {
    let mut scope = outer.clone();
    expression(block)
        && values.len() == block.stmts.len()
        && block.stmts.iter().zip(values).all(|(stmt, value)| {
            let closed = value.closed_over(&scope);
            if let Stmt::Local(local) = stmt
                && let Some(binding) = binding(local)
            {
                scope.insert(binding.name.clone());
            }
            closed
        })
}

impl<'a> Instruction<'a> {
    fn lower(symbols: &'a Symbols, locals: &Scope, statement: &'a Stmt) -> Self {
        let (target, rhs) = match statement {
            Stmt::Local(local) if let Some(binding) = binding(local) => {
                (Target::Local(binding.name), Some(binding.value))
            }
            Stmt::Local(local) => (Target::Other, local.init.as_ref().map(|init| &*init.expr)),
            Stmt::Expr(expr, _)
                if let Some(Mutation::Assign { target, value }) = Mutation::of(expr)
                    && let Some(field) = symbols.field(target) =>
            {
                (Target::Column(field), Some(value))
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
        Self::in_scope(symbols, block, Scope::default())
    }

    pub fn in_scope(symbols: &'a Symbols, block: &'a Block, mut locals: Scope) -> Self {
        let steps = block
            .stmts
            .iter()
            .map(|stmt| {
                let step = Instruction::lower(symbols, &locals, stmt);
                if let Stmt::Local(local) = stmt {
                    let scalar = step.value.as_ref().map(|v| v.scalar).unwrap_or_default();
                    locals.bind(&local.pat, scalar);
                }
                step
            })
            .collect();
        Self { steps }
    }

    pub fn output(&self) -> Option<Output<'a>> {
        let (store, locals) = self.steps.split_last()?;
        let Target::Column(field) = store.target else {
            None?
        };
        let value = store.value.as_ref()?;
        let expression = match locals {
            [] => value.source,
            [binding]
                if let Target::Local(id) = binding.target
                    && matches!(value.op, Op::Name(name) if name == id) =>
            {
                binding.value.as_ref()?.source
            }
            _ => None?,
        };
        Some(Output { field, expression })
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
                match (&step.target, &step.value) {
                    (Target::Local(id), Some(value)) => {
                        live.remove(*id);
                        let source = value.source;
                        references(quote!(#source), &mut live);
                    }
                    _ => {
                        let stmt = step.statement;
                        references(quote!(#stmt), &mut live);
                    }
                }
            }
        }
        unused
    }
}
