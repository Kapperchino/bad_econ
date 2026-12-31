use super::{Names, Optimizer, field};
use crate::columns::type_name;
use proc_macro2::{TokenStream, TokenTree};
use quote::{format_ident, quote};
use std::collections::{BTreeMap, BTreeSet};
use syn::{
    BinOp, Block, Expr, Ident, Lit, Pat, Stmt, parse_quote,
    visit::{self, Visit},
    visit_mut::{self, VisitMut},
};

struct Bounded {
    limit: u64,
    narrow: Expr,
}

impl Bounded {
    fn of(expr: &Expr) -> Option<Self> {
        let bound = match expr {
            Expr::Paren(p) => Self::of(&p.expr)?,
            Expr::Lit(lit)
                if let Lit::Int(n) = &lit.lit
                    && n.suffix() == "u64" =>
            {
                let value = n.base10_parse::<u32>().ok()?;
                Self {
                    limit: value.into(),
                    narrow: parse_quote!(#value),
                }
            }
            Expr::Cast(c) if type_name(&c.ty) == "u64" => {
                let input = match &*c.expr {
                    Expr::Paren(p) => &p.expr,
                    _ => &c.expr,
                };
                let limit = Self::limit(input)?;
                Self {
                    limit,
                    narrow: parse_quote!((#input) as u32),
                }
            }
            Expr::Binary(b) => {
                let left = Self::of(&b.left)?;
                let right = Self::of(&b.right)?;
                let op = &b.op;
                let limit = match op {
                    BinOp::Add(_) => left.limit.checked_add(right.limit),
                    BinOp::Mul(_) => left.limit.checked_mul(right.limit),
                    BinOp::BitAnd(_) => Some(left.limit.min(right.limit)),
                    _ => None,
                }?;
                let a = left.narrow;
                let b = right.narrow;
                Self {
                    limit,
                    narrow: parse_quote!((#a) #op (#b)),
                }
            }
            _ => None?,
        };
        (bound.limit <= u32::MAX as u64).then_some(bound)
    }

    fn limit(expr: &Expr) -> Option<u64> {
        match expr {
            Expr::Paren(p) => Self::limit(&p.expr),
            Expr::Binary(b)
                if matches!(b.op, BinOp::BitAnd(_) | BinOp::Rem(_))
                    && let Expr::Lit(lit) = &*b.right
                    && let Lit::Int(n) = &lit.lit
                    && matches!(n.suffix(), "u32" | "u64") =>
            {
                n.base10_parse().ok()
            }
            Expr::Cast(c) => match type_name(&c.ty).as_str() {
                "u32" => Some(u32::MAX as u64),
                "u16" => Some(u16::MAX as u64),
                "u8" => Some(u8::MAX as u64),
                _ => None,
            },
            Expr::Lit(lit) if let Lit::Bool(_) = lit.lit => Some(1),
            _ => None,
        }
    }
}

pub(super) fn fits(expr: &Expr) -> bool {
    Bounded::of(expr).is_some()
}

fn condition(expr: &Expr) -> Option<bool> {
    match expr {
        Expr::Lit(lit) if let Lit::Bool(active) = &lit.lit => Some(active.value),
        Expr::Paren(p) => condition(&p.expr),
        Expr::Unary(u) if matches!(u.op, syn::UnOp::Not(_)) => Some(!condition(&u.expr)?),
        Expr::Binary(b) => match b.op {
            BinOp::And(_) => Some(condition(&b.left)? && condition(&b.right)?),
            BinOp::Or(_) => Some(condition(&b.left)? || condition(&b.right)?),
            BinOp::Eq(_) => Some(condition(&b.left)? == condition(&b.right)?),
            BinOp::Ne(_) => Some(condition(&b.left)? != condition(&b.right)?),
            _ => None,
        },
        _ => None,
    }
}

pub(in crate::model) struct Simplify;

impl VisitMut for Simplify {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match expr {
            Expr::Binary(_) if let Some(bound) = Bounded::of(expr) => {
                let result = bound.narrow;
                *expr = parse_quote!((#result) as u64);
            }
            Expr::If(branch)
                if branch.attrs.is_empty()
                    && let Some(active) = condition(&branch.cond) =>
            {
                let body = &branch.then_branch;
                *expr = match (active, branch.else_branch.take()) {
                    (true, _) => parse_quote!(#body),
                    (false, Some((_, otherwise))) => *otherwise,
                    (false, None) => parse_quote!({}),
                };
                self.visit_expr_mut(expr);
            }
            _ => visit_mut::visit_expr_mut(self, expr),
        }
    }
}

enum Scope {
    Statements,
    Loop,
}

struct Region<'a> {
    optimizer: &'a Optimizer,
    written: BTreeSet<Ident>,
    seen: Vec<Expr>,
    shared: Vec<Expr>,
    bindings: Vec<Stmt>,
    held: BTreeMap<usize, Ident>,
    names: &'a mut Names,
    scope: Scope,
}

fn arithmetic(expr: &Expr) -> bool {
    match expr {
        Expr::Paren(p) => arithmetic(&p.expr),
        Expr::Unary(u) => arithmetic(&u.expr),
        Expr::Cast(c) => arithmetic(&c.expr),
        Expr::Lit(_) | Expr::Path(_) => true,
        Expr::Field(_) => field(expr).is_some(),
        Expr::Binary(b)
            if !matches!(
                b.op,
                BinOp::Div(_) | BinOp::Rem(_) | BinOp::And(_) | BinOp::Or(_)
            ) && !super::super::query::assignment(&b.op) =>
        {
            arithmetic(&b.left) && arithmetic(&b.right)
        }
        _ => false,
    }
}

fn simple(stmt: &Stmt) -> Option<&Expr> {
    match stmt {
        Stmt::Local(binding)
            if let Pat::Ident(p) = &binding.pat
                && p.by_ref.is_none()
                && binding.attrs.is_empty() =>
        {
            Some(&binding.init.as_ref()?.expr)
        }
        Stmt::Expr(Expr::Assign(a), _)
            if field(&a.left).is_some() || matches!(*a.left, Expr::Path(_)) =>
        {
            Some(&a.right)
        }
        Stmt::Expr(Expr::Binary(b), _)
            if super::super::query::assignment(&b.op)
                && (field(&b.left).is_some() || matches!(*b.left, Expr::Path(_))) =>
        {
            Some(&b.right)
        }
        _ => None,
    }
}

impl<'ast> Visit<'ast> for Region<'_> {
    fn visit_expr(&mut self, expr: &'ast Expr) {
        if self.shared.len() < 8
            && !matches!(expr, Expr::Paren(_))
            && self
                .optimizer
                .reads(expr)
                .is_some_and(|fields| !fields.is_empty() && fields.is_disjoint(&self.written))
            && (arithmetic(expr) || matches!(expr, Expr::MethodCall(_)))
        {
            match self.scope {
                Scope::Statements if !self.seen.contains(expr) => self.seen.push(expr.clone()),
                _ if !self.shared.contains(expr) => self.shared.push(expr.clone()),
                _ => (),
            }
        }
        match expr {
            Expr::Binary(b) if matches!(b.op, BinOp::And(_) | BinOp::Or(_)) => {
                self.visit_expr(&b.left)
            }
            _ => visit::visit_expr(self, expr),
        }
    }
}

impl VisitMut for Region<'_> {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match self.shared.iter().position(|seen| seen == expr) {
            Some(index) => {
                let id = self.held.entry(index).or_insert_with(|| {
                    let next = (self.names.0.len()..)
                        .map(|at| format_ident!("__cached_{at}"))
                        .find(|name| self.names.0.insert(name.clone()))
                        .expect("unused binding");
                    self.bindings.push(parse_quote!(let #next = #expr;));
                    next
                });
                *expr = parse_quote!(#id);
            }
            None => match expr {
                Expr::Binary(b) if matches!(b.op, BinOp::And(_) | BinOp::Or(_)) => {
                    self.visit_expr_mut(&mut b.left)
                }
                _ => visit_mut::visit_expr_mut(self, expr),
            },
        }
    }
}

fn occurrences(tokens: TokenStream, counts: &mut BTreeMap<Ident, usize>) {
    for token in tokens {
        match token {
            TokenTree::Group(group) => occurrences(group.stream(), counts),
            TokenTree::Ident(name) => *counts.entry(name).or_default() += 1,
            _ => (),
        }
    }
}

pub(super) fn optimize(optimizer: &Optimizer, block: &mut Block) {
    Simplify.visit_block_mut(block);
    let mut names = Names::default();
    names.visit_block(block);
    let mut input = std::mem::take(&mut block.stmts);
    let mut counts = BTreeMap::new();
    occurrences(quote!(#(#input)*), &mut counts);
    names.0.extend(counts.keys().cloned());
    input.retain(|stmt| match stmt {
        Stmt::Local(binding)
            if let Pat::Ident(id) = &binding.pat
                && id.mutability.is_none()
                && id.subpat.is_none()
                && simple(stmt).is_some_and(arithmetic) =>
        {
            counts.get(&id.ident) != Some(&1)
        }
        _ => true,
    });
    let eligible = |stmt: &Stmt| simple(stmt).is_some_and(|e| eligible_expr(optimizer, e));
    let mut pending = input.into_iter().peekable();
    while let Some(first) = pending.next() {
        let mut region = vec![first];
        if eligible(&region[0]) {
            while let Some(stmt) = pending.next_if(eligible) {
                region.push(stmt);
            }
        }
        let mut pass = Region {
            optimizer,
            names: &mut names,
            scope: Scope::Statements,
            written: BTreeSet::new(),
            shared: Vec::new(),
            seen: Vec::new(),
            held: BTreeMap::new(),
            bindings: Vec::new(),
        };
        let body = match &mut region[..] {
            [Stmt::Expr(Expr::ForLoop(walk), _)]
                if walk
                    .body
                    .stmts
                    .iter()
                    .all(|stmt| simple(stmt).is_some_and(arithmetic))
                    && matches!(&*walk.expr, Expr::Range(r) if r.start.iter().chain(&r.end).all(|e| arithmetic(e))) =>
            {
                pass.scope = Scope::Loop;
                &mut walk.body.stmts[..]
            }
            other => other,
        };
        for stmt in body.iter() {
            let target = match stmt {
                Stmt::Expr(Expr::Assign(a), _) => field(&a.left),
                Stmt::Expr(Expr::Binary(b), _) => field(&b.left),
                _ => None,
            };
            pass.written.extend(target.cloned());
        }
        for expr in body.iter().filter_map(simple) {
            if eligible_expr(optimizer, expr) {
                pass.visit_expr(expr);
            }
        }
        if !pass.shared.is_empty() {
            for stmt in body.iter_mut() {
                pass.visit_stmt_mut(stmt);
            }
            block.stmts.extend(pass.bindings);
        }
        block.stmts.extend(region);
    }
}

fn eligible_expr(optimizer: &Optimizer, expr: &Expr) -> bool {
    arithmetic(expr) || optimizer.reads(expr).is_some()
}
