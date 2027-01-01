use super::{Effect, Scalar, Symbols};
use super::{Names, Optimizer};
use crate::model::ir::{Arm, Mutation, Op, Program, Scope, Value, references};

use quote::{format_ident, quote};
use std::collections::{BTreeMap, BTreeSet};
use syn::{
    BinOp, Block, Expr, Ident, Lit, Pat, Stmt, parse_quote,
    visit::{self, Visit},
    visit_mut::{self, VisitMut},
};

fn narrow(value: &Value<'_>) -> Option<Expr> {
    (value.effect < Effect::Dynamic && value.scalar.compact()).then_some(())?;
    let source = value.source;
    match (value.op, &value.inputs[..]) {
        (Op::Group, [inner]) => narrow(inner),
        (Op::Literal, _)
            if let Expr::Lit(lit) = source
                && let Lit::Int(n) = &lit.lit =>
        {
            let word = n.base10_parse::<u32>().ok()?;
            Some(parse_quote!(#word))
        }
        (Op::Cast, [input]) => {
            let expr = match input.source {
                Expr::Paren(p) => &p.expr,
                source => source,
            };
            Some(parse_quote!((#expr) as u32))
        }
        (Op::Binary(op), [a, b]) => {
            let x = narrow(a)?;
            let y = narrow(b)?;
            Some(parse_quote!((#x) #op (#y)))
        }
        (Op::Name(_) | Op::Helper(_), _) => Some(parse_quote!((#source) as u32)),
        _ => None,
    }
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

struct Simplify<'a> {
    symbols: &'a Symbols,
    locals: Scope,
}

impl Simplify<'_> {
    fn lower<'a>(&'a self, expr: &'a Expr) -> Value<'a> {
        Value::lower(self.symbols, &self.locals, expr)
    }
}

impl VisitMut for Simplify<'_> {
    fn visit_block_mut(&mut self, block: &mut Block) {
        let outer = self.locals.clone();
        for stmt in &mut block.stmts {
            match stmt {
                Stmt::Local(local) => {
                    self.visit_local_mut(local);
                    let scalar = local
                        .init
                        .as_ref()
                        .map(|init| self.lower(&init.expr).scalar)
                        .unwrap_or_default();
                    self.locals.bind(&local.pat, scalar);
                }
                _ => self.visit_stmt_mut(stmt),
            }
        }
        self.locals = outer;
    }

    fn visit_local_mut(&mut self, local: &mut syn::Local) {
        if let Some(init) = &mut local.init {
            self.visit_expr_mut(&mut init.expr);
            if let Some((_, other)) = &mut init.diverge {
                self.visit_expr_mut(other);
            }
        }
    }

    fn visit_pat_ident_mut(&mut self, binding: &mut syn::PatIdent) {
        self.locals
            .bind(&Pat::Ident(binding.clone()), Scalar::Unknown);
        visit_mut::visit_pat_ident_mut(self, binding);
    }

    fn visit_expr_if_mut(&mut self, branch: &mut syn::ExprIf) {
        let outer = self.locals.clone();
        self.visit_expr_mut(&mut branch.cond);
        self.locals = outer.arm(&branch.cond, Arm::Then);
        self.visit_block_mut(&mut branch.then_branch);
        if let Some((_, other)) = &mut branch.else_branch {
            self.locals = outer.arm(&branch.cond, Arm::Else);
            self.visit_expr_mut(other);
        }
        self.locals = outer;
    }

    fn visit_expr_for_loop_mut(&mut self, walk: &mut syn::ExprForLoop) {
        self.visit_expr_mut(&mut walk.expr);
        let outer = self.locals.clone();
        self.locals = outer.iteration(walk);
        self.visit_block_mut(&mut walk.body);
        self.locals = outer;
    }

    fn visit_expr_closure_mut(&mut self, closure: &mut syn::ExprClosure) {
        let outer = std::mem::take(&mut self.locals);
        visit_mut::visit_expr_closure_mut(self, closure);
        self.locals = outer;
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match expr {
            Expr::Binary(_) if let Some(result) = narrow(&self.lower(expr)) => {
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

enum RegionKind {
    Statements,
    Loop,
}

struct Candidate {
    expr: Expr,
    words: usize,
    cost: usize,
    uses: usize,
    first: usize,
    last: usize,
}

impl Candidate {
    fn benefit(&self, scope: &RegionKind) -> usize {
        let saved = match scope {
            RegionKind::Loop => self.uses,
            RegionKind::Statements => self.uses - 1,
        };
        let lifetime = self.last - self.first + 1;
        self.cost.saturating_mul(saved).saturating_mul(64) / (self.words * lifetime)
    }
}

struct Region<'a> {
    written: BTreeSet<Ident>,
    candidates: Vec<Candidate>,
    shared: Vec<Expr>,
    bindings: Vec<Stmt>,
    held: BTreeMap<usize, Ident>,
    names: &'a mut Names,
    scope: RegionKind,
}

fn arithmetic(optimizer: &Optimizer, expr: &Expr) -> bool {
    optimizer.symbols.lower(expr).effect == Effect::Pure
}

fn simple<'a>(optimizer: &Optimizer, stmt: &'a Stmt) -> Option<&'a Expr> {
    let target = |expr: &Expr| match expr {
        Expr::Path(path) => path
            .path
            .get_ident()
            .is_some_and(|name| !optimizer.symbols.rows.contains(name)),
        _ => optimizer.symbols.field(expr).is_some(),
    };
    match stmt {
        Stmt::Local(binding)
            if let Pat::Ident(p) = &binding.pat
                && p.by_ref.is_none()
                && binding.attrs.is_empty() =>
        {
            Some(
                &binding
                    .init
                    .as_ref()
                    .filter(|init| init.diverge.is_none())?
                    .expr,
            )
        }
        Stmt::Expr(expr, _)
            if let Some(
                Mutation::Assign { target: lhs, value } | Mutation::Update { target: lhs, value },
            ) = Mutation::of(expr)
                && target(lhs) =>
        {
            Some(value)
        }
        _ => None,
    }
}

impl Region<'_> {
    fn collect(&mut self, value: &Value<'_>, at: usize) {
        let expr = value.source;
        if !matches!(value.op, Op::Group)
            && value.effect == Effect::Pure
            && value
                .fixed_columns()
                .is_some_and(|fields| !fields.is_empty() && fields.is_disjoint(&self.written))
        {
            match self
                .candidates
                .iter_mut()
                .find(|candidate| candidate.expr == *expr)
            {
                Some(existing) => {
                    existing.last = at;
                    existing.uses += 1;
                }
                None => self.candidates.push(Candidate {
                    expr: expr.clone(),
                    words: value.scalar.words(),
                    cost: value.cost,
                    uses: 1,
                    first: at,
                    last: at,
                }),
            }
        }
        match value.op {
            Op::Binary(BinOp::And(_) | BinOp::Or(_)) => self.collect(&value.inputs[0], at),
            _ => value
                .inputs
                .iter()
                .for_each(|child| self.collect(child, at)),
        }
    }

    fn select(&mut self, mut capacity: Vec<usize>) {
        self.candidates
            .sort_by_key(|c| std::cmp::Reverse(c.benefit(&self.scope)));
        for candidate in &self.candidates {
            let window = match self.scope {
                RegionKind::Loop => &mut capacity[..],
                RegionKind::Statements => &mut capacity[candidate.first..=candidate.last],
            };
            if candidate.benefit(&self.scope) > 0
                && window.iter().all(|&free| free >= candidate.words)
            {
                window.iter_mut().for_each(|free| *free -= candidate.words);
                self.shared.push(candidate.expr.clone());
            }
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

struct Receivers(BTreeSet<Ident>);

impl<'ast> Visit<'ast> for Receivers {
    fn visit_pat_ident(&mut self, pat: &'ast syn::PatIdent) {
        self.0.remove(&pat.ident);
        visit::visit_pat_ident(self, pat);
    }
}

pub(in crate::model) fn named(entities: &BTreeSet<Ident>, sig: &syn::Signature, block: &mut Block) {
    let mut candidates = Receivers(entities.clone());
    candidates.visit_block(block);
    let optimizer = Optimizer {
        symbols: Symbols {
            rows: candidates.0,
            ..Symbols::default()
        },
        ..Optimizer::default()
    };
    optimize(&optimizer, sig, block);
}

pub(super) fn optimize(optimizer: &Optimizer, sig: &syn::Signature, block: &mut Block) {
    Simplify {
        symbols: &optimizer.symbols,
        locals: Scope::parameters(sig),
    }
    .visit_block_mut(block);
    if !optimizer.symbols.rows.is_empty() {
        let mut names = Names::default();
        references(quote!(#sig #block), &mut names.0);
        Regions { optimizer, names }.visit_block_mut(block);
    }
}

struct Regions<'a> {
    optimizer: &'a Optimizer,
    names: Names,
}

impl VisitMut for Regions<'_> {
    fn visit_expr_closure_mut(&mut self, _: &mut syn::ExprClosure) {}
    fn visit_expr_const_mut(&mut self, _: &mut syn::ExprConst) {}

    fn visit_block_mut(&mut self, block: &mut Block) {
        visit_mut::visit_block_mut(self, block);
        let optimizer = self.optimizer;
        let unused = Program::lower(&optimizer.symbols, block).eliminate();
        let input = std::mem::take(&mut block.stmts)
            .into_iter()
            .enumerate()
            .filter_map(|(slot, stmt)| (!unused.contains(&slot)).then_some(stmt));
        let eligible =
            |stmt: &Stmt| simple(optimizer, stmt).is_some_and(|e| arithmetic(optimizer, e));
        let mut pending = input.peekable();
        while let Some(first) = pending.next() {
            let mut region = vec![first];
            if eligible(&region[0]) {
                while let Some(stmt) = pending.next_if(eligible) {
                    region.push(stmt);
                }
            }
            let mut pass = Region {
                names: &mut self.names,
                scope: RegionKind::Statements,
                written: BTreeSet::new(),
                shared: Vec::new(),
                candidates: Vec::new(),
                held: BTreeMap::new(),
                bindings: Vec::new(),
            };
            let body = match &mut region[..] {
                [Stmt::Expr(Expr::ForLoop(walk), _)]
                    if optimizer.symbols.rows.iter().any(|id| id == "self")
                        && walk.body.stmts.iter().all(|stmt| {
                            simple(optimizer, stmt).is_some_and(|e| arithmetic(optimizer, e))
                        })
                        && matches!(&*walk.expr, Expr::Range(r) if r.start.iter().chain(&r.end).all(|e| arithmetic(optimizer,e))) =>
                {
                    pass.scope = RegionKind::Loop;
                    &mut walk.body.stmts[..]
                }
                other => other,
            };
            for stmt in body.iter() {
                let target = match stmt {
                    Stmt::Expr(Expr::Assign(a), _) => optimizer.symbols.field(&a.left),
                    Stmt::Expr(Expr::Binary(b), _) => optimizer.symbols.field(&b.left),
                    _ => None,
                };
                pass.written.extend(target.cloned());
            }
            let mut capacity = vec![8; body.len()];
            for (at, stmt) in body.iter().enumerate() {
                if let Some(expr) = simple(optimizer, stmt) {
                    let value = optimizer.symbols.lower(expr);
                    capacity[at] = 8.min(24usize.saturating_sub(value.peak_words()));
                    if value.effect == Effect::Pure {
                        pass.collect(&value, at);
                    }
                }
            }
            pass.select(capacity);
            if !pass.shared.is_empty() {
                match pass.scope {
                    RegionKind::Loop => {
                        body.iter_mut().for_each(|stmt| pass.visit_stmt_mut(stmt));
                        block.stmts.extend(pass.bindings);
                    }
                    RegionKind::Statements => {
                        let mut scheduled = Vec::new();
                        for mut stmt in region {
                            pass.visit_stmt_mut(&mut stmt);
                            scheduled.append(&mut pass.bindings);
                            scheduled.push(stmt);
                        }
                        region = scheduled;
                    }
                }
            }
            block.stmts.extend(region);
        }
    }
}
