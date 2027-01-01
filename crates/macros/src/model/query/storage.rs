use super::{Chain, Reduction, Source, Sources, packing};
use crate::model::ir::{Adapter, Pipeline, execution};
use std::collections::{BTreeMap, BTreeSet};
use syn::{
    Block, Expr, Ident, Pat, Stmt,
    visit::{self, Visit},
};

#[derive(Default)]
pub(super) struct StoragePlan {
    slots: BTreeMap<Ident, usize>,
    pub decisions: Vec<String>,
}

struct Lifetime {
    start: usize,
    last: usize,
    uses: usize,
}

fn consumed(stmt: &Stmt) -> Option<&Expr> {
    let Stmt::Local(binding) = stmt else { None? };
    let init = binding.init.as_ref()?;
    let pipeline = Pipeline::read(&init.expr);
    let Expr::MethodCall(iter) = pipeline.root else {
        None?
    };
    (init.diverge.is_none()
        && binding.attrs.is_empty()
        && pipeline.terminal()
        && iter.method == "iter"
        && iter.args.is_empty())
    .then_some(pipeline.root)
}

struct Uses<'a> {
    reader: Option<&'a Expr>,
    position: usize,
    locals: &'a mut BTreeMap<Ident, Lifetime>,
}

impl<'a> Visit<'a> for Uses<'_> {
    fn visit_expr_path(&mut self, path: &'a syn::ExprPath) {
        if let Some(name) = path.path.get_ident() {
            self.locals.remove(name);
        }
        visit::visit_expr_path(self, path);
    }

    fn visit_pat_ident(&mut self, pat: &'a syn::PatIdent) {
        if self
            .locals
            .get(&pat.ident)
            .is_some_and(|span| span.start != self.position)
        {
            self.locals.remove(&pat.ident);
        }
        visit::visit_pat_ident(self, pat);
    }

    fn visit_macro(&mut self, _: &'a syn::Macro) {
        self.locals.clear();
    }

    fn visit_expr(&mut self, expr: &'a Expr) {
        match expr {
            Expr::MethodCall(call)
                if self.reader.is_some_and(|source| std::ptr::eq(expr, source))
                    && let Expr::Path(path) = &*call.receiver
                    && let Some(name) = path.path.get_ident()
                    && let Some(span) = self.locals.get_mut(name)
                    && self.position > span.start =>
            {
                span.last = self.position;
                span.uses += 1;
            }
            _ => visit::visit_expr(self, expr),
        }
    }
}

struct Slot {
    source: Source,
    ty: Ident,
    last: usize,
}

fn collected(stmt: &Stmt) -> Option<(&Ident, &syn::ExprMethodCall)> {
    let Stmt::Local(local) = stmt else { None? };
    let Pat::Ident(pat) = &local.pat else { None? };
    let init = local.init.as_ref()?;
    let Expr::MethodCall(call) = &*init.expr else {
        None?
    };
    (local.attrs.is_empty()
        && pat.mutability.is_none()
        && pat.by_ref.is_none()
        && pat.subpat.is_none()
        && init.diverge.is_none()
        && call.method == "collect")
        .then_some((&pat.ident, call))
}

fn simple(chain: &Chain, table: Option<&Ident>, sources: &Sources<'_>) -> bool {
    let safe = |value| packing::safe(value, table, sources);
    chain.cursor.is_none()
        && chain.grouping.is_none()
        && chain.candidates.is_none()
        && chain.ordered.is_empty()
        && chain.filters.iter().all(safe)
        && chain
            .adapters
            .iter()
            .all(|a| matches!(a, Adapter::Map(e) | Adapter::Filter(e) if safe(e)))
        && chain.value.as_ref().is_none_or(safe)
}

fn stream(
    consumer: &mut Stmt,
    name: &Ident,
    producer: &syn::ExprMethodCall,
    chain: &Chain,
    sources: &Sources<'_>,
) -> Option<Ident> {
    let table = match (&chain.reduction, &chain.source) {
        (Reduction::Collect(array), Source::Range { .. }) => {
            let capacity = execution::constant(&array.len)?;
            (capacity > 0
                && execution::bound(&chain.source)? <= capacity
                && matches!(
                    crate::columns::type_name(&array.elem).as_str(),
                    "u32" | "u64"
                ))
            .then_some(())?;
            None
        }
        (Reduction::Vector(ty), Source::Rows(list) | Source::Related { list, .. })
            if matches!(ty.to_string().as_str(), "u32" | "u64")
                && chain.adapters.iter().any(|a| matches!(a, Adapter::Map(_))) =>
        {
            Some(sources.population(list)?.entity())
        }
        _ => None?,
    };
    simple(chain, table, sources).then_some(())?;
    let Stmt::Local(local) = consumer else { None? };
    let expr = &mut *local.init.as_mut()?.expr;
    let read = Chain::parse(expr, |n| sources.storage(n)).ok()??;
    (matches!(&read.source, Source::Rows(list) if list == name)
        && matches!(
            read.reduction,
            Reduction::Sum
                | Reduction::WideSum
                | Reduction::Count
                | Reduction::Any
                | Reduction::All
        )
        && simple(&read, None, sources)
        && !super::Query::new(local, read)
            .ok()?
            .depends_on(&syn::parse_quote!(__query_index)))
    .then_some(())?;
    let Expr::MethodCall(terminal) = &mut *local.init.as_mut()?.expr else {
        None?
    };
    let mut step = &mut *terminal;
    while !matches!(&*step.receiver, Expr::MethodCall(call) if call.method == "iter") {
        let Expr::MethodCall(next) = &mut *step.receiver else {
            None?
        };
        step = next;
    }
    step.receiver.clone_from(&producer.receiver);
    Some(terminal.method.clone())
}

impl StoragePlan {
    pub fn slot(&self, name: &Ident, next: usize) -> usize {
        self.slots
            .get(name)
            .copied()
            .unwrap_or(self.slots.len() + next)
    }

    pub fn plan(sources: &Sources<'_>, block: &mut Block) -> syn::Result<Self> {
        let mut locals = BTreeMap::new();
        for (start, stmt) in block.stmts.iter().enumerate() {
            if let Some((name, _)) = collected(stmt) {
                locals.insert(
                    name.clone(),
                    Lifetime {
                        start,
                        last: start,
                        uses: 0,
                    },
                );
            }
        }
        if !locals.is_empty() {
            for (position, stmt) in block.stmts.iter().enumerate() {
                Uses {
                    reader: consumed(stmt),
                    position,
                    locals: &mut locals,
                }
                .visit_stmt(stmt);
            }
        }
        let mut plan = Self::default();
        let mut removed = BTreeSet::new();
        let mut slots = Vec::<Slot>::new();
        let mut candidates = locals.into_iter().collect::<Vec<_>>();
        candidates.sort_by_key(|(_, span)| span.start);
        for (name, span) in candidates {
            let (prefix, tail) = block.stmts.split_at_mut(span.start + 1);
            let stmt = &prefix[span.start];
            let Some((_, producer)) = collected(stmt) else {
                unreachable!()
            };
            let expr = Expr::MethodCall(producer.clone());
            if let Some(chain) = Chain::parse(&expr, |n| sources.storage(n))? {
                let chain = sources.indexed(chain);
                match &chain.reduction {
                    _ if span.uses == 1
                        && span.last == span.start + 1
                        && let Some(next) = tail.first_mut()
                        && let Some(method) = stream(next, &name, producer, &chain, sources) =>
                    {
                        removed.insert(span.start);
                        plan.decisions
                            .push(format!("streamed {name} into {method}"));
                    }
                    Reduction::Vector(ty) => {
                        let allocated = slots.len();
                        let slot = slots
                            .iter()
                            .position(|s| {
                                s.last < span.start && s.source == chain.source && s.ty == *ty
                            })
                            .unwrap_or_else(|| {
                                slots.push(Slot {
                                    source: chain.source,
                                    ty: ty.clone(),
                                    last: span.last,
                                });
                                slots.len() - 1
                            });
                        if slot < allocated {
                            plan.decisions
                                .push(format!("reused vector slot {slot} for {name}"));
                        }
                        slots[slot].last = span.last;
                        plan.slots.insert(name, slot);
                    }
                    _ => (),
                }
            }
        }
        if !removed.is_empty() {
            block.stmts = std::mem::take(&mut block.stmts)
                .into_iter()
                .enumerate()
                .filter_map(|(at, stmt)| (!removed.contains(&at)).then_some(stmt))
                .collect();
        }
        Ok(plan)
    }
}
