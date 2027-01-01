use super::{Optimizer, Substitute, slice};
use crate::columns::type_name;
use crate::model::ir::{
    Effect, Op, Query,
    chain::{Chain, Storage},
};
use quote::format_ident;
use std::collections::{BTreeMap, BTreeSet};
use syn::{
    Expr, FnArg, Ident, ImplItem, ImplItemFn, ItemImpl, Pat, ReturnType, Stmt, Type, parse_quote,
    visit_mut::VisitMut,
};

#[derive(Default)]
pub(super) struct Shared {
    columns: BTreeMap<Ident, Vec<Column>>,
}

struct Column {
    name: Ident,
    ty: Type,
}

struct Candidate {
    value: Expr,
    inputs: Vec<FnArg>,
    ty: Type,
    cost: usize,
}

fn paired(method: &ImplItemFn, optimizer: &Optimizer) -> Option<()> {
    let (head, rest) = method.block.stmts.split_first()?;
    let read = |stmt: &Stmt| {
        let Stmt::Local(local) = stmt else { None? };
        let init = super::local(stmt)?;
        let chain = Chain::parse(&init.expr, |name| {
            method.sig.inputs.iter().find_map(|arg| {
                slice(arg)?;
                let FnArg::Typed(binding) = arg else { None? };
                matches!(&*binding.pat,Pat::Ident(id) if id.ident==*name)
                    .then_some(Storage::Population)
            })
        })
        .ok()??;
        Query::new(local, chain).ok()
    };
    let first = read(head)?;
    let mut locals = BTreeSet::new();
    let other = rest
        .iter()
        .take_while(|stmt| super::local(stmt).is_some())
        .find(|stmt| {
            let binder = match stmt {
                Stmt::Local(l) if let Pat::Ident(id) = &l.pat => &id.ident,
                _ => unreachable!(),
            };
            let init = super::local(stmt).expect("immutable local");
            let barrier = optimizer.symbols.lower(&init.expr).effect != Effect::Pure;
            if !barrier {
                locals.insert(binder.clone());
            }
            barrier
        })?;
    let next = read(other)?;
    (next.compatible(&[first]) && locals.iter().all(|id| !next.depends_on(id))).then_some(())
}

impl Candidate {
    fn stateful(method: &ImplItemFn, optimizer: &Optimizer) -> Option<Self> {
        let first = method.block.stmts.first()?;
        match first {
            Stmt::Expr(Expr::If(branch), _)
                if method.sig.inputs.len() == 1 && branch.attrs.is_empty() =>
            {
                let condition = optimizer.symbols.lower(&branch.cond);
                (condition.cost >= 5 && condition.fixed_columns()?.len() >= 2).then_some(())?;
                Some(Self {
                    value: *branch.cond.clone(),
                    inputs: Vec::new(),
                    ty: parse_quote!(bool),
                    cost: condition.cost,
                })
            }
            _ => Self::of(&super::local(first)?.expr, method, optimizer)
                .filter(|c| c.cost >= 8 && paired(method, optimizer).is_none()),
        }
    }

    fn same(&self, other: &Self) -> bool {
        self.value == other.value && self.inputs == other.inputs && self.ty == other.ty
    }

    fn of(value: &Expr, method: &ImplItemFn, optimizer: &Optimizer) -> Option<Self> {
        let lowered = optimizer.symbols.lower(value);
        let mut inputs = Vec::new();
        let mut value = value.clone();
        let (ty, cost) = match (lowered.op, &value) {
            (Op::Helper(helper), _)
                if lowered.effect <= Effect::Checked
                    && lowered.closed()
                    && !lowered.columns().is_empty() =>
            {
                (helper.result.clone(), lowered.cost)
            }
            (_, Expr::MethodCall(call)) if call.method == "sum" || call.method == "count" => {
                let ty = match &call.turbofish {
                    Some(args) if let Some(syn::GenericArgument::Type(ty)) = args.args.first() => {
                        ty.clone()
                    }
                    None if call.method == "count" => parse_quote!(u32),
                    _ => None?,
                };
                let mut args = BTreeMap::new();
                for (slot, input) in method.sig.inputs.iter().skip(1).enumerate() {
                    let FnArg::Typed(binding) = input else { None? };
                    let Pat::Ident(old) = &*binding.pat else {
                        None?
                    };
                    let name = format_ident!("__source_{slot}");
                    let ty = slice(input)?;
                    inputs.push(parse_quote!(#name: &[#ty]));
                    args.insert(old.ident.clone(), name);
                }
                let mut change = Substitute { args, error: None };
                change.visit_expr_mut(&mut value);
                change.error.is_none().then_some(())?;
                (ty, 64)
            }
            _ => None?,
        };
        matches!(type_name(&ty).as_str(), "u32" | "u64" | "i32" | "bool").then_some(())?;
        Some(Self {
            value,
            inputs,
            ty,
            cost,
        })
    }
}

struct Uses {
    candidate: Candidate,
    rules: BTreeSet<usize>,
    output: Option<Ident>,
}

fn operands(value: &mut Expr, apply: &mut impl FnMut(&mut Expr)) {
    match value {
        Expr::Paren(paren) => operands(&mut paren.expr, apply),
        Expr::Cast(cast) => operands(&mut cast.expr, apply),
        Expr::Unary(unary) => operands(&mut unary.expr, apply),
        Expr::Binary(binary) if !matches!(binary.op, syn::BinOp::And(_) | syn::BinOp::Or(_)) => {
            operands(&mut binary.left, apply);
            operands(&mut binary.right, apply);
        }
        Expr::Call(_) | Expr::MethodCall(_) => apply(value),
        _ => (),
    }
}

impl Shared {
    pub fn fields(&self, owner: &Ident) -> impl Iterator<Item = (&Ident, &Type)> {
        self.columns
            .get(owner)
            .into_iter()
            .flatten()
            .map(|c| (&c.name, &c.ty))
    }

    pub fn plan(&mut self, owner: &Ident, block: &mut ItemImpl, optimizer: &Optimizer) {
        let mut written = BTreeSet::new();
        let mut group = Vec::<Uses>::new();
        let mut groups = Vec::new();
        for (slot, item) in block.items.iter().enumerate() {
            let rule = match item {
                ImplItem::Fn(method)
                    if let [Stmt::Expr(Expr::Assign(assign), _)] =
                        method.block.stmts.as_slice()
                        && let Some(graph) = optimizer.derivation(method, &block.self_ty) =>
                {
                    Some((method, assign, graph.summary))
                }
                _ => None,
            };
            if !rule.as_ref().is_some_and(|(_, _, graph)| {
                graph.inputs.is_disjoint(&written) && graph.outputs.is_disjoint(&written)
            }) {
                groups.append(&mut group);
                written.clear();
            }
            if let Some((method, assign, graph)) = rule {
                written.extend(graph.outputs);
                let mut value = *assign.right.clone();
                let direct = matches!(value, Expr::Call(_) | Expr::MethodCall(_)).then(|| {
                    super::field(&assign.left)
                        .expect("derived assignment")
                        .clone()
                });
                operands(&mut value, &mut |expr| {
                    if let Some(candidate) = Candidate::of(expr, method, optimizer) {
                        match group
                            .iter_mut()
                            .find(|uses| uses.candidate.same(&candidate))
                        {
                            Some(uses) => {
                                uses.rules.insert(slot);
                            }
                            None => group.push(Uses {
                                candidate,
                                rules: BTreeSet::from([slot]),
                                output: direct.clone(),
                            }),
                        }
                    }
                });
            }
        }
        groups.append(&mut group);
        let mut insertions = BTreeMap::<usize, Vec<ImplItem>>::new();
        for Uses {
            candidate,
            mut rules,
            output,
        } in groups
        {
            let saved = candidate.cost * rules.len().saturating_sub(1);
            if (output.is_some() || saved > 3 + rules.len())
                && rules.len() > 1
                && let Some(&first) = rules.first()
            {
                let fields = self.columns.entry(owner.clone()).or_default();
                let column = match output {
                    Some(column) => {
                        rules.remove(&first);
                        column
                    }
                    None => {
                        let column = format_ident!("__shared_{}", fields.len());
                        let Candidate {
                            value, inputs, ty, ..
                        } = &candidate;
                        let name = format_ident!("compute_shared_{}", fields.len());
                        insertions.entry(first).or_default().push(parse_quote!(
                            fn #name(&mut self, #(#inputs),*) { let __calculated = #value; self.#column = __calculated; }
                        ));
                        fields.push(Column {
                            name: column.clone(),
                            ty: ty.clone(),
                        });
                        column
                    }
                };
                for slot in rules {
                    if let ImplItem::Fn(method) = &mut block.items[slot] {
                        let signature = method.clone();
                        if let [Stmt::Expr(Expr::Assign(assign), _)] =
                            method.block.stmts.as_mut_slice()
                        {
                            operands(&mut assign.right, &mut |expr| {
                                if Candidate::of(expr, &signature, optimizer)
                                    .is_some_and(|other| other.same(&candidate))
                                {
                                    *expr = parse_quote!(self.#column);
                                }
                            });
                        }
                    }
                }
            }
        }
        for (at, methods) in insertions.into_iter().rev() {
            block.items.splice(at..at, methods);
        }
    }

    pub fn isolate(&mut self, owner: &Ident, block: &mut ItemImpl, optimizer: &Optimizer) {
        let mut lowered = Vec::new();
        for mut item in std::mem::take(&mut block.items) {
            if let ImplItem::Fn(method) = &mut item
                && matches!(method.sig.output, ReturnType::Default)
                && method
                    .sig
                    .receiver()
                    .is_some_and(|receiver| receiver.mutability.is_some())
                && method.attrs.iter().all(|attr| attr.path().is_ident("doc"))
                && optimizer.derivation(method, &block.self_ty).is_none()
                && let Some(candidate) = Candidate::stateful(method, optimizer)
            {
                let fields = self.columns.entry(owner.clone()).or_default();
                let column = format_ident!("__shared_{}", fields.len());
                let name = format_ident!(
                    "compute_shared_{}",
                    fields.len(),
                    span = method.sig.ident.span()
                );
                let Candidate {
                    value, inputs, ty, ..
                } = candidate;
                let producer: ImplItemFn = parse_quote!(
                    fn #name(&mut self, #(#inputs),*) { let __calculated = #value; self.#column = __calculated; }
                );
                if optimizer.derivation(&producer, &block.self_ty).is_some() {
                    let replacement = parse_quote!(self.#column);
                    match &mut method.block.stmts[0] {
                        Stmt::Local(binding) => {
                            *binding.init.as_mut().expect("initialized local").expr = replacement
                        }
                        Stmt::Expr(Expr::If(branch), _) => *branch.cond = replacement,
                        _ => unreachable!(),
                    }
                    fields.push(Column { name: column, ty });
                    lowered.push(ImplItem::Fn(producer));
                }
            }
            lowered.push(item);
        }
        block.items = lowered;
    }
}
