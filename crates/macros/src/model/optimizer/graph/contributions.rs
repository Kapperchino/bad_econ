mod search;
use super::{Column, Scalar, Schema, member, population, relationships, slice};
use crate::model::ir::{Aggregate, Pipeline, Relation, references};
use quote::{format_ident, quote};
use std::collections::{BTreeMap, BTreeSet};
use syn::{
    BinOp, Expr, ExprClosure, ExprMethodCall, FnArg, Ident, ImplItem, ImplItemFn, Item, Member,
    Pat, ReturnType, Stmt, Type, parse_quote,
};

#[derive(Default)]
pub(in crate::model) struct Contributions {
    columns: BTreeMap<Ident, Vec<syn::Field>>,
    reusable: Vec<Producer>,
}

struct Producer {
    table: Ident,
    rule: ColumnRule,
    field: Ident,
}

#[derive(PartialEq)]
struct Join {
    list: Ident,
    entity: Ident,
    link: Ident,
}

struct Formula<'a> {
    schema: &'a Schema,
    source: &'a Ident,
    row: &'a Ident,
    other: Option<(&'a Ident, &'a Join)>,
}

pub(super) fn local(schema: &Schema, source: &Ident, row: &Ident, expr: &Expr) -> Option<()> {
    Formula {
        schema,
        source,
        row,
        other: None,
    }
    .lower(expr)
    .map(|_| ())
}

impl Formula<'_> {
    fn lower(&self, expr: &Expr) -> Option<Expr> {
        match expr {
            Expr::Lit(l) if matches!(l.lit, syn::Lit::Int(_) | syn::Lit::Bool(_)) => {
                Some(expr.clone())
            }
            Expr::Field(field) if let Member::Named(name) = &field.member => {
                let Expr::Path(path) = &*field.base else {
                    None?
                };
                match &self.other {
                    _ if path.path.is_ident(self.row) => {
                        self.schema.scalar(&Column::new(self.source, name))?;
                        Some(parse_quote!(self.#name))
                    }
                    Some((alias, join)) if path.path.is_ident(*alias) => {
                        self.schema.scalar(&Column::new(&join.entity, name))?;
                        let Join { list, link, .. } = join;
                        Some(parse_quote!(#list[self.#link.row()].#name))
                    }
                    _ => None,
                }
            }
            Expr::Paren(group) => self.lower(&group.expr),
            Expr::Cast(cast) if Scalar::declared(&cast.ty) != Scalar::Unknown => {
                let inner = self.lower(&cast.expr)?;
                let ty = &cast.ty;
                Some(parse_quote!((#inner) as #ty))
            }
            Expr::Unary(u) if matches!(u.op, syn::UnOp::Not(_)) => {
                let inner = self.lower(&u.expr)?;
                Some(parse_quote!(!(#inner)))
            }
            Expr::Binary(b)
                if matches!(
                    b.op,
                    BinOp::Add(_)
                        | BinOp::Mul(_)
                        | BinOp::Sub(_)
                        | BinOp::And(_)
                        | BinOp::Or(_)
                        | BinOp::Eq(_)
                        | BinOp::Ne(_)
                        | BinOp::Gt(_)
                        | BinOp::Ge(_)
                        | BinOp::Lt(_)
                        | BinOp::Le(_)
                        | BinOp::BitAnd(_)
                        | BinOp::BitOr(_)
                        | BinOp::BitXor(_)
                ) =>
            {
                let left = self.lower(&b.left)?;
                let right = self.lower(&b.right)?;
                let op = &b.op;
                Some(parse_quote!((#left) #op (#right)))
            }
            _ => None,
        }
    }
}

fn closure(call: &ExprMethodCall) -> Option<&ExprClosure> {
    let Expr::Closure(f) = call.args.first()? else {
        None?
    };
    (call.args.len() == 1 && f.inputs.len() == 1 && f.attrs.is_empty()).then_some(f)
}

fn binding(pattern: &Pat) -> Option<&Ident> {
    let Pat::Ident(binding) = pattern else { None? };
    (binding.mutability.is_none() && binding.by_ref.is_none() && binding.subpat.is_none())
        .then_some(&binding.ident)
}

#[derive(PartialEq)]
struct ColumnRule {
    ty: Type,
    expression: Expr,
    join: Option<Join>,
}

fn predicate(
    schema: &Schema,
    table: &Ident,
    filters: &[&ExprMethodCall],
    prior: Option<Expr>,
) -> Option<ColumnRule> {
    let lower = |call: &&ExprMethodCall| {
        (call.method == "filter").then_some(())?;
        let f = closure(call)?;
        let row = binding(f.inputs.first()?)?;
        Formula {
            schema,
            source: table,
            row,
            other: None,
        }
        .lower(&f.body)
    };
    let mut terms = filters.iter().rev().map(lower);
    let first = match prior {
        Some(value) => value,
        None => terms.next()??,
    };
    let expression = terms.try_fold(first, |left, right| {
        let right = right?;
        Some(parse_quote!((#left) && (#right)))
    })?;
    Some(ColumnRule {
        ty: parse_quote!(bool),
        expression,
        join: None,
    })
}

struct Plan {
    relation: Relation,
    table: Ident,
    condition: Option<ColumnRule>,
    amount: Option<ColumnRule>,
}

impl Plan {
    fn for_method(
        schema: &Schema,
        owner: &Ident,
        method: &ImplItemFn,
        terminal: &ExprMethodCall,
    ) -> Option<Self> {
        (terminal.args.is_empty() && Aggregate::of(terminal).is_none()).then_some(())?;
        let sequence = Pipeline::read(&terminal.receiver);
        let Expr::MethodCall(root) = sequence.root else {
            None?
        };
        let relation = Relation::of(root)?;
        let population = |name: &Ident| {
            method.sig.inputs.iter().find_map(|input| {
                let FnArg::Typed(arg) = input else { None? };
                (binding(&arg.pat)? == name).then_some(())?;
                population::name(slice(input)?).ok()
            })
        };
        let table = population(&relation.list)?;
        (&table != owner
            && schema.links.get(&Column::new(&table, &relation.column)) == Some(owner))
        .then_some(())?;
        let wide=terminal.turbofish.as_ref().is_some_and(|args|{
            matches!(args.args.first(),Some(syn::GenericArgument::Type(t)) if Scalar::declared(t).wide())
        });
        let (map, rest) = match (
            terminal.method.to_string().as_str(),
            sequence.calls.as_slice(),
        ) {
            ("sum", [map, rest @ ..]) if wide && map.method == "map" => (Some(closure(map)?), rest),
            ("count", rest) => (None, rest),
            _ => None?,
        };
        let join = match rest {
            [join] if join.method == "join" && join.args.len() == 2 && map.is_some() => {
                let Expr::MethodCall(iter) = &join.args[0] else {
                    None?
                };
                (iter.method == "iter" && iter.args.is_empty()).then_some(())?;
                let Expr::Path(list) = &*iter.receiver else {
                    None?
                };
                let list = list.path.get_ident()?.clone();
                let entity = population(&list)?;
                let Expr::Closure(link) = &join.args[1] else {
                    None?
                };
                (link.inputs.len() == 1 && link.attrs.is_empty()).then_some(())?;
                let link = member(&link.body, binding(link.inputs.first()?)?)?;
                (entity != table
                    && &entity != owner
                    && schema.links.get(&Column::new(&table, &link)) == Some(&entity))
                .then_some(())?;
                Some(Join { list, entity, link })
            }
            _ => None,
        };
        let condition = match rest {
            [] => None,
            [_] if join.is_some() => None,
            filters => Some(predicate(schema, &table, filters, None)?),
        };
        let amount = match map {
            Some(map) => {
                let (row, other) = match (map.inputs.first()?, &join) {
                    (Pat::Tuple(pair), Some(join)) if pair.elems.len() == 2 => (
                        binding(&pair.elems[0])?,
                        Some((binding(&pair.elems[1])?, join)),
                    ),
                    (pattern, None) => (binding(pattern)?, None),
                    _ => None?,
                };
                let expression = Formula {
                    schema,
                    source: &table,
                    row,
                    other,
                }
                .lower(&map.body)?;
                Some(ColumnRule {
                    ty: parse_quote!(u64),
                    expression,
                    join,
                })
            }
            None => None,
        };
        Some(Self {
            relation,
            table,
            condition,
            amount,
        })
    }
}

impl Contributions {
    fn compute(
        &mut self,
        table: &Ident,
        rule: ColumnRule,
        reserved: &mut BTreeSet<Ident>,
        stages: &mut Vec<Item>,
    ) -> Ident {
        if rule.join.is_none()
            && let Some(name) = super::super::field(&rule.expression)
        {
            name.clone()
        } else if let Some(prior) = self
            .reusable
            .iter()
            .find(|p| p.table == *table && p.rule == rule)
        {
            prior.field.clone()
        } else {
            let ColumnRule {
                ty,
                expression,
                join,
            } = &rule;
            let (name, method) = (0usize..)
                .find_map(|i| {
                    let name = format_ident!("__contribution_{i}");
                    let method = format_ident!("compute_contribution_{i}");
                    (reserved.insert(name.clone()) && reserved.insert(method.clone()))
                        .then_some((name, method))
                })
                .expect("unused column");
            let args = join
                .as_ref()
                .map(|Join { list, entity, .. }| quote!(, #list: &[#entity]));
            self.columns
                .entry(table.clone())
                .or_default()
                .push(parse_quote!(pub #name:#ty));
            stages.push(parse_quote!(impl #table {
                fn #method(&mut self #args) {self.#name=#expression;}
            }));
            self.reusable.push(Producer {
                table: table.clone(),
                rule,
                field: name.clone(),
            });
            name
        }
    }

    pub fn expand(items: &mut Vec<Item>) -> Self {
        let schema = Schema::collect(items);
        let mut reserved = BTreeSet::new();
        references(quote!(#(#items)*), &mut reserved);
        let mut result = Self::default();
        for mut item in std::mem::take(items) {
            if let Item::Impl(block) = &mut item
                && let Ok(owner) = population::name(&block.self_ty)
            {
                result.reusable.retain(|producer| {
                    producer.table != owner
                        && producer
                            .rule
                            .join
                            .as_ref()
                            .is_none_or(|join| join.entity != owner)
                });
                let mut before = block.clone();
                before.items.clear();
                for mut member in std::mem::take(&mut block.items) {
                    let mut stages = Vec::new();
                    if let ImplItem::Fn(method) = &mut member {
                        relationships::infer(&schema, &owner, method);
                        let readonly = method
                            .sig
                            .inputs
                            .iter()
                            .skip(1)
                            .all(|arg| slice(arg).is_some());
                        if !readonly {
                            result.reusable.clear();
                        }
                        if readonly
                            && matches!(method.sig.output, ReturnType::Default)
                            && method.attrs.iter().all(|attr| attr.path().is_ident("doc"))
                        {
                            search::apply(
                                &schema,
                                &owner,
                                method,
                                &mut result,
                                &mut reserved,
                                &mut stages,
                            );
                        }
                    }
                    if let ImplItem::Fn(method) = &mut member
                        && matches!(method.sig.output, ReturnType::Default)
                        && method.attrs.iter().all(|a| a.path().is_ident("doc"))
                        && let [Stmt::Expr(Expr::Assign(assign), _)] = method.block.stmts.as_slice()
                        && super::super::field(&assign.left).is_some()
                        && let Expr::MethodCall(terminal) = &*assign.right
                        && let Some(plan) = Plan::for_method(&schema, &owner, method, terminal)
                    {
                        let Plan {
                            relation: Relation { list, column },
                            table,
                            condition,
                            amount,
                        } = plan;
                        let condition = condition.map(|rule| {
                            let field = result.compute(&table, rule, &mut reserved, &mut stages);
                            quote!(.filter(|row|row.#field))
                        });
                        let total = match amount {
                            None => quote!(.count()),
                            Some(rule) => {
                                let field =
                                    result.compute(&table, rule, &mut reserved, &mut stages);
                                quote!(.map(|row|row.#field).sum::<u64>())
                            }
                        };
                        let output = &assign.left;
                        method.block = parse_quote!({#output=#list.related(|row|row.#column)#condition #total;});
                    }
                    if !stages.is_empty() && !before.items.is_empty() {
                        items.push(Item::Impl(before.clone()));
                        before.items.clear();
                    }
                    items.extend(stages);
                    before.items.push(member);
                }
                block.items = before.items;
            }
            items.push(item);
        }
        result.reusable.clear();
        for item in items {
            if let Item::Struct(entity) = item {
                result.include(entity);
            }
        }
        result
    }

    pub fn produced(&self, name: &Ident) -> bool {
        self.columns
            .values()
            .flatten()
            .any(|field| field.ident.as_ref() == Some(name))
    }

    pub fn include(&self, entity: &mut syn::ItemStruct) {
        if let Some(columns) = self.columns.get(&entity.ident)
            && let syn::Fields::Named(fields) = &mut entity.fields
        {
            fields.named.extend(columns.clone());
        }
    }

    pub fn hide(&self, items: &mut [Item]) {
        for item in items {
            if let Item::Struct(entity) = item
                && let Some(columns) = self.columns.get(&entity.ident)
                && let syn::Fields::Named(fields) = &mut entity.fields
            {
                for _ in columns {
                    fields.named.pop();
                }
            }
        }
    }
}
