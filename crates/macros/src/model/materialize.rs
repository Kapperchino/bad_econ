use super::{
    Model,
    population::{Input, Population},
    rule::Rule,
};
use crate::columns::type_name;
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::BTreeSet;
use syn::{
    Expr, Fields, Ident, ImplItem, Item, ItemStruct, Pat, Result, Type, parse_quote,
    visit_mut::{self, VisitMut},
};

struct Key {
    entity: Ident,
    column: Ident,
    value: Expr,
    width: Type,
}

#[derive(Default)]
pub(super) struct Preparation {
    pub definition: TokenStream,
    pub steps: TokenStream,
}

#[derive(Default)]
pub(super) struct Keys(Vec<Key>);

struct Orders<'a> {
    sources: Vec<Population>,
    keys: &'a mut Keys,
}

fn scalar(expr: &Expr, row: &Ident) -> Option<Expr> {
    match expr {
        Expr::Lit(lit) if matches!(lit.lit, syn::Lit::Int(_)) => Some(expr.clone()),
        Expr::Field(field) if matches!(&*field.base, Expr::Path(path) if path.path.is_ident(row)) =>
        {
            let name = &field.member;
            Some(parse_quote!(self.#name))
        }
        Expr::Paren(paren) => scalar(&paren.expr, row),
        Expr::Cast(cast) if matches!(type_name(&cast.ty).as_str(), "u32" | "u64" | "i32") => {
            let value = scalar(&cast.expr, row)?;
            let ty = &cast.ty;
            Some(parse_quote!((#value) as #ty))
        }
        Expr::Binary(binary)
            if matches!(
                binary.op,
                syn::BinOp::Add(_)
                    | syn::BinOp::Sub(_)
                    | syn::BinOp::Mul(_)
                    | syn::BinOp::BitAnd(_)
                    | syn::BinOp::BitOr(_)
                    | syn::BinOp::BitXor(_)
                    | syn::BinOp::Shl(_)
                    | syn::BinOp::Shr(_)
            ) =>
        {
            let left = scalar(&binary.left, row)?;
            let right = scalar(&binary.right, row)?;
            let op = &binary.op;
            Some(parse_quote!((#left) #op (#right)))
        }
        _ => None,
    }
}

impl Keys {
    fn materialize(&mut self, entity: &Ident, row: &Ident, expr: &mut Expr) {
        match expr {
            Expr::Tuple(tuple) => tuple
                .elems
                .iter_mut()
                .for_each(|item| self.materialize(entity, row, item)),
            Expr::Field(_) => (),
            _ if let Some(value) = scalar(expr, row) => {
                let width: Type = match expr {
                    Expr::Cast(cast) => (*cast.ty).clone(),
                    _ => parse_quote!(u32),
                };
                let found = self
                    .0
                    .iter()
                    .find(|key| &key.entity == entity && key.value == value && key.width == width);
                let column = match found {
                    Some(key) => key.column.clone(),
                    None => {
                        let column = format_ident!("__sort_key_{}", self.0.len());
                        self.0.push(Key {
                            entity: entity.clone(),
                            column: column.clone(),
                            value,
                            width,
                        });
                        column
                    }
                };
                *expr = parse_quote!(#row.#column);
            }
            _ => (),
        }
    }

    pub fn collect(items: &mut [Item]) -> Result<Self> {
        let mut keys = Self::default();
        for item in items {
            if let Item::Impl(block) = item {
                for member in &mut block.items {
                    if let ImplItem::Fn(method) = member {
                        let sources = method
                            .sig
                            .inputs
                            .iter()
                            .skip(1)
                            .filter_map(|arg| Population::parse(arg).transpose())
                            .collect::<Result<Vec<_>>>()?;
                        Orders {
                            sources,
                            keys: &mut keys,
                        }
                        .visit_block_mut(&mut method.block);
                    }
                }
            }
        }
        Ok(keys)
    }

    pub fn columns(&self, storage: &mut ItemStruct) {
        if let Fields::Named(fields) = &mut storage.fields {
            for key in self.0.iter().filter(|key| key.entity == storage.ident) {
                let Key { column, width, .. } = key;
                fields
                    .named
                    .push(parse_quote!(#[opening] pub #column: #width));
            }
        }
    }

    pub fn prepare(
        &self,
        model: &Model,
        consumer: &Ident,
        inputs: &BTreeSet<Input>,
    ) -> Result<Preparation> {
        let mut result = Preparation::default();
        for Key {
            entity,
            column,
            value,
            ..
        } in &self.0
        {
            if inputs.iter().any(|input| matches!(input,Input::Sorted {entity: owner,column:primary,tie} if owner == entity && (primary == column || tie.as_ref() == Some(column)))) {
                let name = format_ident!("{consumer}_{column}");
                let rule = Rule::compile(
                    model,
                    &parse_quote!(#entity),
                    parse_quote!(
                        fn #name(&mut self) { self.#column = #value; }
                    ),
                    Some(quote!(vec![])),
                    None,
                    &super::rule::Fusion::default(),
                )?;
                result.definition.extend(rule.definition);
                result.steps.extend(rule.step);
            }
        }
        Ok(result)
    }
}

impl VisitMut for Orders<'_> {
    fn visit_expr_method_call_mut(&mut self, call: &mut syn::ExprMethodCall) {
        visit_mut::visit_expr_method_call_mut(self, call);
        if call.method == "full_join_by"
            && call.args.len() == 3
            && let Expr::MethodCall(iter) = &*call.receiver
            && iter.method == "iter"
            && let Some(source) = self.sources.iter().find(|p| p.matches(&iter.receiver))
            && let Expr::Closure(key) = &mut call.args[1]
            && let Some(Pat::Ident(binding)) = key.inputs.first()
        {
            self.keys
                .materialize(source.entity(), &binding.ident, &mut key.body);
        }
        let key = match (call.method.to_string().as_str(), call.args.len()) {
            ("sort_by_key", 1) => Some((&*call.receiver, 0)),
            ("full_join_by" | "join_by" | "semi_join_by" | "anti_join_by" | "left_join_by", 3) => {
                Some((&call.args[0], 2))
            }
            _ => None,
        };
        if let Some((Expr::MethodCall(iter), at)) = key
            && iter.method == "iter"
            && iter.args.is_empty()
            && let Some(source) = self.sources.iter().find(|p| p.matches(&iter.receiver))
            && let Expr::Closure(key) = &mut call.args[at]
            && key.inputs.len() == 1
            && let Some(Pat::Ident(binding)) = key.inputs.first()
        {
            self.keys
                .materialize(source.entity(), &binding.ident, &mut key.body);
        }
    }
}
