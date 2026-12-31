use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::BTreeMap;
use syn::{
    Expr, Ident, Item, ItemFn, Result, Stmt, parse_quote,
    visit_mut::{self, VisitMut},
};

enum Helper {
    Query(Ident),
    Scalar(Ident),
}

#[derive(Default)]
struct Calls(BTreeMap<Ident, Helper>);

impl VisitMut for Calls {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        let wrapped = matches!(expr, Expr::Call(call) if matches!(&*call.func,
            Expr::Path(path) if path.path.is_ident("query") || path.path.is_ident("query_one")));
        match expr {
            Expr::Call(call) if wrapped && matches!(call.args.first(), Some(Expr::Call(_))) => {
                if let Some(Expr::Call(inner)) = call.args.first_mut()
                    && let Expr::Path(path) = &*inner.func
                    && let Some(name) = path.path.get_ident()
                    && let Some(Helper::Query(target)) = self.0.get(name)
                {
                    inner.func = parse_quote!(#target);
                }
            }
            _ => visit_mut::visit_expr_mut(self, expr),
        }
        if let Expr::Call(call) = expr
            && let Expr::Path(path) = &*call.func
            && let Some(name) = path.path.get_ident()
            && let Some(helper) = self.0.get(name)
        {
            let args = &call.args;
            *expr = match helper {
                Helper::Scalar(name) => parse_quote!(#name(#args)),
                Helper::Query(name) => parse_quote!(query(#name(#args))),
            };
        }
    }
}

impl Calls {
    fn infer<'a>(
        functions: impl Iterator<Item = &'a ItemFn> + Clone,
        prefix: Option<&Ident>,
    ) -> Result<Self> {
        let mut calls = Self::default();
        let mut changed = true;
        while changed {
            changed = false;
            for function in functions.clone() {
                let source = &function.sig.ident;
                if !matches!(calls.0.get(source), Some(Helper::Query(_))) {
                    let mut probe = function.clone();
                    calls.visit_block_mut(&mut probe.block);
                    super::calculation(&mut probe.sig, &mut probe.block)?;
                    let name = match prefix {
                        Some(prefix) => format_ident!("local_{prefix}_{source}"),
                        None => source.clone(),
                    };
                    if probe.sig.inputs.len() > function.sig.inputs.len() {
                        calls.0.insert(source.clone(), Helper::Query(name));
                        changed = true;
                    }
                }
            }
        }
        if let Some(prefix) = prefix {
            for function in functions {
                let name = &function.sig.ident;
                calls
                    .0
                    .entry(name.clone())
                    .or_insert_with(|| Helper::Scalar(format_ident!("local_{prefix}_{name}")));
            }
        }
        Ok(calls)
    }
}

pub(in crate::model) fn infer(items: &mut [Item]) -> Result<()> {
    let functions = items.iter().filter_map(|item| match item {
        Item::Fn(function) => Some(function),
        _ => None,
    });
    let mut calls = Calls::infer(functions, None)?;
    if !calls.0.is_empty() {
        items.iter_mut().for_each(|item| calls.visit_item_mut(item));
    }
    Ok(())
}

pub(in crate::model) fn helpers(rule: &mut ItemFn) -> Result<TokenStream> {
    let mut functions = Vec::new();
    for stmt in std::mem::take(&mut rule.block.stmts) {
        match stmt {
            Stmt::Item(Item::Fn(function)) => functions.push(function),
            _ => rule.block.stmts.push(stmt),
        }
    }
    let prefix = &rule.sig.ident;
    let mut calls = Calls::infer(functions.iter(), Some(prefix))?;
    let definitions = functions
        .iter_mut()
        .map(|function| {
            function.sig.ident = format_ident!("local_{prefix}_{}", function.sig.ident);
            calls.visit_block_mut(&mut function.block);
            quote!(#[::bad_econ_core::calculation] #function)
        })
        .collect();
    if !calls.0.is_empty() {
        calls.visit_block_mut(&mut rule.block);
    }
    Ok(definitions)
}

#[derive(Default)]
struct Methods(std::collections::BTreeSet<Ident>);

impl VisitMut for Methods {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match expr {
            Expr::Call(call) if matches!(&*call.func, Expr::Path(p) if p.path.is_ident("query") || p.path.is_ident("query_one")) =>
                {}
            _ => {
                visit_mut::visit_expr_mut(self, expr);
                if let Expr::MethodCall(call) = expr
                    && matches!(&*call.receiver, Expr::Path(path) if path.path.is_ident("self"))
                    && self.0.contains(&call.method)
                {
                    *expr = parse_quote!(query(#call));
                }
            }
        }
    }
}

pub(super) fn methods(implementation: &mut syn::ItemImpl) -> Result<()> {
    let mut calls = Methods::default();
    let mut previous = None;
    while previous != Some(calls.0.len()) {
        previous = Some(calls.0.len());
        for item in &implementation.items {
            if let syn::ImplItem::Fn(method) = item
                && !calls.0.contains(&method.sig.ident)
            {
                let mut probe = method.clone();
                calls.visit_block_mut(&mut probe.block);
                super::calculation(&mut probe.sig, &mut probe.block)?;
                if probe.sig.inputs.len() > method.sig.inputs.len() {
                    calls.0.insert(method.sig.ident.clone());
                }
            }
        }
    }
    calls.visit_item_impl_mut(implementation);
    Ok(())
}
