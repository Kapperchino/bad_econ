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
            && let Expr::Path(path) = &mut *call.func
            && path.path.segments.len() == 1
            && let Some(segment) = path.path.segments.first_mut()
            && let Some(helper) = self.0.get(&segment.ident)
        {
            match helper {
                Helper::Scalar(name) => segment.ident = name.clone(),
                Helper::Query(name) => {
                    segment.ident = name.clone();
                    *expr = parse_quote!(query(#call));
                }
            }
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
                let delegated = match expr {
                    Expr::MethodCall(call) => match &*call.receiver {
                        Expr::Path(path) if path.path.is_ident("self") => {
                            self.0.contains(&call.method)
                        }
                        Expr::Struct(record) if record.path.is_ident("Self") => {
                            self.0.contains(&call.method)
                        }
                        _ => false,
                    },
                    Expr::Call(call)
                        if let Expr::Path(path) = &*call.func
                            && path.path.segments.len() == 2
                            && path.path.segments[0].ident == "Self" =>
                    {
                        self.0.contains(&path.path.segments[1].ident)
                    }
                    _ => false,
                };
                if delegated {
                    *expr = parse_quote!(query(#expr));
                }
            }
        }
    }
}

pub(in crate::model) fn methods(implementation: &mut syn::ItemImpl) -> Result<()> {
    let mut calls = Methods::default();
    let mut previous = None;
    while previous != Some(calls.0.len()) {
        previous = Some(calls.0.len());
        for item in &implementation.items {
            if let syn::ImplItem::Fn(method) = item
                && !crate::syntax::marked(&method.attrs, "model")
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

#[derive(Default, Clone)]
struct Operations(BTreeMap<Ident, String>);

impl Operations {
    fn intrinsic(&self, call: &syn::ExprMethodCall) -> Option<Expr> {
        let Expr::Path(receiver) = &*call.receiver else {
            None?
        };
        let ty = self.0.get(receiver.path.get_ident()?)?;
        match (
            ty.as_str(),
            call.method.to_string().as_str(),
            call.args.len(),
        ) {
            ("Choice", "minimum" | "selected", 0) | ("SearchPlan", "routes", 4) => {
                Some(parse_quote!(query(#call)))
            }
            ("Folded", "total", 0) => {
                Some(parse_quote!(query(::bad_econ_core::model::query::measure(&#receiver))))
            }
            _ => None,
        }
    }
}

impl VisitMut for Operations {
    fn visit_block_mut(&mut self, block: &mut syn::Block) {
        let outer = self.clone();
        for stmt in &mut block.stmts {
            self.visit_stmt_mut(stmt);
            if let Stmt::Local(local) = stmt
                && let syn::Pat::Ident(binding) = &local.pat
            {
                self.0.remove(&binding.ident);
                if let Some(init) = &local.init
                    && let Expr::Call(call) = &*init.expr
                    && let Expr::Path(p) = &*call.func
                    && let Some(ty) = p.path.segments.iter().rev().nth(1)
                {
                    self.0.insert(binding.ident.clone(), ty.ident.to_string());
                }
            }
        }
        *self = outer;
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match expr {
            Expr::Call(call) if matches!(&*call.func, Expr::Path(p) if p.path.is_ident("query") || p.path.is_ident("query_one")) =>
                {}
            Expr::MethodCall(call) if let Some(op) = self.intrinsic(call) => *expr = op,
            Expr::Closure(_) => (),
            _ => visit_mut::visit_expr_mut(self, expr),
        }
    }
}

pub(super) fn operations(sig: &syn::Signature, block: &mut syn::Block) {
    let mut ops = Operations::default();
    for input in &sig.inputs {
        if let syn::FnArg::Typed(arg) = input
            && let syn::Pat::Ident(name) = &*arg.pat
        {
            let ty = match &*arg.ty {
                syn::Type::Reference(r) => &*r.elem,
                ty => ty,
            };
            ops.0
                .insert(name.ident.clone(), crate::columns::type_name(ty));
        }
    }
    ops.visit_block_mut(block);
}
