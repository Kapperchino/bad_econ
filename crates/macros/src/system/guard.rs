use super::{Form, Over, SystemArguments, path_name, type_name};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{
    Expr, FnArg, ItemFn, Pat, Stmt, Type,
    visit::{self, Visit},
};

enum Inputs {
    Known(Vec<syn::Ident>),
    Opaque,
}

impl<'ast> Visit<'ast> for Inputs {
    fn visit_expr_path(&mut self, path: &'ast syn::ExprPath) {
        if let Self::Known(names) = self {
            names.extend(path.path.get_ident().cloned());
        }
    }

    fn visit_expr(&mut self, expr: &'ast Expr) {
        match expr {
            Expr::Path(_)
            | Expr::Call(_)
            | Expr::MethodCall(_)
            | Expr::Binary(_)
            | Expr::Unary(_)
            | Expr::Field(_)
            | Expr::Paren(_)
            | Expr::Lit(_) => visit::visit_expr(self, expr),
            Expr::Reference(reference) if reference.mutability.is_none() => {
                visit::visit_expr(self, expr)
            }
            _ => *self = Self::Opaque,
        }
    }
}

pub(super) fn condition_inputs(condition: &Expr) -> Option<Vec<syn::Ident>> {
    let mut input = Inputs::Known(Vec::new());
    input.visit_expr(condition);
    match input {
        Inputs::Known(names) => Some(names),
        Inputs::Opaque => None,
    }
}

pub(super) fn parameters<'a>(item: &'a ItemFn, names: &[syn::Ident]) -> Vec<&'a syn::PatType> {
    item.sig
        .inputs
        .iter()
        .filter_map(|arg| match arg {
            FnArg::Typed(typed) => match &*typed.pat {
                Pat::Ident(pat) if names.contains(&pat.ident) => Some(typed),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

pub(super) fn reading(ty: &Type) -> bool {
    crate::columns::argument(ty, &type_name(ty)).is_some_and(|t| type_name(t) == "Reading")
}

#[derive(Default)]
pub(super) struct Guard {
    pub definition: TokenStream,
    pub parameter: TokenStream,
    pub selection: TokenStream,
    pub body: TokenStream,
    pub plan: TokenStream,
}

impl Guard {
    pub fn of(item: &ItemFn, args: &SystemArguments, plan: TokenStream) -> Self {
        let candidate = match (args, item.block.stmts.as_slice()) {
            (
                SystemArguments {
                    form: Form::Rows,
                    over: Over::Table(table),
                    per: None,
                    lanes: None,
                    filter: None,
                },
                [prefix @ .., Stmt::Expr(Expr::If(branch), _)],
            ) if branch.else_branch.is_none()
                && branch.attrs.is_empty()
                && item.sig.generics.params.is_empty()
                && item.attrs.iter().all(|a| {
                    a.path().is_ident("transition") || a.path().is_ident("model_context")
                }) =>
            {
                match prefix {
                    [] => Self::lift(item, table, branch, plan.clone()),
                    _ => super::split::split(item, table, prefix, branch, plan.clone()),
                }
            }
            _ => None,
        };
        let block = &item.block;
        candidate.unwrap_or_else(|| Self {
            body: quote!(#block),
            plan,
            ..Self::default()
        })
    }

    fn lift(
        item: &ItemFn,
        table: &syn::Path,
        branch: &syn::ExprIf,
        plan: TokenStream,
    ) -> Option<Self> {
        let condition = &branch.cond;
        let names = condition_inputs(condition)?;
        let row = format!("{}Row", path_name(table));
        let parameters = parameters(item, &names);
        let supported = parameters.iter().any(|arg| type_name(&arg.ty) == row)
            && parameters
                .iter()
                .all(|arg| type_name(&arg.ty) == row || reading(&arg.ty));
        let guard = format_ident!("__active_{}", item.sig.ident);
        let then = &branch.then_branch;
        let selection = quote!(::bad_econ_core::filter::Selection);
        let context = item
            .attrs
            .iter()
            .find(|attr| attr.path().is_ident("model_context"));
        supported.then(|| Self {
            definition: quote! {
                #[::bad_econ_core::filter(over = #table)]
                #[measure_row_work]
                #context
                fn #guard(#(#parameters),*) -> bool { #condition }
            },
            parameter: quote!(#[comptime] __selection: #selection,),
            selection: quote!(#selection::of(unit),),
            body: quote!({
                let __admitted = if comptime!(__selection == #selection::Packed) {
                    true.runtime()
                } else {
                    #condition
                };
                if __admitted #then
            }),
            plan: quote!(<#guard as ::bad_econ_core::filter::Filter>::automatic(#plan)),
        })
    }
}
