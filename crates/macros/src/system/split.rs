use super::{
    guard::{self, Guard},
    path_name, type_name,
};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{
    Expr, ExprIf, Ident, ItemFn, Lit, Pat, Stmt, Type, parse_quote,
    visit::{self, Visit},
};

#[derive(Default)]
struct Uses {
    names: Vec<Ident>,
    bindings: Vec<Ident>,
    assigned: Vec<Ident>,
    opaque: bool,
}

impl<'ast> Visit<'ast> for Uses {
    fn visit_expr_path(&mut self, path: &'ast syn::ExprPath) {
        self.names.extend(path.path.get_ident().cloned());
    }

    fn visit_pat_ident(&mut self, binding: &'ast syn::PatIdent) {
        self.bindings.push(binding.ident.clone());
        visit::visit_pat_ident(self, binding);
    }

    fn visit_expr_assign(&mut self, assign: &'ast syn::ExprAssign) {
        if let Expr::Path(path) = &*assign.left {
            self.assigned.extend(path.path.get_ident().cloned());
        }
        visit::visit_expr_assign(self, assign);
    }

    fn visit_macro(&mut self, _: &'ast syn::Macro) {
        self.opaque = true;
    }
}

struct Capture {
    name: Ident,
    ty: Type,
}

impl Capture {
    fn scalar(local: &syn::Local) -> Option<Type> {
        let ty = match &local.pat {
            Pat::Type(typed) => Some((*typed.ty).clone()),
            _ => match &*local.init.as_ref()?.expr {
                Expr::Lit(literal) => match &literal.lit {
                    Lit::Int(value) => syn::parse_str(value.suffix()).ok(),
                    Lit::Float(value) if value.suffix() == "f32" => Some(parse_quote!(f32)),
                    Lit::Bool(_) => Some(parse_quote!(bool)),
                    _ => None,
                },
                _ => None,
            },
        }?;
        matches!(
            type_name(&ty).as_str(),
            "Ticks" | "u32" | "u64" | "i32" | "bool" | "f32"
        )
        .then_some(ty)
    }

    fn live(prefix: &[Stmt], later: &Uses) -> Option<Vec<Self>> {
        let mut saved = Vec::new();
        for stmt in prefix {
            match stmt {
                Stmt::Local(local) => {
                    let pat = match &local.pat {
                        Pat::Type(typed) => &*typed.pat,
                        pat => pat,
                    };
                    let name = match pat {
                        Pat::Ident(binding)
                            if binding.subpat.is_none() && binding.by_ref.is_none() =>
                        {
                            Some(&binding.ident)
                        }
                        _ => None,
                    }?;
                    if later.names.contains(name) {
                        saved.push(Self {
                            name: name.clone(),
                            ty: Self::scalar(local)?,
                        });
                    }
                    Some(())
                }
                Stmt::Expr(
                    Expr::ForLoop(_) | Expr::MethodCall(_) | Expr::If(_) | Expr::Call(_),
                    _,
                ) => Some(()),
                _ => None,
            }?;
        }
        Some(saved)
    }
}

pub(super) fn split(
    item: &ItemFn,
    table: &syn::Path,
    prefix: &[Stmt],
    branch: &ExprIf,
    plan: TokenStream,
) -> Option<Guard> {
    let condition = &branch.cond;
    let mut before = Uses::default();
    prefix.iter().for_each(|stmt| before.visit_stmt(stmt));
    let names = guard::condition_inputs(condition)?;
    let dependent = names.iter().any(|name| before.bindings.contains(name))
        || !guard::parameters(item, &names).is_empty();
    before.names.extend(names);
    let mut later = Uses::default();
    later.visit_block(&branch.then_branch);
    let captured = Capture::live(prefix, &later)?;
    let row = format!("{}Row", path_name(table));
    let inputs = guard::parameters(item, &before.names);
    let others = inputs
        .iter()
        .map(|arg| &arg.ty)
        .filter(|ty| type_name(ty) != row)
        .collect::<Vec<_>>();
    let checks = others.iter().filter(|ty| !guard::reading(ty));
    let unique =
        before.bindings.iter().enumerate().all(|(at, name)| {
            !before.bindings[..at].contains(name) && !later.bindings.contains(name)
        });
    let supported = dependent
        && unique
        && !before.opaque
        && !later.opaque
        && inputs.len() == others.len() + 1
        && guard::parameters(item, &before.bindings).is_empty()
        && guard::parameters(item, &before.assigned).is_empty();
    let module = format_ident!("__split_{}", item.sig.ident);
    let prepare = format_ident!("__prepare_{}", item.sig.ident);
    let names = captured.iter().map(|field| &field.name).collect::<Vec<_>>();
    let types = captured.iter().map(|field| &field.ty);
    let then = &branch.then_branch;
    let block = &item.block;
    let context = item
        .attrs
        .iter()
        .find(|attr| attr.path().is_ident("model_context"));
    supported.then(|| Guard {
        definition: quote! {
            mod #module {
                use super::*;

                #[::bad_econ_core::record]
                pub struct Saved {
                    __source: u32,
                    #(#names: #types,)*
                }

                #[::bad_econ_core::system(over = #table)]
                #[measure_row_work]
                #context
                pub fn #prepare(#(#inputs,)* __id: ::bad_econ_core::system::RowId, mut __output: ::bad_econ_core::stream::Emit<Saved>) {
                    #(#prefix)*
                    if #condition {
                        __output.emit(Saved { __source: __id.row, #(#names,)* });
                    }
                }
            }
        },
        parameter: quote!(__saved: ComptimeOption<#module::Saved>,),
        selection: quote!(::bad_econ_core::filter::saved::<#module::Saved>(unit),),
        body: quote!({
            #[comptime]
            match &__saved {
                ComptimeOption::Some(__values) => {
                    #(let mut #names = __values.#names;)*
                    #then
                }
                ComptimeOption::None => #block,
            }
        }),
        plan: quote!({
            ::bad_econ_core::filter::split::<#table, #module::#prepare>(
                #plan, standings, &[#(::std::any::TypeId::of::<#checks>()),*],
            )
        }),
    })
}
