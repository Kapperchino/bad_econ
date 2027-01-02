use super::expression::Lower;
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{
    FnArg, ImplItem, Item, Pat, Result, ReturnType, Signature, TraitItem, Type, parse_quote, parse2,
};

fn expanded_type(ty: &Type) -> Type {
    match ty {
        Type::Reference(r) => {
            let t = expanded_type(&r.elem);
            let m = &r.mutability;
            let lt = &r.lifetime;
            parse_quote!(& #lt #m #t)
        }
        Type::Tuple(tuple) => {
            let fields = tuple.elems.iter().map(expanded_type);
            parse_quote!((#(#fields,)*))
        }
        _ => parse_quote!(<#ty as bad_econ_compute::kernel::prelude::KernelType>::ExpandType),
    }
}

fn signature(original: &mut Signature, lower: &mut Lower) -> Signature {
    let mut result = original.clone();
    result.inputs.clear();
    let name = &original.ident;
    let receiver = original.receiver().cloned();
    if let Some(arg) = &receiver {
        result.inputs.push(FnArg::Receiver(arg.clone()));
        result.ident = format_ident!("__expand_{name}_method");
    } else {
        result.ident = format_ident!("__expand_{name}");
    }
    result
        .inputs
        .push(parse_quote!(__scope:&bad_econ_compute::kernel::prelude::Scope));
    for arg in &mut original.inputs {
        if let FnArg::Typed(arg) = arg {
            let fixed = arg.attrs.iter().any(|a| a.path().is_ident("comptime"));
            arg.attrs.clear();
            let mut formal = arg.clone();
            if let Pat::Ident(id) = &*arg.pat {
                if fixed {
                    lower.fixed.insert(id.ident.to_string());
                }
                if matches!(*arg.ty, Type::Reference(_)) {
                    lower.references.insert(id.ident.to_string());
                }
            }
            if !fixed {
                formal.ty = Box::new(expanded_type(&arg.ty));
            }
            result.inputs.push(FnArg::Typed(formal));
        }
    }
    if let ReturnType::Type(_, ty) = &mut result.output
        && !(receiver.is_some() && matches!(ty.as_ref(),Type::Path(p) if p.path.is_ident("Self")))
    {
        **ty = expanded_type(ty);
    }
    result
}

fn expanded_path(ty: &Type) -> Type {
    let mut ty = ty.clone();
    if let Type::Path(p) = &mut ty
        && let Some(last) = p.path.segments.last_mut()
    {
        last.ident = format_ident!("{}Expand", last.ident);
    }
    ty
}

fn placeholder() -> syn::Block {
    parse_quote!({ panic!("device function used outside shader compilation") })
}

fn locals(sig: &Signature, body: TokenStream) -> TokenStream {
    let mutable = sig.inputs.iter().filter_map(|arg| match arg {
        FnArg::Typed(arg) if !matches!(arg.ty.as_ref(), Type::Reference(_)) => {
            match arg.pat.as_ref() {
                Pat::Ident(id) if id.mutability.is_some() => Some(&id.ident),
                _ => None,
            }
        }
        _ => None,
    });
    quote!({#(let mut #mutable=#mutable.capture(__scope,Capture::Local);)* #body})
}

pub fn function(item: TokenStream) -> Result<TokenStream> {
    let item: Item = parse2(item)?;
    let support = quote!(
        use bad_econ_compute::kernel::prelude::*;
    );
    let lint = quote!(#[allow(dead_code,unused_variables,unused_mut,unused_imports,unused_parens,clippy::all)]);
    match item {
        Item::Fn(mut f) => {
            let mut lower = Lower::default();
            let mut sig = signature(&mut f.sig, &mut lower);
            sig.ident = format_ident!("expand");
            let body = locals(&sig, lower.block(&f.block)?);
            let vis = &f.vis;
            let name = &f.sig.ident;

            Ok(quote! {
                #lint #vis mod #name{
                    use super::*;
                    #support
                    pub #sig #body
                }
            })
        }
        Item::Impl(mut item) => {
            let mut functions = Vec::new();
            let mut methods = Vec::new();
            let ty = &item.self_ty;
            let ext = expanded_path(ty);
            let (params, _, bounds) = item.generics.split_for_impl();
            let mut attached = TokenStream::new();
            let mut extension = TokenStream::new();
            if let Some((_, path, _)) = &item.trait_ {
                let extra = expanded_path(&parse_quote!(#path));
                extension = quote!(#extra for);
            }
            for i in &mut item.items {
                match i {
                    ImplItem::Fn(method) => {
                        let mut lower = Lower {
                            owner: Some(*ty.clone()),
                            ..Lower::default()
                        };
                        let sig = signature(&mut method.sig, &mut lower);
                        let body = locals(&sig, lower.block(&method.block)?);
                        let vis = &method.vis;
                        if item.trait_.is_some() {
                            method.block = placeholder();
                        }
                        match sig.receiver() {
                            Some(_) => methods.push(quote!(#vis #sig #body)),
                            None => functions.push(quote!(#vis #sig #body)),
                        }
                    }
                    ImplItem::Type(t) => attached.extend(quote!(#t)),
                    _ => (),
                }
            }
            if item.trait_.is_none() {
                item.items.retain(|i| !matches!(i, ImplItem::Fn(_)));
            }
            let receiver = (!methods.is_empty()).then(
                || quote!(#lint impl #params #extension #ext #bounds{#attached #(#methods)*}),
            );
            let associated = match item.trait_.is_some() {
                true => {
                    for f in functions {
                        item.items.push(parse2(f)?);
                    }
                    quote!()
                }
                false => quote!(#lint impl #params #ty #bounds{#(#functions)*}),
            };
            Ok(quote! {
                #lint #item
                #lint const _:()={
                    #support
                    #associated
                    #receiver
                };
            })
        }
        Item::Trait(mut item) => {
            let name = &item.ident;
            let ext = format_ident!("{name}Expand");
            let vis = &item.vis;
            let mut methods = Vec::new();
            let mut associated = Vec::new();
            let mut attached = Vec::new();
            let mut bindings = Vec::new();
            for i in &mut item.items {
                match i {
                    TraitItem::Fn(f) => {
                        let mut lower = Lower::default();
                        let sig = signature(&mut f.sig, &mut lower);
                        let body = match f.default.take() {
                            Some(block) => {
                                f.default = Some(placeholder());
                                lower.block(&block)?
                            }
                            None => quote!(;),
                        };
                        match sig.receiver() {
                            Some(_) => methods.push(quote!(#sig #body)),
                            None => associated.push(parse2(quote!(#sig #body))?),
                        }
                    }
                    TraitItem::Type(t) => {
                        let id = &t.ident;
                        attached.push(quote!(#t));
                        bindings.push(quote!(#id=Self::#id));
                    }
                    _ => (),
                }
            }
            item.items.extend(associated);
            let receiver = (!methods.is_empty()).then(|| {
                item.supertraits
                    .push(parse_quote!(KernelType<ExpandType:#ext<#(#bindings),*>>));
                quote!(#vis trait #ext{#(#attached)* #(#methods)*})
            });
            Ok(quote!(#lint #item #receiver))
        }
        item => Err(syn::Error::new_spanned(
            item,
            "expected a device function or methods",
        )),
    }
}
