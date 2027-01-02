mod infer;
pub(crate) use infer::row;
mod lower;
use crate::{
    columns::{argument, type_name},
    syntax::{comptime, marked, named_fields},
};
use lower::Lower;
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{
    Error, FnArg, ImplItem, Item, ItemFn, ItemStruct, Result, ReturnType, parse_quote, parse2,
};

pub fn calculation(input: TokenStream) -> Result<TokenStream> {
    let mut item = parse2(input)?;
    let shader = methods(&mut item)?;
    crate::model::calculation::lower(&mut item);
    Ok(quote!(#[cube(debug_symbols)] #item #shader))
}

fn record_type(ty: &syn::Type) -> Result<syn::Type> {
    match ty {
        syn::Type::Path(path) if path.path.get_ident().is_some() => {
            let layout = format_ident!("{}Shader", type_name(ty));
            Ok(parse_quote!(#layout))
        }
        _ => Err(Error::new_spanned(ty, "expected a named shader record")),
    }
}

pub fn record(input: TokenStream) -> Result<TokenStream> {
    let item: ItemStruct = parse2(input)?;
    let layout = format_ident!("{}Shader", item.ident);
    let visibility = &item.vis;
    let fields = named_fields(&item, "shader records need named fields")?
        .iter()
        .map(|field| {
            let id = &field.ident;
            let visibility = &field.vis;
            let ty = match type_name(&field.ty).as_str() {
                "u32" | "bool" => quote!(bad_econ_compute::system::shader::Value),
                _ => Err(Error::new_spanned(
                    &field.ty,
                    "shader records hold u32 and bool fields",
                ))?,
            };
            Ok(quote!(#visibility #id: #ty))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(quote! {
        #[derive(Clone, Copy)]
        #visibility struct #layout { #(#fields,)* }
    })
}

pub fn input(item: TokenStream) -> Result<TokenStream> {
    let item: ItemStruct = parse2(item)?;
    let name = &item.ident;
    let fields = named_fields(&item, "shader arguments need named fields")?;
    let layout = format_ident!("{name}Shader");
    let visibility = &item.vis;
    let mut declarations = Vec::new();
    let mut bindings = Vec::new();
    for field in fields {
        let id = &field.ident;
        let ty = &field.ty;
        if comptime(field) {
            declarations.push(quote!(#id: #ty));
            bindings.push(quote!(#id: input.#id.clone()));
        } else {
            declarations
                .push(quote!(#id: <#ty as bad_econ_compute::system::shader::ShaderInput>::Fields));
            bindings.push(quote!(#id: <#ty as bad_econ_compute::system::shader::ShaderInput>::bind(&mut input.#id, frame)?));
        }
    }
    Ok(quote! {
        #[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
        #visibility struct #layout {
            #(#declarations,)*
        }

        impl bad_econ_compute::system::shader::ShaderInput for #name {
            type Fields = #layout;

            fn bind(
                input: &mut Self::RuntimeArg,
                frame: &mut bad_econ_compute::system::FrameContents,
            ) -> Option<#layout> {
                Some(#layout { #(#bindings,)* })
            }
        }
    })
}

pub fn kernel(item: &ItemFn) -> Result<TokenStream> {
    let name = &item.sig.ident;
    let args = item.sig.inputs.iter().collect::<Vec<_>>();
    let explicit = marked(&item.attrs, "shader");
    let selected = match args.as_slice() {
        [FnArg::Typed(config), FnArg::Typed(members)]
            if type_name(&members.ty) == "Members" && item.sig.generics.params.is_empty() =>
        {
            argument(&config.ty, "Config").and_then(|ty| {
                let input = &config.pat;
                let members = &members.pat;
                let layout = match explicit {
                    true => quote! {
                        type Fields = <#ty as __shader::ShaderInput>::Fields;
                        let fields = <#ty as __shader::ShaderInput>::bind(input, &mut frame)?;
                    },
                    false => infer::layout(item, ty, input, members)?,
                };
                let mut block = item.block.clone();
                Lower::block(&mut block);
                Some(quote! {
                    #[allow(unused_mut)]
                    fn shader(
                        input: &mut bad_econ_compute::system::Input<Self>,
                        target: bad_econ_compute::system::shader::Target,
                    ) -> Option<bad_econ_compute::system::shader::Prepared> {
                        use bad_econ_compute::system::shader as __shader;
                        let mut frame = bad_econ_compute::system::FrameContents::default();
                        #layout
                        static SHADERS: __shader::Shaders<Fields> = __shader::Shaders::new();
                        SHADERS.prepare(stringify!(#name), target, frame, fields, |__code, #input| {
                            let #members = __code.members();
                            #block
                        })
                    }
                })
            })
        }
        _ => None,
    };
    match (selected, explicit) {
        (Some(code), _) => Ok(code),
        (None, false) => Ok(TokenStream::new()),
        (None, true) => Err(Error::new_spanned(
            &item.sig,
            "a shader needs a concrete Config followed by Members",
        )),
    }
}

pub fn methods(item: &mut Item) -> Result<TokenStream> {
    match item {
        Item::Impl(implementation) if marked(&implementation.attrs, "shader") => {
            implementation
                .attrs
                .retain(|a| !a.path().is_ident("shader"));
            let mut methods = implementation.clone();
            let layout = format_ident!("{}Shader", type_name(&methods.self_ty));
            *methods.self_ty = parse_quote!(#layout);
            methods
                .items
                .iter_mut()
                .filter_map(|item| match item {
                    ImplItem::Fn(method) => Some(method),
                    _ => None,
                })
                .try_for_each(lower_method)?;
            Ok(quote!(#methods))
        }
        _ => Ok(TokenStream::new()),
    }
}

fn lower_method(method: &mut syn::ImplItemFn) -> Result<()> {
    let signature = &mut method.sig;
    signature
        .receiver()
        .filter(|receiver| receiver.reference.is_some())
        .ok_or_else(|| Error::new_spanned(&signature, "a shader method borrows its receiver"))?;
    for arg in &mut signature.inputs {
        match arg {
            FnArg::Receiver(_) => {}
            FnArg::Typed(typed)
                if marked(&typed.attrs, "comptime") || marked(&typed.attrs, "fixed") =>
            {
                typed.attrs.retain(|attr| {
                    !attr.path().is_ident("comptime") && !attr.path().is_ident("fixed")
                });
            }
            FnArg::Typed(typed) if type_name(&typed.ty) == "u32" => {
                *typed.ty = parse_quote!(impl bad_econ_compute::system::shader::Operand);
            }
            FnArg::Typed(typed) => *typed.ty = record_type(&typed.ty)?,
        }
    }
    signature.inputs.insert(
        1,
        parse_quote!(__code: &bad_econ_compute::system::shader::Builder),
    );
    match &mut signature.output {
        ReturnType::Default => {}
        ReturnType::Type(_, ty) if matches!(type_name(ty).as_str(), "u32" | "bool") => {
            **ty = parse_quote!(bad_econ_compute::system::shader::Value);
        }
        ReturnType::Type(_, ty) => **ty = record_type(ty)?,
    }
    Lower::block(&mut method.block);
    Ok(())
}
