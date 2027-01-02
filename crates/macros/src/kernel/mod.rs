mod expression;
mod function;

use crate::syntax::{comptime, named_fields};
pub use function::function;
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{ItemStruct, Result, parse2};

pub fn structure(item: TokenStream) -> Result<TokenStream> {
    let item: ItemStruct = parse2(item)?;
    let name = &item.ident;
    let expanded = format_ident!("{name}Expand");
    let (parameters, args, bounds) = item.generics.split_for_impl();
    let visibility = &item.vis;
    let generics = &item.generics;
    let fields = named_fields(&item, "GPU structures need named fields")?;
    let original = fields.iter().map(|field| &field.ident);
    let declarations = fields.iter().map(|field| {
        let ty = &field.ty;
        let id = &field.ident;
        let vis = &field.vis;
        match (comptime(field), ty) {
            (true, _) => quote!(#vis #id: #ty),
            (false, syn::Type::Reference(r)) => {
                let ty = &r.elem;
                let lt = &r.lifetime;
                quote!(#vis #id: & #lt <#ty as bad_econ_compute::kernel::KernelType>::ExpandType)
            }
            (false, _) => {
                quote!(#vis #id: <#ty as bad_econ_compute::kernel::KernelType>::ExpandType)
            }
        }
    });
    let members = fields.iter().map(|field| {
        let id = &field.ident;
        match comptime(field) {
            true => quote!(#id: self.#id.clone()),
            false => quote!(#id: Symbol::capture(&self.#id,scope,mode)),
        }
    });
    let derives = item
        .attrs
        .iter()
        .filter(|a| a.path().is_ident("expand"))
        .map(|a| a.parse_args::<TokenStream>())
        .collect::<Result<Vec<_>>>()?;
    Ok(quote! {
        #(#[#derives])*
        #visibility struct #expanded #generics #bounds {#(#declarations,)*}
        const _: () = {
            use bad_econ_compute::kernel::prelude::*;
            #[allow(dead_code)]
            fn fields #parameters (value: &#name #args) #bounds {#(let _=&value.#original;)*}
            impl #parameters KernelType for #name #args #bounds {
                type ExpandType=#expanded #args;
            }
            impl #parameters Symbol for #expanded #args #bounds {
                fn capture(&self,scope:&Scope,mode:Capture)->Self{
                    Self{#(#members,)*}
                }
            }
        };
    })
}

pub fn mutable(item: TokenStream) -> Result<TokenStream> {
    let item: ItemStruct = parse2(item)?;
    let expanded = format_ident!("{}Expand", item.ident);
    let (params, args, bounds) = item.generics.split_for_impl();
    let fields = item
        .fields
        .iter()
        .filter(|f| !comptime(f))
        .map(|f| &f.ident);
    Ok(quote! {
        impl #params Assign for #expanded #args #bounds {
            fn __expand_assign_method(&mut self,scope:&Scope,value:Self){
                #(self.#fields.__expand_assign_method(scope,value.#fields);)*
            }
        }
    })
}

pub fn arguments(item: TokenStream) -> Result<TokenStream> {
    let item: ItemStruct = parse2(item)?;
    let name = &item.ident;
    let expanded = format_ident!("{name}Expand");
    let launch = format_ident!("{name}Launch");
    let plan = format_ident!("{name}CompilationArg");
    let (params, args, bounds) = item.generics.split_for_impl();
    let vis = &item.vis;
    let fields = named_fields(&item, "GPU arguments need named fields")?;
    let mut runtime = Vec::new();
    let mut compiled = Vec::new();
    let mut register = Vec::new();
    let mut build = Vec::new();
    for field in fields {
        let id = &field.ident;
        let ty = &field.ty;
        let fv = &field.vis;
        if comptime(field) {
            runtime.push(quote!(#fv #id: #ty));
            compiled.push(quote!(#fv #id: #ty));
            register.push(quote!(#id: input.#id));
            build.push(quote!(#id: plan.#id.clone()));
        } else {
            runtime.push(quote!(#fv #id: <#ty as bad_econ_compute::kernel::LaunchArg>::RuntimeArg));
            compiled.push(
                quote!(#fv #id: <#ty as bad_econ_compute::kernel::LaunchArg>::CompilationArg),
            );
            register.push(quote!(#id: <#ty as bad_econ_compute::kernel::LaunchArg>::register(input.#id,launcher)));
            build.push(quote!(#id: <#ty as bad_econ_compute::kernel::LaunchArg>::expand(&plan.#id,builder)));
        }
    }
    let names = fields.iter().map(|f| &f.ident).collect::<Vec<_>>();
    Ok(quote! {
        #vis struct #launch #params #bounds {#(#runtime,)*}
        #[derive(Clone)]
        #vis struct #plan #params #bounds {#(#compiled,)*}
        impl #params std::fmt::Debug for #plan #args #bounds {
            fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result{
                f.debug_struct(stringify!(#plan))#(.field(stringify!(#names),&self.#names))*.finish()
            }
        }
        impl #params std::hash::Hash for #plan #args #bounds {
            fn hash<H:std::hash::Hasher>(&self,h:&mut H){#(std::hash::Hash::hash(&self.#names,h);)*}
        }
        impl #params PartialEq for #plan #args #bounds {
            fn eq(&self,other:&Self)->bool{true #(&& self.#names==other.#names)*}
        }
        impl #params Eq for #plan #args #bounds {}
        const _:()={
            use bad_econ_compute::kernel::prelude::*;
            impl #params LaunchArg for #name #args #bounds {
                type RuntimeArg=#launch #args;
                type CompilationArg=#plan #args;
                fn register(input: Self::RuntimeArg, launcher:&mut KernelLauncher)->Self::CompilationArg{
                    #plan {#(#register,)*}
                }
                fn expand(plan:&Self::CompilationArg, builder:&mut KernelBuilder)->Self::ExpandType {
                    #expanded {#(#build,)*}
                }
            }
        };
    })
}

pub(crate) fn identity(path: &syn::Path) -> TokenStream {
    let mut owner = path.clone();
    let name = owner.segments.pop().unwrap().into_value().ident;
    owner.segments.pop_punct();
    let target = match owner.segments.last() {
        Some(s) if s.ident.to_string().starts_with(char::is_uppercase) => {
            let method = format_ident!("__expand_{name}_method");
            quote!(bad_econ_compute::kernel::DeviceValue::<#owner>::#method)
        }
        _ => quote!(#path::expand),
    };
    quote!(::std::any::Any::type_id(&#target))
}
