use crate::syntax::named_fields;
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{ItemStruct, Result, parse2};

pub fn expand(options: TokenStream, item: TokenStream) -> Result<TokenStream> {
    let mut item: ItemStruct = parse2(item)?;
    for field in &mut item.fields {
        crate::model::calculation::optional(&mut field.ty);
    }
    let deref = crate::model::calculation::deref(&mut item)?;
    let fields = named_fields(&item, "a bundle needs named parts")?;
    let name = &item.ident;
    let expanded = format_ident!("{name}Expand");
    let (parameters, arguments, bounds) = item.generics.split_for_impl();
    let (binding, port) = match parse2::<Option<syn::Ident>>(options)? {
        None => (name.clone(), quote!()),
        Some(mode) if mode == "port" => {
            let binding = format_ident!("{name}Binding");
            let visibility = &item.vis;
            let port = quote! {
                #[doc(hidden)]
                #visibility struct #binding #parameters (
                    ::std::marker::PhantomData<#name #arguments>
                ) #bounds;

                impl #parameters bad_econ_compute::kernel::prelude::KernelType for #binding #arguments #bounds {
                    type ExpandType = <#name #arguments as bad_econ_compute::kernel::prelude::KernelType>::ExpandType;
                }

                impl #parameters ::bad_econ_core::settlement::Port for #name #arguments #bounds {
                    type Binding = #binding #arguments;
                }
            };
            (binding, port)
        }
        Some(mode) => Err(syn::Error::new_spanned(mode, "expected port"))?,
    };
    let names = fields.iter().map(|field| &field.ident);
    let parts = fields.iter().map(|field| &field.ty).collect::<Vec<_>>();
    let lists = [
        ("tables", quote!(&'static str)),
        ("opened", quote!(&'static str)),
        ("resources", quote!(bad_econ_compute::system::ResourceTouch)),
        ("looks", quote!(&'static str)),
        ("tallies", quote!(bad_econ_compute::system::TallyUse)),
        ("configs", quote!(bad_econ_compute::system::ConfigId)),
        ("indexes", quote!(bad_econ_compute::system::IndexId)),
        ("surveys", quote!(bad_econ_compute::system::Survey)),
        ("gifts", quote!(bad_econ_compute::system::Gift)),
    ]
    .map(|(method, item)| {
        let method = format_ident!("{method}");
        quote! {
            fn #method() -> Vec<#item> {
                [#(<#parts as bad_econ_compute::system::SystemParam>::#method()),*].concat()
            }
        }
    });
    Ok(quote! {
        #[derive(bad_econ_compute::kernel::prelude::KernelType)]
        #item
        #deref
        #port

        impl #parameters bad_econ_compute::system::SystemParam for #binding #arguments #bounds {
            fn scope(
                scope: &dyn Fn(bad_econ_compute::system::View) -> bad_econ_compute::system::AccessScope,
            ) -> bad_econ_compute::system::AccessScope {
                let bundled = |view: bad_econ_compute::system::View| scope(view.bundled());
                [#(<#parts as bad_econ_compute::system::SystemParam>::scope(&bundled)),*]
                    .into_iter()
                    .max()
                    .unwrap_or_default()
            }

            fn loose(
                scope: &dyn Fn(bad_econ_compute::system::View) -> bad_econ_compute::system::AccessScope,
            ) -> Vec<&'static str> {
                let bundled = |view: bad_econ_compute::system::View| scope(view.bundled());
                [#(<#parts as bad_econ_compute::system::SystemParam>::loose(&bundled)),*].concat()
            }

            fn spare() -> bad_econ_compute::system::Spare {
                bad_econ_compute::system::Spare::joined([
                    #(<#parts as bad_econ_compute::system::SystemParam>::spare()),*
                ])
            }

            #(#lists)*

            fn stand_ins() -> bad_econ_compute::system::StandIns {
                [#(<#parts as bad_econ_compute::system::SystemParam>::stand_ins()),*]
                    .into_iter()
                    .fold(
                        bad_econ_compute::system::StandIns::Known(Vec::new()),
                        bad_econ_compute::system::StandIns::joined,
                    )
            }

            fn fetch(unit: &bad_econ_compute::system::Unit<'_>) -> Self::ExpandType {
                #expanded {
                    #(#names: <#parts as bad_econ_compute::system::SystemParam>::fetch(unit),)*
                }
            }
        }
    })
}
