use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Fields, ItemStruct, Result, parse2};

pub fn expand(item: TokenStream) -> Result<TokenStream> {
    let item: ItemStruct = parse2(item)?;
    let fields = match &item.fields {
        Fields::Named(fields) => Ok(&fields.named),
        fields => Err(syn::Error::new_spanned(
            fields,
            "a bundle needs named parts",
        )),
    }?;
    let name = &item.ident;
    let expanded = format_ident!("{name}Expand");
    let names = fields.iter().map(|field| &field.ident);
    let parts = fields.iter().map(|field| &field.ty).collect::<Vec<_>>();
    let lists = [
        ("tables", quote!(&'static str)),
        ("opened", quote!(&'static str)),
        (
            "resources",
            quote!(::bad_econ_compute::system::ResourceTouch),
        ),
        ("looks", quote!(&'static str)),
        ("tallies", quote!(::bad_econ_compute::system::TallyUse)),
        ("configs", quote!(::bad_econ_compute::system::ConfigId)),
        ("indexes", quote!(::bad_econ_compute::system::IndexId)),
        ("surveys", quote!(::bad_econ_compute::system::Survey)),
        ("gifts", quote!(::bad_econ_compute::system::Gift)),
    ]
    .map(|(method, item)| {
        let method = format_ident!("{method}");
        quote! {
            fn #method() -> Vec<#item> {
                [#(<#parts as ::bad_econ_compute::system::SystemParam>::#method()),*].concat()
            }
        }
    });
    Ok(quote! {
        #[derive(::cubecl::prelude::CubeType)]
        #item

        impl ::bad_econ_compute::system::SystemParam for #name {
            fn scope(
                scope: &dyn Fn(::bad_econ_compute::system::View) -> ::bad_econ_compute::system::AccessScope,
            ) -> ::bad_econ_compute::system::AccessScope {
                let bundled = |view: ::bad_econ_compute::system::View| scope(view.bundled());
                [#(<#parts as ::bad_econ_compute::system::SystemParam>::scope(&bundled)),*]
                    .into_iter()
                    .max()
                    .unwrap_or_default()
            }

            fn loose(
                scope: &dyn Fn(::bad_econ_compute::system::View) -> ::bad_econ_compute::system::AccessScope,
            ) -> Vec<&'static str> {
                let bundled = |view: ::bad_econ_compute::system::View| scope(view.bundled());
                [#(<#parts as ::bad_econ_compute::system::SystemParam>::loose(&bundled)),*].concat()
            }

            fn spare() -> ::bad_econ_compute::system::Spare {
                ::bad_econ_compute::system::Spare::joined([
                    #(<#parts as ::bad_econ_compute::system::SystemParam>::spare()),*
                ])
            }

            #(#lists)*

            fn stand_ins() -> ::bad_econ_compute::system::StandIns {
                [#(<#parts as ::bad_econ_compute::system::SystemParam>::stand_ins()),*]
                    .into_iter()
                    .fold(
                        ::bad_econ_compute::system::StandIns::Known(Vec::new()),
                        ::bad_econ_compute::system::StandIns::joined,
                    )
            }

            fn fetch(unit: &::bad_econ_compute::system::Unit<'_>) -> Self::ExpandType {
                #expanded {
                    #(#names: <#parts as ::bad_econ_compute::system::SystemParam>::fetch(unit),)*
                }
            }
        }
    })
}
