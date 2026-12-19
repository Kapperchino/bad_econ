use proc_macro2::TokenStream;
use quote::quote;
use syn::{Field, Fields, Ident, ItemStruct, Result, parse2};

fn comptime(field: &Field) -> bool {
    field
        .attrs
        .iter()
        .filter(|attribute| attribute.path().is_ident("cube"))
        .any(|attribute| {
            attribute
                .parse_args::<Ident>()
                .is_ok_and(|argument| argument == "comptime")
        })
}

pub fn expand(item: TokenStream) -> Result<TokenStream> {
    let item: ItemStruct = parse2(item)?;
    let fields = match &item.fields {
        Fields::Named(fields) => Ok(fields
            .named
            .iter()
            .filter(|field| !comptime(field))
            .collect::<Vec<_>>()),
        fields => Err(syn::Error::new_spanned(
            fields,
            "a framed argument needs named fields",
        )),
    }?;
    let names = fields.iter().map(|field| &field.ident);
    let types = fields.iter().map(|field| &field.ty);
    let name = &item.ident;
    let (generics, arguments, bounds) = item.generics.split_for_impl();
    Ok(quote! {
        impl #generics ::bad_econ_compute::system::FrameArg for #name #arguments #bounds {
            fn record(
                argument: &mut <Self as ::cubecl::prelude::LaunchArg>::RuntimeArg,
                contents: &mut ::bad_econ_compute::system::FrameContents,
            ) {
                #(
                    <#types as ::bad_econ_compute::system::FrameArg>::record(
                        &mut argument.#names,
                        contents,
                    );
                )*
            }
        }
    })
}
