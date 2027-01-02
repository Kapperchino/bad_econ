use crate::syntax::{comptime, named_fields};
use proc_macro2::TokenStream;
use quote::quote;
use syn::{ItemStruct, Result, parse2};

pub fn expand(item: TokenStream) -> Result<TokenStream> {
    let item: ItemStruct = parse2(item)?;
    let fields = named_fields(&item, "a framed argument needs named fields")?
        .iter()
        .filter(|field| !comptime(field))
        .collect::<Vec<_>>();
    let names = fields.iter().map(|field| &field.ident);
    let types = fields.iter().map(|field| &field.ty);
    let name = &item.ident;
    let (generics, arguments, bounds) = item.generics.split_for_impl();
    Ok(quote! {
        impl #generics bad_econ_compute::system::FrameArg for #name #arguments #bounds {
            fn record(
                argument: &mut <Self as bad_econ_compute::kernel::prelude::LaunchArg>::RuntimeArg,
                contents: &mut bad_econ_compute::system::FrameContents,
            ) {
                #(
                    <#types as bad_econ_compute::system::FrameArg>::record(
                        &mut argument.#names,
                        contents,
                    );
                )*
            }
        }
    })
}
