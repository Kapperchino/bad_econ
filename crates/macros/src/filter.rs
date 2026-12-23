use crate::syntax::setting;
use proc_macro2::TokenStream;
use quote::quote;
use syn::{
    ItemFn, Path, Result,
    parse::{ParseStream, Parser},
    parse2,
};

pub fn expand(arguments: TokenStream, item: TokenStream) -> Result<TokenStream> {
    let over = |input: ParseStream| setting::<Path>(input, "over");
    let table = over.parse2(arguments)?;
    let item: ItemFn = parse2(item)?;
    let attributes = &item.attrs;
    let visibility = &item.vis;
    let name = &item.sig.ident;
    let inputs = item.sig.inputs.iter();
    let block = &item.block;
    Ok(quote! {
        #[::bad_econ_compute::system(over = #table)]
        #(#attributes)*
        #visibility fn #name(
            #(#inputs,)*
            admitted_row: ::bad_econ_core::system::RowId,
            mut admitted: ::bad_econ_core::stream::Emit<::bad_econ_core::filter::Active<#table>>,
        ) {
            let admits: bool = #block;
            if admits {
                admitted.emit(::bad_econ_core::filter::Active::<#table>::new(admitted_row.row));
            }
        }

        impl ::bad_econ_core::filter::Filter for #name {
            type Table = #table;
        }
    })
}
