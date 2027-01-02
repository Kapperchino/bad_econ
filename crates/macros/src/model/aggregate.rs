use crate::{columns::type_name, syntax::marked};
use proc_macro2::TokenStream;
use quote::quote;
use syn::{Error, ItemStruct, Result};

pub(super) fn generate(item: &mut ItemStruct) -> Result<TokenStream> {
    let enabled = marked(&item.attrs, "aggregate");
    item.attrs.retain(|a| !a.path().is_ident("aggregate"));
    match enabled {
        false => Ok(TokenStream::new()),
        true => {
            let name = &item.ident;
            let mut fields = Vec::new();
            for field in &mut item.fields {
                let id = field
                    .ident
                    .as_ref()
                    .ok_or_else(|| Error::new_spanned(&*field, "name aggregate fields"))?;
                let low = marked(&field.attrs, "minimum");
                let high = marked(&field.attrs, "maximum");
                field
                    .attrs
                    .retain(|a| !a.path().is_ident("minimum") && !a.path().is_ident("maximum"));
                let query = quote!(::bad_econ_core::model::query);
                let value = match (type_name(&field.ty).as_str(), low, high) {
                    ("u32", true, false) => quote!(group.minimum(self.#id)),
                    ("u32", false, true) => quote!(group.maximum(self.#id)),
                    ("u32", false, false) => {
                        quote!(#query::total32(group, u64::cast_from(self.#id), faults))
                    }
                    ("u64", false, false) => quote!(#query::total(group, self.#id, faults)),
                    ("Ticks", false, false) => quote!(#query::total_ticks(group, self.#id, faults)),
                    _ => Err(Error::new_spanned(
                        &*field,
                        "aggregate unsigned totals or choose minimum or maximum on a u32",
                    ))?,
                };
                fields.push(quote!(#id: #value));
            }
            Ok(quote! {
                #[device_fn]
                impl #name {
                    pub fn finish_query(&self, group: &::bad_econ_core::system::Group, faults: &mut ::bad_econ_core::fault::Faults) -> #name {
                        #name { #(#fields,)* }
                    }
                }
            })
        }
    }
}
