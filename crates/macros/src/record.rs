use crate::{columns::value_type, table::snake};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Fields, Ident, ItemStruct, Result, Type, parse2, spanned::Spanned};

struct RecordField {
    name: Ident,
    value: Type,
}

pub fn expand(item: TokenStream) -> Result<TokenStream> {
    let item: ItemStruct = parse2(item)?;
    let fields = match &item.fields {
        Fields::Named(fields) => fields
            .named
            .iter()
            .map(|field| {
                field
                    .ident
                    .clone()
                    .map(|name| RecordField {
                        name,
                        value: value_type(&field.ty),
                    })
                    .ok_or_else(|| syn::Error::new(field.span(), "record fields need names"))
            })
            .collect::<Result<Vec<_>>>(),
        fields => Err(syn::Error::new_spanned(
            fields,
            "a record needs named fields",
        )),
    }?;
    let visibility = &item.vis;
    let name = &item.ident;
    let label = name.to_string();
    let module = snake(name);
    let host = format_ident!("{name}Host");
    let names = fields.iter().map(|field| &field.name).collect::<Vec<_>>();
    let values = fields.iter().map(|field| &field.value).collect::<Vec<_>>();
    let starts = (0..fields.len())
        .map(|at| {
            let preceding = &values[..at];
            quote!((0usize #(+ <#preceding as ::bad_econ_core::table::Column>::WORDS)*))
        })
        .collect::<Vec<_>>();
    Ok(quote! {
        #[derive(::cubecl::prelude::CubeType, Clone, Copy)]
        #[expand(derive(Clone, Copy))]
        #visibility struct #name {
            #(pub #names: #values,)*
        }

        #[derive(Clone, Copy, Debug, PartialEq)]
        #visibility struct #host {
            #(pub #names: <#values as ::bad_econ_core::table::Column>::Host,)*
        }

        #[allow(non_camel_case_types, unused_imports)]
        #visibility mod #module {
            use super::*;
            #(
                #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
                pub struct #names;

                impl ::bad_econ_core::stream::FieldMarker for #names {
                    type Record = #name;
                    type Value = #values;
                    const START: usize = #starts;
                }
            )*
        }

        impl ::bad_econ_core::stream::Record for #name {
            const NAME: &'static str = #label;
            const WORDS: usize =
                0usize #(+ <#values as ::bad_econ_core::table::Column>::WORDS)*;
            type Host = #host;

            fn fields() -> Vec<::bad_econ_core::stream::FieldSpan> {
                vec![#(::bad_econ_core::stream::FieldSpan::of::<#module::#names>()),*]
            }

            fn decode(words: &[u32], capacity: usize, row: usize) -> #host {
                #host {
                    #(#names: {
                        let at = #starts * capacity
                            + row * <#values as ::bad_econ_core::table::Column>::WORDS;
                        <#values as ::bad_econ_core::table::Column>::decode(&words[at..])
                    },)*
                }
            }

            fn encode(hosts: &[#host], capacity: usize) -> Vec<u32> {
                let mut words = Vec::with_capacity(capacity * Self::WORDS);
                #(
                    hosts.iter().for_each(|host| {
                        <#values as ::bad_econ_core::table::Column>::encode(host.#names, &mut words)
                    });
                    words.resize(
                        (#starts + <#values as ::bad_econ_core::table::Column>::WORDS) * capacity,
                        0,
                    );
                )*
                words
            }
        }

        const _: () = {
            #[allow(unused_imports)]
            use ::cubecl::prelude::*;

            #[::cubecl::prelude::cube]
            impl ::bad_econ_core::stream::RecordLoad for #name {
                fn load(
                    words: &::bad_econ_core::stream::Words,
                    capacity: u32,
                    row: u32,
                ) -> #name {
                    #name {
                        #(#names: <#values as ::bad_econ_core::table::ColumnLoad>::load(
                            words,
                            comptime!(#starts as u32) * capacity
                                + row * comptime!(
                                    <#values as ::bad_econ_core::table::Column>::WORDS as u32
                                ),
                        ),)*
                    }
                }

                fn store(
                    words: &mut ::bad_econ_core::stream::Words,
                    capacity: u32,
                    row: u32,
                    value: #name,
                ) {
                    #(<#values as ::bad_econ_core::table::ColumnLoad>::store(
                        words,
                        comptime!(#starts as u32) * capacity
                            + row * comptime!(
                                <#values as ::bad_econ_core::table::Column>::WORDS as u32
                            ),
                        value.#names,
                    );)*
                }
            }
        };

        impl ::bad_econ_core::system::SystemParam for #name {
            fn stand_ins() -> ::bad_econ_compute::system::StandIns {
                ::bad_econ_core::stream::StreamInput::stand_ins(
                    <#name as ::bad_econ_core::stream::Record>::NAME,
                )
            }

            fn fetch(unit: &::bad_econ_core::system::Unit<'_>) -> Self::ExpandType {
                ::bad_econ_core::stream::StreamInputExpand::record::<#name>(unit)
            }
        }
    })
}
