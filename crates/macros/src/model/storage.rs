use crate::syntax::attribute;
use proc_macro2::TokenStream;
use quote::quote;
use syn::{
    Error, Expr, Ident, ItemStruct, Result, Token,
    parse::{Parse, ParseStream},
};

struct Ranked {
    name: Ident,
    count: Expr,
}

impl Parse for Ranked {
    fn parse(input: ParseStream) -> Result<Self> {
        let name = input.parse()?;
        input.parse::<Token![,]>()?;
        let count = input.parse()?;
        Ok(Self { name, count })
    }
}

enum Layout {
    Columns(Ident),
    Ranked(Ranked),
}

pub(super) fn generate(item: &mut ItemStruct) -> Result<TokenStream> {
    let columns = attribute::<Ident>(&item.attrs, "columns")?;
    let ranked = attribute::<Ranked>(&item.attrs, "ranked")?;
    item.attrs
        .retain(|a| !a.path().is_ident("columns") && !a.path().is_ident("ranked"));
    match (columns, ranked) {
        (Some(_), Some(_)) => Err(Error::new_spanned(item, "choose columns or ranked storage")),
        (Some(name), None) => Layout::Columns(name).emit(item),
        (None, Some(ranked)) => Layout::Ranked(ranked).emit(item),
        (None, None) => Ok(TokenStream::new()),
    }
}

impl Layout {
    fn emit(self, item: &mut ItemStruct) -> Result<TokenStream> {
        let record = &item.ident;
        let vis = &item.vis;
        let mut fields = Vec::new();
        let mut create = Vec::new();
        let mut read = Vec::new();
        let mut write = Vec::new();
        let (name, size, parameter, operations) = match self {
            Self::Columns(name) => (
                name,
                quote!(size),
                quote!(#[comptime] size: usize),
                TokenStream::new(),
            ),
            Self::Ranked(Ranked { name, count }) => {
                let operations = quote! {
                    pub fn insert(&mut self, at: u32, end: u32, value: &#record) {
                        let mut slot = end;
                        while slot > at {
                            let previous = self.get(slot - 1);
                            self.set(slot, &previous);
                            slot -= 1;
                        }
                        self.set(at, value);
                    }

                    pub fn remove(&mut self, at: u32, end: u32) {
                        for slot in at..end {
                            let next = self.get(slot + 1);
                            self.set(slot, &next);
                        }
                    }
                };
                (name, quote!(#count), quote!(), operations)
            }
        };
        for field in &mut item.fields {
            let id = field
                .ident
                .as_ref()
                .ok_or_else(|| Error::new_spanned(&*field, "expected named columns"))?;
            let ty = &field.ty;
            let nested = attribute::<Ident>(&field.attrs, "nested")?;
            field.attrs.retain(|attr| !attr.path().is_ident("nested"));
            match nested {
                Some(nested) => {
                    fields.push(quote!(#id: #nested));
                    create.push(quote!(#id: #nested::empty(comptime!(#size))));
                    read.push(quote!(#id: self.#id.get(slot)));
                    write.push(quote!(self.#id.set(slot, &value.#id);));
                }
                None => {
                    fields.push(quote!(#id: Array<#ty>));
                    create.push(quote!(#id: Array::<#ty>::new(comptime!(#size))));
                    read.push(quote!(#id: self.#id[slot as usize]));
                    write.push(quote!(self.#id[slot as usize] = value.#id;));
                }
            }
        }
        Ok(quote! {
            #[derive(CubeType)]
            #vis struct #name { #(#fields,)* }

            #[cube]
            impl #name {
                pub fn empty(#parameter) -> #name {
                    #name { #(#create,)* }
                }

                pub fn get(&self, slot: u32) -> #record {
                    #record { #(#read,)* }
                }

                pub fn set(&mut self, slot: u32, value: &#record) {
                    #(#write)*
                }

                #operations
            }
        })
    }
}
