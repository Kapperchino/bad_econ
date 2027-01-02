use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Fields, ItemEnum, Result, parse2, spanned::Spanned};

pub fn expand(item: TokenStream) -> Result<TokenStream> {
    let item: ItemEnum = parse2(item)?;
    let variants = item
        .variants
        .iter()
        .map(|variant| match (&variant.fields, &variant.discriminant) {
            (Fields::Unit, None) => Ok(&variant.ident),
            _ => Err(syn::Error::new(
                variant.span(),
                "a state is a plain name, without fields or a number",
            )),
        })
        .collect::<Result<Vec<_>>>()?;
    let first = variants
        .first()
        .ok_or_else(|| syn::Error::new(item.span(), "states need at least one name"))?;
    let attributes = &item.attrs;
    let visibility = &item.vis;
    let name = &item.ident;
    let label = name.to_string();
    let expanded = format_ident!("{name}Expand");
    let count = variants.len();
    Ok(quote! {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]


        #(#attributes)*
        #visibility enum #name {
            #(#variants),*
        }

        #[derive(Clone,Copy)]
        #visibility struct #expanded {
            discriminant: bad_econ_compute::kernel::NativeExpand<i32>,
            value: (),
        }
        const _: () = {
            impl KernelType for #name{type ExpandType=#expanded;}
            impl Symbol for #expanded{
                fn capture(&self,scope:&Scope,mode:Capture)->Self{
                    Self{discriminant:self.discriminant.capture(scope,mode),value:()}
                }
            }
            use ::bad_econ_core::{
                state::{
                    State, StateExpand, States, put_word, state_code, state_index, state_vacant,
                    take_word,
                },
                stream::{Words, WordsExpand},
                table::{Column, ColumnLoad, Domain, Measure},
            };
            use bad_econ_compute::kernel::prelude::*;

            impl Default for #name {
                fn default() -> Self {
                    Self::#first
                }
            }

            impl From<#name> for #expanded {
                fn from(state: #name) -> Self {
                    Self {
                        discriminant: (state as i32).into(),
                        value: (),
                    }
                }
            }

            impl IntoExpand for #name {
                type Expand = #expanded;

                fn into_expand(self, _: &Scope) -> #expanded {
                    self.into()
                }
            }

            impl Assign for #expanded {
                fn __expand_assign_method(&mut self, scope: &Scope, value: Self) {
                    self.discriminant
                        .__expand_assign_method(scope, value.discriminant);
                }
            }

            impl #expanded {
                pub fn __expand_eq_method(
                    &self,
                    scope: &Scope,
                    other: &Self,
                ) -> NativeExpand<bool> {
                    self.discriminant
                        .__expand_eq_method(scope, &other.discriminant)
                }

                pub fn __expand_ne_method(
                    &self,
                    scope: &Scope,
                    other: &Self,
                ) -> NativeExpand<bool> {
                    self.discriminant
                        .__expand_ne_method(scope, &other.discriminant)
                }
            }

            impl States for #name {
                const COUNT: u32 = #count as u32;
            }

            impl State for #name {
                fn index(&self) -> u32 {
                    *self as u32
                }
            }

            impl StateExpand for #expanded {
                fn __expand_index_method(&self, scope: &Scope) -> NativeExpand<u32> {
                    state_index::expand(scope, self.discriminant)
                }
            }

            impl ColumnLoad for #name {
                fn load(_: &Words, _: u32) -> Self {
                    unexpanded!()
                }

                fn store(_: &mut Words, _: u32, _: Self) {
                    unexpanded!()
                }

                fn vacant(_: &Self) -> bool {
                    unexpanded!()
                }

                fn __expand_load(
                    scope: &Scope,
                    words: &WordsExpand,
                    at: NativeExpand<u32>,
                ) -> #expanded {
                    let word = take_word::expand(scope, words, at);
                    #expanded {
                        discriminant: state_code::expand(scope, word),
                        value: (),
                    }
                }

                fn __expand_store(
                    scope: &Scope,
                    words: &mut WordsExpand,
                    at: NativeExpand<u32>,
                    value: #expanded,
                ) {
                    let word = state_index::expand(scope, value.discriminant);
                    put_word::expand(scope, words, at, word);
                }

                fn __expand_vacant(scope: &Scope, value: &#expanded) -> NativeExpand<bool> {
                    state_vacant::expand(scope, value.discriminant)
                }
            }

            impl Column for #name {
                const WORDS: usize = 1;
                const MEASURE: Measure = Measure::Reading;
                type Host = Self;

                fn encode(host: Self, words: &mut Vec<u32>) {
                    words.push(host as u32);
                }

                fn decode(words: &[u32]) -> Self {
                    [#(Self::#variants),*]
                        .get(words[0] as usize)
                        .copied()
                        .unwrap_or_else(|| panic!("{} has no state {}", #label, words[0]))
                }

                fn domain() -> Domain {
                    Domain::Codes(#count as u32)
                }
            }
        };
    })
}
