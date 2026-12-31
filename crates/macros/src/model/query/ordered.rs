use super::Input;
use crate::model::ir::ordered::{Ordered, Step};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::BTreeSet;
use syn::Expr;

pub(super) fn expand(
    ordered: &Ordered,
    inputs: &mut BTreeSet<Input>,
    element: &Expr,
    update: &TokenStream,
) -> TokenStream {
    let mut begin = TokenStream::new();
    let mut advance = TokenStream::new();
    for (i, step) in ordered.steps.iter().enumerate() {
        let state = format_ident!("__allocator_{i}");
        let share = format_ident!("__share_{i}");
        let engine = quote!(::bad_econ_core::model::query);
        let (weight, next) = match step {
            Step::Allocate {
                amount,
                total,
                weight,
            } => {
                begin.extend(quote!(let mut #state = #engine::Allocation::new(#amount, #total);));
                (weight, quote!(#state.next(&__query_group, __weight)))
            }
            Step::Scan(weight) => {
                inputs.insert(Input::QueryFaults);
                begin.extend(quote!(let mut #state = #engine::Prefix::empty();));
                (
                    weight,
                    quote!(#state.next(&__query_group, __weight, &mut __query_faults)),
                )
            }
        };
        advance.extend(quote! {
            let mut __weight = 0u64;
            if __round.active {
                let __query_entry = #element;
                __weight = #weight;
            }
            let #share = #next;
        });
    }
    quote! {
        #begin
        for __round in __query_group.rounds(0u32, __query_count) {
            let __query_index = __round.index;
            #advance
            if __round.active {
                let __query_entry = #element;
                #update
            }
        }
    }
}
