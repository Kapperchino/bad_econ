use super::chain::{Chain, Grouping, Reduction};
use crate::model::population::Input;
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::BTreeSet;
use syn::{Error, Ident, Result};

pub(super) struct Fold {
    pub begin: TokenStream,
    pub update: TokenStream,
    pub finish: TokenStream,
}

impl Fold {
    pub fn compile(chain: &Chain, result: &Ident, inputs: &mut BTreeSet<Input>) -> Result<Self> {
        let state = format_ident!("__{}_state", result);
        let index = format_ident!("__{}_index", result);
        let value = &chain.value;
        let engine = quote!(::bad_econ_core::model::query);
        let group = quote!(__query_group);
        let order = match chain.reduction {
            Reduction::Maximum => quote!(const { #engine::Order::Descending }),
            _ => quote!(const { #engine::Order::Ascending }),
        };
        match &chain.grouping {
            Some(Grouping { key, count }) => {
                inputs.insert(Input::QueryFaults);
                let size = quote!(comptime!(const { #engine::capacity(#count) }));
                let bucket = quote!(#engine::bucket(#key, #size, &mut __query_faults));
                match chain.reduction {
                    Reduction::Minimum | Reduction::Maximum => Ok(Self {
                        begin: quote!(let mut #result = #engine::Matches::new(#size, #order);),
                        update: quote!(#result.consider(#bucket, __query_index, #value);),
                        finish: quote!(#result.finish(&#group);),
                    }),
                    Reduction::Count | Reduction::WideSum => {
                        let amount = match &chain.value {
                            Some(value) => quote!(#value),
                            None => quote!(1u64),
                        };
                        Ok(Self {
                            begin: quote!(let mut #result = #engine::Totals::new(#size);),
                            update: quote! {
                                let __bucket = #bucket;
                                #result.include(__bucket, #amount, &mut __query_faults);
                            },
                            finish: quote!(#result.finish(&#group, &mut __query_faults);),
                        })
                    }
                    _ => Err(Error::new_spanned(
                        result,
                        "use count, sum::<u64>, min_by or max_by for groups",
                    )),
                }
            }
            None => {
                let fold = match chain.reduction {
                    Reduction::Each => Self {
                        begin: quote!(),
                        update: quote!(#value;),
                        finish: quote!(),
                    },
                    Reduction::Fold(ref initial) => Self {
                        begin: quote!(let mut __query_acc = #initial;),
                        update: quote!(let __next_acc = #value; __query_acc = __next_acc;),
                        finish: quote!(let #result = __query_acc;),
                    },
                    Reduction::Reduce(ref initial) => {
                        inputs.insert(Input::QueryFaults);
                        Self {
                            begin: quote!(let mut __query_acc = #initial;),
                            update: quote!(#value;),
                            finish: quote!(let #result = __query_acc.finish_query(&#group, &mut __query_faults);),
                        }
                    }
                    Reduction::Count => Self {
                        begin: quote!(let mut #state = 0u32;),
                        update: quote!(#state += 1;),
                        finish: quote!(let #result = #group.sum(#state);),
                    },
                    Reduction::Sum | Reduction::WideSum => {
                        inputs.insert(Input::QueryFaults);
                        let (add, total) = match chain.reduction {
                            Reduction::WideSum => (
                                quote!(#state = #engine::add(#state, #value, &mut __query_faults);),
                                quote!(#engine::total),
                            ),
                            _ => (
                                quote!(let __item: u32 = #value; #state += __item as u64;),
                                quote!(#engine::total32),
                            ),
                        };
                        Self {
                            begin: quote!(let mut #state = 0u64;),
                            update: add,
                            finish: quote!(let #result = #total(&#group, #state, &mut __query_faults);),
                        }
                    }
                    Reduction::Any | Reduction::All => {
                        let (predicate, comparison) = match chain.reduction {
                            Reduction::Any => (quote!(#value), quote!(!=)),
                            _ => (quote!(!(#value)), quote!(==)),
                        };
                        Self {
                            begin: quote!(let mut #state = 0u32;),
                            update: quote!(if #predicate { #state = 1; }),
                            finish: quote!(let #result = #group.maximum(#state) #comparison 0;),
                        }
                    }
                    Reduction::Find => Self {
                        begin: quote!(let mut #index = const { u32::MAX };),
                        update: quote!(if #value { #index = min(#index, __query_index); }),
                        finish: quote!(let #result = #engine::first(&#group, #index);),
                    },
                    Reduction::Minimum | Reduction::Maximum => {
                        let (empty, comparison) = match chain.reduction {
                            Reduction::Maximum => (quote!(0u32), quote!(>)),
                            _ => (quote!(const { u32::MAX }), quote!(<)),
                        };
                        Self {
                            begin: quote!(let mut #state = #empty; let mut #index = const { u32::MAX };),
                            update: quote! {
                                let __candidate: u32 = #value;
                                if #index == u32::MAX || __candidate #comparison #state {
                                    #state = __candidate;
                                    #index = __query_index;
                                }
                            },
                            finish: quote!(let #result = #engine::best(&#group, #state, #index, #order);),
                        }
                    }
                };
                Ok(fold)
            }
        }
    }
}
