use super::chain::{Chain, Grouping, Ranking, Reduction};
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
    pub fn compile(
        chain: &Chain,
        result: &Ident,
        inputs: &mut BTreeSet<Input>,
        sources: &super::Sources<'_>,
    ) -> Result<Self> {
        let state = format_ident!("__{}_state", result);
        let index = format_ident!("__{}_index", result);
        let value = &chain.value;
        let engine = quote!(::bad_econ_core::model::query);
        let group = quote!(__query_group);
        let order = match chain.reduction {
            Reduction::Maximum
            | Reduction::BoundedMaximum(_)
            | Reduction::Ranked {
                order: Ranking::Top,
                ..
            } => quote!(const { #engine::Order::Descending }),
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
                    Reduction::Find => Ok(Self {
                        begin: quote!(let mut #result = #engine::Matches::new(#size, #order);),
                        update: quote! {
                            let __slot = #bucket;
                            if !#result.at(__slot).found() { if #value { #result.consider(__slot, __query_index, __query_index); } }
                        },
                        finish: quote!(#result.finish(&#group);),
                    }),
                    Reduction::Any | Reduction::All => {
                        let (initial, predicate) = match chain.reduction {
                            Reduction::Any => (quote!(0u32), quote!(#value)),
                            _ => (quote!(1u32), quote!(!(#value))),
                        };
                        Ok(Self {
                            begin: quote!(let mut #result = #engine::Predicates::new(#size, #initial);),
                            update: quote! {
                                let __slot = #bucket;
                                if !#result.decided(__slot) { if #predicate { #result.mark(__slot); } }
                            },
                            finish: quote!(#result.finish(&#group);),
                        })
                    }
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
                        "use count, sum::<u64>, find, any, all, min_by or max_by for groups",
                    )),
                }
            }
            None => {
                let fold = match chain.reduction {
                    Reduction::Ranked {
                        order: ref ranking,
                        ref limit,
                    } => {
                        let size = quote!(comptime!(const { #engine::capacity(#limit) }));
                        let check = match ranking {
                            Ranking::Sorted => {
                                inputs.insert(Input::QueryFaults);
                                quote!(#state.check_capacity(&#group, &mut __query_faults);)
                            }
                            _ => quote!(),
                        };
                        Self {
                            begin: quote!(let mut #state = #engine::Ranking::new(#size, #order);),
                            update: quote!(#state.insert(__query_index, #value);),
                            finish: quote! {
                                #check
                                let #result = #state.finish(&#group);
                            },
                        }
                    }
                    Reduction::Accumulate(ref op) => {
                        use super::chain::Accumulator;
                        let (initial, update, finish) = match op {
                            Accumulator::Sum32 => (
                                quote!(0u32),
                                quote!(#state += #value;),
                                quote!(#group.sum(#state)),
                            ),
                            Accumulator::Sum64 => (
                                quote!(0u64),
                                quote!(#state += #value;),
                                quote!(#group.sum64(#state)),
                            ),
                            Accumulator::Maximum => (
                                quote!(0u32),
                                quote!(#state = max(#state, #value);),
                                quote!(#group.maximum(#state)),
                            ),
                            Accumulator::Minimum => (
                                quote!(const { u32::MAX }),
                                quote!(#state = min(#state, #value);),
                                quote!(#group.minimum(#state)),
                            ),
                            Accumulator::Any => (
                                quote!(0u32),
                                quote!(if #value { #state = 1; }),
                                quote!(#group.maximum(#state) != 0),
                            ),
                            Accumulator::All => (
                                quote!(0u32),
                                quote!(if !(#value) { #state = 1; }),
                                quote!(#group.maximum(#state) == 0),
                            ),
                        };
                        Self {
                            begin: quote!(let mut #state = #initial;),
                            update,
                            finish: quote!(let mut #result = #finish;),
                        }
                    }
                    Reduction::Vector(ref ty) => {
                        use super::{Source, chain::JoinKind};
                        use crate::model::population::Collection;
                        let table = |list: &Ident| {
                            sources
                                .population(list)
                                .map(|p| p.entity().clone())
                                .ok_or_else(|| {
                                    Error::new_spanned(
                                        list,
                                        "collect a Vec from a model population",
                                    )
                                })
                        };
                        let primary = |source: &Source| match source {
                            Source::Rows(list) | Source::Sorted { list, .. } => table(list),
                            _ => Err(Error::new_spanned(
                                result,
                                "use a direct or sorted population for this collection",
                            )),
                        };
                        let (entity, layout) = match &chain.source {
                            Source::Related { list, column } => {
                                (table(list)?, Collection::Related(column.clone()))
                            }
                            Source::Matching {
                                left, right, kind, ..
                            } => {
                                let layout = match kind {
                                    JoinKind::Semi | JoinKind::Anti => Collection::Rows,
                                    JoinKind::Pairs => Collection::Pairs(table(right)?),
                                    JoinKind::Left => Collection::Outer(table(right)?),
                                };
                                (primary(left)?, layout)
                            }
                            Source::Join { left, .. } | Source::Zip { left, .. } => {
                                (primary(left)?, Collection::Rows)
                            }
                            Source::Concat { left, right } => {
                                (primary(left)?, Collection::Chain(primary(right)?))
                            }
                            Source::Full { left, right, .. } => {
                                (table(left)?, Collection::Outer(table(right)?))
                            }
                            Source::Flat { left, inner, .. } => {
                                (primary(left)?, Collection::Pairs(primary(inner)?))
                            }
                            other => (primary(other)?, Collection::Rows),
                        };
                        let start = match &layout {
                            Collection::Related(column) => {
                                let by = Input::Partition {
                                    entity: entity.clone(),
                                    column: column.clone(),
                                }
                                .binding();
                                quote!(at(#by.first(__owner)))
                            }
                            _ => quote!(for_row(__entity.id().row())),
                        };
                        let buffer = Input::Vector {
                            entity,
                            ty: ty.clone(),
                            slot: sources.spaces.slot(result, inputs.len()),
                            layout,
                        };
                        let space = buffer.binding();
                        inputs.insert(buffer);
                        inputs.insert(Input::QueryFaults);
                        Self {
                            begin: quote!(let mut #result = #space.#start;),
                            update: quote!(#result.push(#value, &mut __query_faults);),
                            finish: quote!(),
                        }
                    }
                    Reduction::Collect(ref array) => {
                        let ty = &array.elem;
                        let size = &array.len;
                        inputs.insert(Input::QueryFaults);
                        Self {
                            begin: quote!(let mut #result = #engine::Collection::<#ty>::new(comptime!(const { #engine::capacity(#size) }));),
                            update: quote!(#result.push(#value, &mut __query_faults);),
                            finish: quote!(),
                        }
                    }
                    Reduction::Each | Reduction::Sequential => Self {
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
                    Reduction::Count
                        if matches!(
                            chain.source,
                            super::Source::Full { .. }
                                | super::Source::Matching { .. }
                                | super::Source::Expand { .. }
                                | super::Source::Flat { .. }
                        ) =>
                    {
                        inputs.insert(Input::QueryFaults);
                        Self {
                            begin: quote!(let mut #state = 0u64;),
                            update: quote!(#state += 1;),
                            finish: quote!(let #result = #engine::total32(&#group, #state, &mut __query_faults);),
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
                            update: quote!(if #predicate { #state = 1; __pull = false; }),
                            finish: quote!(let #result = #group.maximum(#state) #comparison 0;),
                        }
                    }
                    Reduction::Last => Self {
                        begin: quote!(let mut #index = const { u32::MAX };),
                        update: quote!(#index = __query_index;),
                        finish: quote!(let #result = #engine::first(&#group, #index);),
                    },
                    Reduction::Find => Self {
                        begin: quote!(let mut #index = const { u32::MAX };),
                        update: quote!(if #value { #index = __query_index; __pull = false; }),
                        finish: quote!(let #result = #engine::first(&#group, #index);),
                    },
                    Reduction::Minimum
                    | Reduction::BoundedMinimum(_)
                    | Reduction::BoundedMaximum(_)
                    | Reduction::Maximum => {
                        let (empty, comparison) = match chain.reduction {
                            Reduction::Maximum | Reduction::BoundedMaximum(_) => {
                                (quote!(0u32), quote!(>))
                            }
                            _ => (quote!(const { u32::MAX }), quote!(<)),
                        };
                        let consider = quote! {
                            let __candidate: u32 = #value;
                            if #index == u32::MAX || __candidate #comparison #state {
                                #state = __candidate;
                                #index = __query_index;
                            }
                        };
                        let update = match &chain.reduction {
                            Reduction::BoundedMinimum(lower) | Reduction::BoundedMaximum(lower) => {
                                quote! {
                                    let __bound: u32 = #lower;
                                    if #index == u32::MAX || __bound #comparison #state {
                                        #consider
                                    }
                                }
                            }
                            _ => consider,
                        };
                        Self {
                            begin: quote!(let mut #state = #empty; let mut #index = const { u32::MAX };),
                            update,
                            finish: quote!(let #result = #engine::best(&#group, #state, #index, #order);),
                        }
                    }
                };
                Ok(fold)
            }
        }
    }
}
