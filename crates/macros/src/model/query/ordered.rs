use super::{Compiler, Input, packing::reusable};
use crate::model::ir::ordered::{Ordered, Step};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Expr, Ident, parse_quote};

#[derive(Clone, Copy)]
pub(super) enum Walk<'a> {
    Serial,
    Rounds(&'a Expr),
}

#[derive(Default)]
pub(super) struct Program {
    pub begin: TokenStream,
    pub advance: TokenStream,
    pub values: Vec<Ident>,
}

impl Program {
    pub fn compile(ordered: &Ordered, compiler: &mut Compiler<'_>, walk: Walk<'_>) -> Self {
        let engine = quote!(::bad_econ_core::model::query);
        let mut code = Self::default();
        for (i, step) in ordered.steps.iter().enumerate() {
            let weight = step.weight();
            let binding = format_ident!("__weight_{i}");
            let prior = ordered.steps[..i]
                .iter()
                .enumerate()
                .rev()
                .take(3)
                .find_map(|(at, step)| (step.weight() == weight).then_some(at));
            let compute = match prior {
                Some(at) if let Some(name) = reusable(weight, &compiler.sources) => {
                    let prior = format_ident!("__weight_{at}");
                    compiler
                        .sources
                        .spaces
                        .decisions
                        .push(format!("reused {name} across ordered stages"));
                    quote!(let #binding = #prior;)
                }
                _ => match walk {
                    Walk::Serial => quote!(let #binding: u64 = #weight;),
                    Walk::Rounds(element) => quote! {
                        let mut #binding = 0u64;
                        if __round.active {
                            let __query_entry = #element;
                            #binding = #weight;
                        }
                    },
                },
            };
            code.advance.extend(compute);
            match step {
                Step::Scan(_) => {
                    let state = format_ident!("__running_{i}");
                    let output = format_ident!("__share_{}", code.values.len());
                    match walk {
                        Walk::Serial => {
                            code.begin.extend(quote!(let mut #state = 0u64;));
                            let add = super::stages::add(compiler, &state, &parse_quote!(#binding));
                            code.advance.extend(quote!(let #output = #state; #add));
                        }
                        Walk::Rounds(_) => {
                            compiler.inputs.insert(Input::QueryFaults);
                            code.begin
                                .extend(quote!(let mut #state = #engine::Prefix::empty();));
                            code.advance.extend(quote!(let #output = #state.next(&__query_group, #binding, &mut __query_faults);));
                        }
                    }
                    code.values.push(output);
                }
                Step::Allocate { amounts, total, .. } => {
                    let sum = format_ident!("__total_weight_{i}");
                    let prefix = format_ident!("__prefix_{i}");
                    if amounts.len() > 1 {
                        let cursor = format_ident!("__allocator_{}", code.values.len());
                        let span = match walk {
                            Walk::Serial => quote!(#cursor.count(#binding)),
                            Walk::Rounds(_) => quote!(#cursor.interval(&__query_group, #binding)),
                        };
                        code.advance.extend(quote!(let #prefix = #span;));
                        compiler.sources.spaces.decisions.push(format!(
                            "shared weights for {} allocations with one prefix",
                            amounts.len()
                        ));
                    }
                    code.begin.extend(quote!(let #sum = #total;));
                    for amount in amounts {
                        let at = code.values.len();
                        let state = format_ident!("__allocator_{at}");
                        let output = format_ident!("__share_{at}");
                        code.begin.extend(
                            quote!(let mut #state = #engine::Allocation::new(#amount, #sum);),
                        );
                        let next = match (amounts.len(), walk) {
                            (1, Walk::Serial) => quote!(#state.share(#binding)),
                            (1, Walk::Rounds(_)) => quote!(#state.next(&__query_group, #binding)),
                            (_, Walk::Serial) => quote!(#state.give(#prefix)),
                            (_, Walk::Rounds(_)) => quote!(#state.within(&#prefix)),
                        };
                        code.advance.extend(quote!(let #output = #next;));
                        code.values.push(output);
                    }
                }
            }
        }
        code
    }
}

pub(super) fn expand(
    ordered: &Ordered,
    compiler: &mut Compiler<'_>,
    element: &Expr,
    update: &TokenStream,
) -> TokenStream {
    let Program { begin, advance, .. } = Program::compile(ordered, compiler, Walk::Rounds(element));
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
