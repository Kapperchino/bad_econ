use super::{Compiler, Input, Sources};
use crate::model::ir::{
    Effect,
    ordered::{Ordered, Step},
};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Expr, Ident, parse_quote};

#[derive(Clone, Copy)]
pub(super) enum Walk<'a> {
    Serial,
    Rounds(&'a Expr),
}

fn reusable(weight: &Expr, sources: &Sources<'_>) -> Option<Ident> {
    let Expr::Call(call) = weight else { None? };
    let Expr::Path(path) = &*call.func else { None? };
    let helper = sources
        .model
        .analysis_types
        .function(path, call.args.len())?;
    (helper.effect <= Effect::Checked
        && helper.columns.is_empty()
        && call
            .args
            .iter()
            .all(|arg| super::packing::safe(arg, None, sources)))
    .then_some(path.path.segments.last()?.ident.clone())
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
        let mut previous = None;
        for (i, step) in ordered.steps.iter().enumerate() {
            let weight = match step {
                Step::Scan(weight) | Step::Allocate { weight, .. } => weight,
            };
            let binding = format_ident!("__weight_{i}");
            let compute = match previous.replace(weight) {
                Some(prior)
                    if weight == prior
                        && let Some(name) = reusable(weight, &compiler.sources) =>
                {
                    let prior = format_ident!("__weight_{}", i - 1);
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
                    if amounts.len() > 1 {
                        compiler
                            .sources
                            .spaces
                            .decisions
                            .push(format!("shared weights for {} allocations", amounts.len()));
                    }
                    code.begin.extend(quote!(let #sum = #total;));
                    for amount in amounts {
                        let at = code.values.len();
                        let state = format_ident!("__allocator_{at}");
                        let output = format_ident!("__share_{at}");
                        code.begin.extend(
                            quote!(let mut #state = #engine::Allocation::new(#amount, #sum);),
                        );
                        let next = match walk {
                            Walk::Serial => quote!(#state.share(#binding)),
                            Walk::Rounds(_) => quote!(#state.next(&__query_group, #binding)),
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
