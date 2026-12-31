use super::{Compiler, Input, Schedule};
use crate::model::ir::ordered::{Distribution, Fallback, Range, Stages, Step};
use quote::{format_ident, quote};
use syn::{Error, Expr, ExprForLoop, Result, Stmt, parse_quote, parse2};

fn bounds(range: &Range<'_>) -> proc_macro2::TokenStream {
    let Range { start, end, limit } = range;
    let count = match limit {
        Some(n) => quote!(min(__span, #n)),
        None => quote!(__span),
    };
    quote! {
        let __first: u32 = #start;
        let __past: u32 = #end;
        let __span = __past - min(__first, __past);
        let __size = #count;
    }
}

fn capacity(range: &Range<'_>) -> Result<Expr> {
    let bound = |expr: &Expr| match expr {
        Expr::Const(block) => {
            let statements = &block.block.stmts;
            Ok(parse_quote!({ #(#statements)* }))
        }
        Expr::Lit(_) => Ok(expr.clone()),
        _ => Err(Error::new_spanned(
            expr,
            "distribute needs constant bounds, use .take(n) for a dynamic length",
        )),
    };
    let start: Expr = bound(range.start)?;
    let end: Expr = bound(range.end)?;
    Ok(parse_quote!(::bad_econ_core::model::query::span(#start, #end)))
}

fn add(compiler: &mut Compiler<'_>, total: &syn::Ident, amount: &Expr) -> proc_macro2::TokenStream {
    match compiler.schedule {
        Schedule::Calculation => quote!(#total += #amount;),
        _ => {
            compiler.inputs.insert(Input::QueryFaults);
            quote!(#total = ::bad_econ_core::model::query::add(#total, #amount, &mut __query_faults);)
        }
    }
}

pub(super) fn expand(walk: &ExprForLoop, compiler: &mut Compiler<'_>) -> Result<Option<Stmt>> {
    Stages::parse(walk)?
        .map(|stages| emit(stages, &walk.body, compiler))
        .transpose()
}

fn emit(stages: Stages<'_>, body: &syn::Block, compiler: &mut Compiler<'_>) -> Result<Stmt> {
    let Stages {
        range,
        mapped,
        ordered,
        distribution,
        bindings,
    } = stages;
    let mapped = mapped.map(|value| quote!(let __query_entry = #value;));
    let bounds = bounds(&range);
    let mut params = bindings.elems.iter();
    let item = params.next().expect("source binding");
    let mut start = quote!();
    let mut step = quote!();
    let mut values = Vec::new();
    for (i, operation) in ordered.steps.iter().enumerate() {
        let state = format_ident!("__running_{i}");
        let output = format_ident!("__share_{i}");
        match operation {
            Step::Scan(value) => {
                start.extend(quote!(let mut #state = 0u64;));
                let advance = add(compiler, &state, value);
                step.extend(quote!(let #output = #state; #advance));
            }
            Step::Allocate {
                amount,
                total,
                weight,
            } => {
                start.extend(quote!(let mut #state = ::bad_econ_core::model::query::Allocation::new(#amount, #total);));
                step.extend(quote!(let #output = #state.share(#weight);));
            }
        }
        values.push(output);
    }
    let input = quote! { let __query_index = __position; let __query_entry = __first + __position; #mapped };
    let program = match distribution {
        Some(Distribution {
            amount,
            claim,
            fallback: alt,
        }) => {
            let share = params.next();
            let total = params.next();
            let capacity = capacity(&range)?;
            let fallback = fallback(alt);
            let include = add(compiler, &parse_quote!(__total), &parse_quote!(__claim));
            quote! {
                let mut __weights = cubecl::prelude::Array::<u64>::new(comptime!(const { #capacity }));
                let mut __total = 0u64;
                for __position in 0u32..__size {
                    #input
                    #step
                    let __claim: u64 = #claim;
                    __weights[__position as usize] = __claim;
                    #include
                }
                #fallback
                let mut __shares = ::bad_econ_core::model::query::Allocation::new(#amount, __whole);
                for __position in 0u32..__size {
                    #input
                    let #item = __query_entry;
                    let #total = __total;
                    let #share = __shares.share(__weights[__position as usize]);
                    #body
                }
            }
        }
        None => {
            quote! {
                for __position in 0u32..__size {
                    #input
                    #step
                    let #item = __query_entry;
                    #(let #params = #values;)*
                    #body
                }
            }
        }
    };
    parse2(quote!({ #bounds #start #program }))
}

fn fallback(alt: Option<Fallback<'_>>) -> proc_macro2::TokenStream {
    match alt {
        Some(Fallback {
            total,
            weight: value,
        }) => quote! {
                let mut __whole = __total;
                if __total == 0 {
                    __whole = #total;
                    for __position in 0u32..__size {
                        let __query_index = __position;
                        let __query_entry = __first + __position;
                        __weights[__position as usize] = #value;
                    }
                }
        },
        None => quote!(let __whole = __total;),
    }
}
