use super::{
    Compiler, Input, Schedule,
    ordered::{Program, Walk},
};
use crate::model::ir::ordered::{Distribution, Fallback, Range, Stages};
use quote::quote;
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

pub(super) fn add(
    compiler: &mut Compiler<'_>,
    total: &syn::Ident,
    amount: &Expr,
) -> proc_macro2::TokenStream {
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
    let Program {
        begin: start,
        advance: step,
        values,
    } = Program::compile(&ordered, compiler, Walk::Serial);
    let input = quote! { let __query_index = __position; let __query_entry = __first + __position; #mapped };
    let program = match distribution {
        Some(Distribution {
            amount,
            claim,
            fallback: alt,
        }) => {
            let share = params.next();
            let total = params.next();
            let Weights {
                storage,
                store,
                fallback,
                read,
            } = Weights::plan(&range, &claim, alt, compiler)?;
            let include = add(compiler, &parse_quote!(__total), &parse_quote!(__claim));
            quote! {
                #storage
                let mut __total = 0u64;
                for __position in 0u32..__size {
                    #input
                    #step
                    let __claim: u64 = #claim;
                    #store
                    #include
                }
                #fallback
                let mut __shares = ::bad_econ_core::model::query::Allocation::new(#amount, __whole);
                for __position in 0u32..__size {
                    #input
                    let __weight: u64 = #read;
                    let #item = __query_entry;
                    let #total = __total;
                    let #share = __shares.share(__weight);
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

struct Weights {
    storage: proc_macro2::TokenStream,
    store: proc_macro2::TokenStream,
    fallback: proc_macro2::TokenStream,
    read: proc_macro2::TokenStream,
}

impl Weights {
    fn direct(value: &Expr) -> bool {
        match value {
            Expr::Lit(_) => true,
            Expr::Path(path) => {
                path.path.is_ident("__query_entry") || path.path.is_ident("__query_index")
            }
            Expr::Cast(cast) => Self::direct(&cast.expr),
            Expr::Paren(paren) => Self::direct(&paren.expr),
            _ => false,
        }
    }

    fn plan(
        range: &Range<'_>,
        claim: &Expr,
        alt: Option<Fallback<'_>>,
        compiler: &mut Compiler<'_>,
    ) -> Result<Self> {
        let mut weights = match Self::direct(claim)
            && alt.as_ref().is_none_or(|f| Self::direct(&f.weight))
        {
            true => {
                compiler
                    .sources
                    .spaces
                    .decisions
                    .push("streamed distribution weights".into());
                Self {
                    storage: quote!(),
                    store: quote!(),
                    fallback: quote!(let __whole = __total;),
                    read: quote!(#claim),
                }
            }
            false => {
                let capacity = capacity(range)?;
                Self {
                    storage: quote!(let mut __weights = bad_econ_compute::kernel::prelude::Array::<u64>::new(comptime!(const { #capacity }));),
                    store: quote!(__weights[__position as usize] = __claim;),
                    fallback: quote!(let __whole = __total;),
                    read: quote!(__weights[__position as usize]),
                }
            }
        };
        if let Some(Fallback { total, weight }) = alt {
            let fill = match Self::direct(&weight) {
                true => {
                    let read = weights.read;
                    weights.read = quote!(if __total == 0 { #weight } else { #read });
                    compiler
                        .sources
                        .spaces
                        .decisions
                        .push("streamed fallback weights".into());
                    quote!()
                }
                false => quote! {
                    for __position in 0u32..__size {
                        let __query_index = __position;
                        let __query_entry = __first + __position;
                        __weights[__position as usize] = #weight;
                    }
                },
            };
            weights.fallback = quote! {
                let mut __whole = __total;
                if __total == 0 {
                    __whole = #total;
                    #fill
                }
            };
        }
        Ok(weights)
    }
}
