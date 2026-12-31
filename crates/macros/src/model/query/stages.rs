use super::{
    Compiler, Input, Reads, Schedule,
    chain::{Storage, closure},
};
use quote::{format_ident, quote};
use syn::{Error, Expr, ExprForLoop, ExprMethodCall, Pat, Result, Stmt, parse_quote, parse2};

fn weight(arg: &Expr, names: &[&str]) -> Result<Expr> {
    let value = closure(arg, Storage::Records, names)?;
    match Reads::accepts(&value) {
        true => Ok(value),
        false => Err(Error::new_spanned(
            value,
            "a planning expression must be read-only",
        )),
    }
}

struct Range<'a> {
    start: &'a Expr,
    end: &'a Expr,
    limit: Option<&'a Expr>,
}

impl<'a> Range<'a> {
    fn read(expr: &'a Expr) -> Result<Self> {
        let (source, limit) = match expr {
            Expr::MethodCall(call) if call.method == "take" && call.args.len() == 1 => {
                (&*call.receiver, call.args.first())
            }
            _ => (expr, None),
        };
        let source = match source {
            Expr::Paren(paren) => &*paren.expr,
            _ => source,
        };
        match source {
            Expr::Range(range)
                if let Some(start) = &range.start
                    && let Some(end) = &range.end
                    && matches!(range.limits, syn::RangeLimits::HalfOpen(_)) =>
            {
                Ok(Self { start, end, limit })
            }
            _ => Err(Error::new_spanned(
                source,
                "use a half-open range for an ordered stage",
            )),
        }
    }

    fn bounds(&self) -> proc_macro2::TokenStream {
        let Self { start, end, limit } = self;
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

    fn capacity(&self) -> Result<Expr> {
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
        let start: Expr = bound(self.start)?;
        let end: Expr = bound(self.end)?;
        Ok(parse_quote!(::bad_econ_core::model::query::span(#start, #end)))
    }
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
    match (&*walk.expr, &*walk.pat) {
        (Expr::MethodCall(terminal), Pat::Tuple(bindings))
            if matches!(
                terminal.method.to_string().as_str(),
                "scan" | "allocate" | "distribute" | "or_else"
            ) =>
        {
            let mut calls = Vec::new();
            let mut source = &*walk.expr;
            while let Expr::MethodCall(call) = source
                && matches!(
                    call.method.to_string().as_str(),
                    "scan" | "allocate" | "distribute" | "or_else"
                )
            {
                calls.push(call);
                source = &call.receiver;
            }
            let mapped = match source {
                Expr::MethodCall(call) if call.method == "map" && call.args.len() == 1 => {
                    let value = weight(&call.args[0], &["__query_entry"])?;
                    source = &call.receiver;
                    quote!(let __query_entry = #value;)
                }
                _ => quote!(),
            };
            let range = Range::read(source)?;
            let bounds = range.bounds();
            let body = &walk.body;
            let mut params = bindings.elems.iter();
            let item = params
                .next()
                .ok_or_else(|| Error::new_spanned(bindings, "name the source item"))?;
            let planned = match calls.as_slice() {
                [fallback, distribution, ..]
                    if fallback.method == "or_else"
                        && distribution.method == "distribute"
                        && fallback.args.len() == 2 =>
                {
                    Some(calls.remove(0))
                }
                _ => None,
            };
            let distribution = calls
                .first()
                .copied()
                .filter(|call| call.method == "distribute");
            if distribution.is_some() {
                calls.remove(0);
            }
            let mut start = quote!();
            let mut step = quote!();
            let names = (0..calls.len())
                .map(|i| format!("__step_{i}"))
                .collect::<Vec<_>>();
            let mut args = vec!["__query_entry"];
            for (i, call) in calls.into_iter().rev().enumerate() {
                let state = format_ident!("__running_{i}");
                let output = format_ident!("__step_{i}");
                match (call.method.to_string().as_str(), call.args.len()) {
                    ("scan", 1) => {
                        let value = weight(&call.args[0], &args)?;
                        start.extend(quote!(let mut #state = 0u64;));
                        let advance = add(compiler, &state, &value);
                        step.extend(quote!(let #output = #state; #advance));
                    }
                    ("allocate", 3) => {
                        let amount = &call.args[0];
                        let total = &call.args[1];
                        let value = weight(&call.args[2], &args)?;
                        start.extend(quote!(let mut #state = ::bad_econ_core::model::query::Allocation::new(#amount, #total);));
                        step.extend(quote!(let #output = #state.share(#value);));
                    }
                    _ => Err(Error::new_spanned(
                        call,
                        "use scan(weight) or allocate(amount, total, weight)",
                    ))?,
                }
                args.push(&names[i]);
            }
            if !mapped.is_empty() && distribution.is_some() {
                Err(Error::new_spanned(
                    source,
                    "map the distribution weight inside distribute",
                ))?;
            }
            let input = quote! { let __query_index = __position; let __query_entry = __first + __position; #mapped };
            let program = match distribution {
                Some(call) if call.args.len() == 2 && params.len() == 2 => {
                    let share = params.next();
                    let total = params.next();
                    let capacity = range.capacity()?;
                    let amount = &call.args[0];
                    let claim = weight(&call.args[1], &args)?;
                    let fallback = fallback(planned)?;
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
                None if params.len() == names.len() => {
                    let values = names.iter().map(|name| format_ident!("{}", name));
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
                _ => Err(Error::new_spanned(
                    bindings,
                    "bind the row and each scan result, or (row, share, total) for distribute",
                ))?,
            };
            parse2(quote!({ #bounds #start #program })).map(Some)
        }
        _ => Ok(None),
    }
}

fn fallback(call: Option<&ExprMethodCall>) -> Result<proc_macro2::TokenStream> {
    match call {
        Some(call) => {
            let total = &call.args[0];
            let value = weight(&call.args[1], &["__query_entry"])?;
            Ok(quote! {
                let mut __whole = __total;
                if __total == 0 {
                    __whole = #total;
                    for __position in 0u32..__size {
                        let __query_index = __position;
                        let __query_entry = __first + __position;
                        __weights[__position as usize] = #value;
                    }
                }
            })
        }
        None => Ok(quote!(let __whole = __total;)),
    }
}
