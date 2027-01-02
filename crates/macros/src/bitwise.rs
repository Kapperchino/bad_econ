use proc_macro2::TokenStream;
use quote::quote;
use std::collections::BTreeMap;
use syn::{
    BinOp, Error, Expr, FnArg, Ident, ItemFn, Member, Pat, Result, Stmt, Token, Type,
    ext::IdentExt, parse::Parser, punctuated::Punctuated,
};

type Bits = BTreeMap<String, bool>;

fn parameter(input: &FnArg) -> Result<String> {
    match input {
        FnArg::Typed(arg)
            if arg.attrs.is_empty()
                && matches!(&*arg.ty, Type::Path(t) if t.path.is_ident("u32")) =>
        {
            match &*arg.pat {
                Pat::Ident(id)
                    if id.subpat.is_none() && id.mutability.is_none() && id.by_ref.is_none() =>
                {
                    Ok(id.ident.unraw().to_string())
                }
                _ => Err(Error::new_spanned(arg, "expected a named immutable mask")),
            }
        }
        _ => Err(Error::new_spanned(input, "expected a u32 mask")),
    }
}

fn lookup(inputs: &Bits, id: &Ident) -> Result<bool> {
    inputs
        .get(&id.unraw().to_string())
        .copied()
        .ok_or_else(|| Error::new_spanned(id, "unknown mask in proof"))
}

fn bit(inputs: &Bits, expr: &Expr) -> Result<bool> {
    match expr {
        Expr::Path(path) if path.attrs.is_empty() && path.path.get_ident().is_some() => {
            lookup(inputs, &path.path.segments[0].ident)
        }
        Expr::Paren(group) if group.attrs.is_empty() => bit(inputs, &group.expr),
        Expr::Binary(op) if op.attrs.is_empty() => {
            let a = bit(inputs, &op.left)?;
            let b = bit(inputs, &op.right)?;
            match op.op {
                BinOp::BitAnd(_) => Ok(a & b),
                BinOp::BitOr(_) => Ok(a | b),
                _ => Err(Error::new_spanned(
                    op,
                    "use only bitwise intersection and union",
                )),
            }
        }
        _ => Err(Error::new_spanned(expr, "unsupported mask expression")),
    }
}

fn holds(values: &Bits, rules: &Punctuated<Expr, Token![,]>) -> Result<bool> {
    rules.iter().try_fold(true, |valid, rule| match rule {
        Expr::Binary(test) if matches!(test.op, BinOp::Le(_)) => {
            let subset = bit(values, &test.left)?;
            let superset = bit(values, &test.right)?;
            Ok(valid && (!subset || superset))
        }
        _ => Err(Error::new_spanned(rule, "expected a mask subset relation")),
    })
}

pub fn expand(arguments: TokenStream, item: TokenStream) -> Result<TokenStream> {
    let rules = Punctuated::<Expr, Token![,]>::parse_terminated.parse2(arguments)?;
    let function = syn::parse2::<ItemFn>(item)?;
    let names = function
        .sig
        .inputs
        .iter()
        .map(parameter)
        .collect::<Result<Vec<_>>>()?;
    let result = match function.block.stmts.as_slice() {
        [Stmt::Expr(Expr::Struct(output), None)]
            if output.attrs.is_empty()
                && output.rest.is_none()
                && !rules.is_empty()
                && (1..=10).contains(&names.len()) =>
        {
            Ok(output)
        }
        _ => Err(Error::new_spanned(
            &function,
            "a mask proof needs subset rules, one to ten masks and a single record",
        )),
    }?;
    for mask in 0..(1usize << names.len()) {
        let inputs: Bits = names
            .iter()
            .enumerate()
            .map(|(at, name)| (name.clone(), mask & (1 << at) != 0))
            .collect();
        let outputs = result
            .fields
            .iter()
            .map(|field| match &field.member {
                Member::Named(name) if field.attrs.is_empty() => {
                    Ok((name.unraw().to_string(), bit(&inputs, &field.expr)?))
                }
                _ => Err(Error::new_spanned(
                    field,
                    "expected an unconditional named mask",
                )),
            })
            .collect::<Result<Bits>>()?;
        if inputs.keys().ne(outputs.keys()) {
            Err(Error::new_spanned(result, "return each input mask by name"))?;
        }
        let monotone = inputs.iter().all(|(name, set)| !set || outputs[name]);
        if holds(&inputs, &rules)? && !(monotone && holds(&outputs, &rules)?) {
            Err(Error::new_spanned(
                result,
                format!("mask transition violates progression for {inputs:?}"),
            ))?;
        }
    }
    Ok(quote!(#[device_fn] #function))
}
