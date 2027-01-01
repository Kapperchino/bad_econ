mod control;
mod graph;
mod locals;
mod lower;
mod memory;
mod types;

use graph::{Kind, Verified};
use lower::Lower;
use std::collections::BTreeSet;
use syn::{Block, Expr, Result, ReturnType, Signature, Type, parse_quote};
use types::Data;
pub(in crate::model) use types::Types;

pub(in crate::model) fn unused(body: &Block, candidates: &BTreeSet<usize>) -> BTreeSet<usize> {
    match candidates.is_empty() {
        true => BTreeSet::new(),
        false => Lower::new(&Types::default()).unused(body, candidates),
    }
}

pub(in crate::model) fn summary(
    sig: &Signature,
    body: &Block,
    owner: Option<&Type>,
    types: &Types,
) -> Result<Expr> {
    report(
        sig,
        body,
        owner,
        types,
        parse_quote!(::bad_econ_core::model::query::FunctionInfo),
    )
}

pub(in crate::model) fn system(item: &syn::ItemFn) -> Result<Expr> {
    report(
        &item.sig,
        &item.block,
        None,
        &Types::default(),
        parse_quote!(bad_econ_compute::system::FunctionInfo),
    )
}

fn report(
    sig: &Signature,
    body: &Block,
    owner: Option<&Type>,
    types: &Types,
    record: syn::Path,
) -> Result<Expr> {
    let graph = Lower::new(types).function(sig, body, owner);
    let verified = Verified::new(&graph, sig.ident.span())?;
    let name = &sig.ident;
    let qualified = match owner {
        Some(owner) => quote::quote!(concat!(
            module_path!(),
            "::",
            stringify!(#owner),
            "::",
            stringify!(#name)
        )),
        None => quote::quote!(concat!(module_path!(), "::", stringify!(#name))),
    };
    let result = match &sig.output {
        ReturnType::Default => Data::Unit,
        ReturnType::Type(_, ty) => types.resolve(ty),
    }
    .describe();
    let blocks = verified.graph.blocks.len();
    let definitions = graph.defs.len();
    let merges = graph.defs.iter().filter(|d| d.kind == Kind::Merge).count();
    let uses = verified.uses.iter().map(Vec::len).sum::<usize>()
        + graph.blocks.iter().filter_map(|b| b.end.input()).count();
    let peak_live = verified.lifetimes.peak;
    let peak_words = verified.lifetimes.peak_words;
    let escapes = verified
        .escaping
        .iter()
        .filter(|id| graph.ty(**id).contains_storage())
        .count();
    let aliases = graph
        .memory
        .conflicts
        .values()
        .map(BTreeSet::len)
        .sum::<usize>();
    let calls = &graph.memory.calls;
    let resolved = &graph.memory.resolved;
    let effects = &graph.memory.effects;
    let conflicts = graph
        .memory
        .conflicts
        .iter()
        .flat_map(|(a, others)| others.iter().map(move |b| format!("{a} ~ {b}")))
        .collect::<Vec<_>>();
    let ranges = graph
        .names
        .iter()
        .filter_map(|(id, name)| {
            let ty = graph.ty(*id);
            let n = ty.integer()?;
            (n != bad_econ_ir::Unsigned::full(n.width()))
                .then(|| format!("{name} {}", ty.describe()))
        })
        .collect::<BTreeSet<_>>();
    let inputs = &graph.memory.reads;
    let outputs = &graph.memory.writes;
    let collections = graph
        .defs
        .iter()
        .enumerate()
        .filter_map(|(i, def)| {
            let series = def.ty.series()?;
            let lifetime = match verified.escaping.contains(&graph::Id(i)) {
                true => "escapes",
                false if verified.lifetimes.crosses_block(graph::Id(i)) => "across blocks",
                false => "local",
            };
            Some(format!(
                "{} {} {lifetime}",
                series.describe(),
                series.ownership()
            ))
        })
        .collect::<BTreeSet<_>>();
    let boundaries = &graph.memory.boundaries;
    Ok(parse_quote! {
        #record {
            name: #qualified, peak_words:#peak_words,optimizations:&[],
            result: #result, blocks: #blocks, definitions: #definitions, merges: #merges, uses: #uses, peak_live: #peak_live, escapes: #escapes, aliases: #aliases,
            calls: &[#(#calls),*],resolved:&[#(#resolved),*], conflicts: &[#(#conflicts),*], ranges: &[#(#ranges),*],
            effects: &[#(#effects),*], inputs: &[#(#inputs),*], outputs: &[#(#outputs),*], collections: &[#(#collections),*], boundaries: &[#(#boundaries),*],
        }
    })
}

pub(in crate::model) fn marker(info: &Expr) -> syn::Stmt {
    parse_quote!(::bad_econ_core::model::query::describe_function(comptime!(#info));)
}
