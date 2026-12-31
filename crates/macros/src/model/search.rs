use super::{population::Input, query};
use std::collections::BTreeSet;
use syn::{Error, Expr, ExprMethodCall, Ident, Result, parse_quote};

pub(super) fn route(
    reader: &Ident,
    call: &ExprMethodCall,
    inputs: &mut BTreeSet<Input>,
) -> Result<Expr> {
    let args = call.args.iter().collect::<Vec<_>>();
    let method = call.method.to_string();
    let one = parse_quote!(1u32);
    let (nodes, start, end, from, to, weight) = match (method.as_str(), args.as_slice()) {
        ("reachable", [nodes, start, end, from, to]) => (nodes, start, end, from, to, None),
        ("component", [nodes, start, from, to]) => (nodes, start, start, from, to, None),
        ("shortest_path" | "max_flow", [nodes, start, end, from, to, weight]) => {
            (nodes, start, end, from, to, Some(weight))
        }
        _ => Err(Error::new_spanned(
            call,
            "supply node count, origin, destination (except component), endpoints and cost or capacity for weighted edges",
        ))?,
    };
    let from = query::edge(from)?;
    let to = query::edge(to)?;
    let weight = weight
        .map(|value| query::edge(value))
        .transpose()?
        .unwrap_or(one);
    inputs.insert(Input::QueryFaults);
    let mut reverse = quote::quote!();
    let finish = match method.as_str() {
        "reachable" => quote::quote!(__paths.to(__goal, &mut __query_faults).found()),
        "component" => {
            reverse = quote::quote! {
                let __back = __paths.relax(#to, #from, 1u32, &mut __query_faults);
                __changed = __changed || __back;
            };
            quote::quote!(__paths.component())
        }
        _ => quote::quote!(__paths.to(__goal, &mut __query_faults)),
    };
    match method.as_str() {
        "max_flow" => Ok(parse_quote!({
            let mut __flow = ::bad_econ_core::model::search::Flow::new(
                comptime!(const { ::bad_econ_core::model::query::capacity(#nodes) }));
            for __query_index in 0u32..#reader.count() {
                let __query_entry = #reader.indexed(__query_index);
                __flow.connect(#from,#to,#weight,&mut __query_faults);
            }
            __flow.maximum(#start,#end,&mut __query_faults)
        })),
        _ => Ok(parse_quote!({
            let mut __paths = ::bad_econ_core::model::search::Paths::from(
                #start, comptime!(const { ::bad_econ_core::model::query::capacity(#nodes) }), &mut __query_faults);
            let __goal = #end;
            let mut __changed = true;
            let mut __round = 0u32;
            while __changed && __round < const { #nodes as u32 } {
                __changed = false;
                for __query_index in 0u32..#reader.count() {
                    let __query_entry = #reader.indexed(__query_index);
                    let __better = __paths.relax(#from, #to, #weight, &mut __query_faults);
                    __changed = __changed || __better;
                    #reverse
                }
                __round += 1;
            }
            #finish
        })),
    }
}

pub(super) fn nearest(binding: &Ident, field: &Ident, radius: &Expr) -> Expr {
    parse_quote!({
        let mut __best_id = const { u32::MAX };
        let mut __best_distance = const { f32::MAX };
        for __item in #binding.within(__entity.#field(), #radius).except(__entity.id()) {
            let __distance = __item.distance_squared;
            let __candidate = __item.id.row();
            if __distance < __best_distance || (__distance == __best_distance && __candidate < __best_id) {
                __best_distance = __distance;
                __best_id = __candidate;
            }
        }
        ::bad_econ_core::model::search::Nearest { index: __best_id, distance_squared: __best_distance }
    })
}
