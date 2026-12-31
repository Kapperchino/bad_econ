use super::{population::Input, query};
use std::collections::BTreeSet;
use syn::{Error, Expr, ExprMethodCall, Ident, Result, parse_quote};

pub(super) fn route(
    reader: &Ident,
    call: &ExprMethodCall,
    inputs: &mut BTreeSet<Input>,
) -> Result<Expr> {
    let args = call.args.iter().collect::<Vec<_>>();
    let [nodes, start, end, from, to, weight] = args.as_slice() else {
        Err(Error::new_spanned(
            call,
            "use edges.shortest_path(NODES, start, end, |e| e.from, |e| e.to, |e| e.cost)",
        ))?
    };
    let from = query::edge(from)?;
    let to = query::edge(to)?;
    let weight = query::edge(weight)?;
    inputs.insert(Input::QueryFaults);
    Ok(parse_quote!({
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
            }
            __round += 1;
        }
        __paths.to(__goal, &mut __query_faults)
    }))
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
