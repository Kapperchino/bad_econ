use super::{Execution, Query, Reduction, Source, Sources};
use proc_macro2::TokenStream;
use quote::quote;

pub(super) fn runtime(query: &Query, sources: &Sources<'_>) -> Option<TokenStream> {
    let source = quote!(bad_econ_compute::system::QuerySource);
    let input = match &query.chain.source {
        Source::Rows(name) | Source::Sorted { list: name, .. } => {
            let entity = sources.population(name)?.entity();
            quote!(#source::Rows(<#entity as ::bad_econ_core::table::TableName>::NAME))
        }
        Source::Related { list, .. } => {
            let entity = sources.population(list)?.entity();
            let owner = sources.owner;
            quote!(#source::Related {
                table: <#entity as ::bad_econ_core::table::TableName>::NAME,
                owner: <#owner as ::bad_econ_core::table::TableName>::NAME,
            })
        }
        Source::Range { .. } => {
            let length = crate::model::ir::execution::bound(&query.chain.source)?;
            quote!(#source::Range(#length))
        }
        _ => None?,
    };
    let thresholds = Execution::thresholds(query, &sources.sparse);
    let serial = thresholds.serial_through;
    let group = thresholds.workgroup_from;
    let whole = match query.chain.reduction {
        Reduction::Count
        | Reduction::Accumulate(_)
        | Reduction::Sum
        | Reduction::WideSum
        | Reduction::BoundedMinimum(_)
        | Reduction::BoundedMaximum(_)
        | Reduction::Minimum
        | Reduction::Maximum => quote!(Some(#group)),
        _ => quote!(None),
    };
    Some(quote!(bad_econ_compute::system::QueryWork {
        workgroup_from: #whole,
        source: #input,
        serial_through: #serial,
    }))
}
