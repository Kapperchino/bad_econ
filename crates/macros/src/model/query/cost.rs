use super::{Execution, Query, Reduction, Source, Sources};
use proc_macro2::TokenStream;
use quote::quote;

pub(super) fn runtime(query: &Query, sources: &Sources<'_>) -> Option<TokenStream> {
    let (name, owners) = match &query.chain.source {
        Source::Rows(name) | Source::Sorted { list: name, .. } => (name, quote!(None)),
        Source::Related { list, .. } => {
            let owner = sources.owner;
            (
                list,
                quote!(Some(<#owner as ::bad_econ_core::table::TableName>::NAME)),
            )
        }
        _ => None?,
    };
    let entity = sources.population(name)?.entity();
    let thresholds = Execution::thresholds(query, &sources.sparse);
    let serial = thresholds.serial_through;
    let group = thresholds.workgroup_from;
    let whole = match query.chain.reduction {
        Reduction::Count
        | Reduction::Accumulate(_)
        | Reduction::Sum
        | Reduction::WideSum
        | Reduction::BoundedMinimum(_)
        | Reduction::Minimum
        | Reduction::Maximum => quote!(Some(#group)),
        _ => quote!(None),
    };
    Some(quote!(bad_econ_compute::system::QueryWork {
        workgroup_from: #whole,
        source: <#entity as ::bad_econ_core::table::TableName>::NAME,
        owners: #owners,
        serial_through: #serial,
    }))
}
