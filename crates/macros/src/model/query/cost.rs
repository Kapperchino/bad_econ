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
    let serial = (4u32..=32).rev().find(|rows| {
        Execution::for_size(query, &sources.sparse, Some(*rows)) == Execution::Serial
    })?;
    let tuning = match query.chain.reduction {
        Reduction::Count
        | Reduction::Any
        | Reduction::All
        | Reduction::Find
        | Reduction::Accumulate(_)
        | Reduction::Sum
        | Reduction::WideSum
        | Reduction::BoundedMinimum(_)
        | Reduction::Minimum
        | Reduction::Maximum => match query.chain.filtered() {
            true => quote!(Filtered),
            false => quote!(Measured),
        },
        _ => quote!(Population),
    };
    Some(quote!(bad_econ_compute::system::QueryWork {
        tuning: bad_econ_compute::system::QueryTuning::#tuning,
        source: <#entity as ::bad_econ_core::table::TableName>::NAME,
        owners: #owners,
        serial_through: #serial,
    }))
}
