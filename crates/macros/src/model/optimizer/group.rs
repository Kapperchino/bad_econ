use crate::model::{
    ir::{Aggregate, Program, Symbols},
    population,
};
use quote::{format_ident, quote};
use syn::{Expr, Ident, ItemFn, parse_quote};

pub(in crate::model) struct Group {
    owner: Ident,
    output: Ident,
    source: Ident,
    value: Ident,
    link: Ident,
    predicate: Option<Ident>,
}

impl Group {
    pub fn infer(item: &mut ItemFn, owner: &Ident, table: &Ident) -> Option<Self> {
        (item.sig.inputs.len() == 2
            && item.sig.generics.params.is_empty()
            && item.attrs.is_empty())
        .then_some(())?;
        let population = item
            .sig
            .inputs
            .iter()
            .find_map(|a| population::Population::parse(a).ok().flatten())?;
        let source = population.entity().clone();
        (&source != table).then_some(())?;
        let mut symbols = Symbols::default();
        symbols.rows.insert(owner.clone());
        let store = Program::lower(&symbols, &item.block).output()?;
        let output = store.field;
        let rhs = store.expression;
        let Expr::MethodCall(sum) = rhs else { None? };
        let aggregate = Aggregate::of(sum)?;
        (population.named(&aggregate.list) && aggregate.incremental()).then_some(())?;
        let group = Self {
            owner: owner.clone(),
            output: output.clone(),
            source,
            value: aggregate.value,
            link: aggregate.link,
            predicate: aggregate.predicate,
        };
        *item.block = parse_quote!({
            let __measured = #rhs;
            #owner.#output = __measured;
        });
        Some(group)
    }

    pub fn bind(self, item: &mut ItemFn, table: &Ident, lanes: Option<&Ident>) {
        let Self {
            owner,
            output,
            source,
            value,
            link,
            predicate,
        } = self;
        let column = |table: &Ident, name: &Ident| {
            let module = crate::table::snake(table);
            quote!(<#module::#name as ::bad_econ_core::table::ColumnMarker>::ID)
        };
        let flag = predicate.as_ref().map_or_else(
            || quote!(None),
            |name| {
                let id = column(&source, name);
                quote!(Some(#id))
            },
        );
        let input = column(&source, &value);
        let key = column(&source, &link);
        let target = column(table, &output);
        item.attrs.push(
            parse_quote!(#[model_changes(::bad_econ_core::filter::Changes::sum(
                ::std::any::type_name::<Self>(), #input, #key, #flag, #target
            ))]),
        );
        item.sig
            .inputs
            .push(parse_quote!(__running: ::bad_econ_core::filter::RunningSum));
        let setter = format_ident!("set_{output}");
        let body = &item.block;
        let store = quote! {
            let __amount = ::bad_econ_core::filter::RunningSum::total(__totals, #owner.id().row(), &mut __query_faults);
            #owner.#setter(__amount);
        };
        let store = match lanes {
            Some(_) => quote!(if __query_group.leader() { #store }),
            None => store,
        };
        *item.block = parse_quote!({
            #[comptime]
            match &__running.words {
                ComptimeOption::Some(__totals) => { #store }
                ComptimeOption::None => #body
            }
        });
    }
}
