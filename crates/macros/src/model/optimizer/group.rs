use super::graph::projection;
use crate::{columns::type_name, model::population};
use quote::{format_ident, quote};
use syn::{Expr, ExprMethodCall, Ident, ItemFn, Member, Pat, Stmt, parse_quote};

pub(in crate::model) struct Group {
    owner: Ident,
    output: Ident,
    source: Ident,
    value: Ident,
    link: Ident,
    predicate: Option<Ident>,
}

fn call<'a>(expr: &'a Expr, method: &str) -> Option<&'a ExprMethodCall> {
    match expr {
        Expr::MethodCall(call) if call.method == method => Some(call),
        _ => None,
    }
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
        let (last, prefix) = item.block.stmts.split_last()?;
        let Stmt::Expr(Expr::Assign(set), _) = last else {
            None?
        };
        let Expr::Field(out) = &*set.left else { None? };
        let Member::Named(output) = &out.member else {
            None?
        };
        matches!(&*out.base, Expr::Path(p) if p.path.is_ident(owner)).then_some(())?;
        let rhs = match prefix {
            [] => &*set.right,
            [Stmt::Local(local)]
                if let Pat::Ident(binding) = &local.pat
                    && matches!(&*set.right,Expr::Path(p) if p.path.is_ident(&binding.ident)) =>
            {
                &*local.init.as_ref()?.expr
            }
            _ => None?,
        };
        let sum = call(rhs, "sum")?;
        (sum.args.is_empty() && matches!(sum.turbofish.as_ref()?.args.first()?,syn::GenericArgument::Type(t) if type_name(t)=="u64")).then_some(())?;
        let map = call(&sum.receiver, "map")?;
        let value = projection(map)?;
        let (related, predicate) = match call(&map.receiver, "filter") {
            Some(filter) => (
                call(&filter.receiver, "related")?,
                Some(projection(filter)?),
            ),
            None => (call(&map.receiver, "related")?, None),
        };
        let link = projection(related)?;
        (population.matches(&related.receiver)
            && predicate.as_ref() != Some(&value)
            && predicate.as_ref() != Some(&link)
            && link != value)
            .then_some(())?;
        let group = Self {
            owner: owner.clone(),
            output: output.clone(),
            source,
            value,
            link,
            predicate,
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
