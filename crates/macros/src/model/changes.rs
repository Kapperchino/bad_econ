use super::population;
use crate::{
    columns::{argument, type_name},
    syntax::attribute,
};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::BTreeMap;
use syn::{Error, Fields, Ident, ImplItem, Item, ItemStruct, Result, ReturnType, parse_quote};

#[derive(PartialEq)]
struct Hop {
    owner: Ident,
    field: Ident,
}

fn path(expr: &syn::Expr) -> Result<Vec<Ident>> {
    match expr {
        syn::Expr::Path(name) if let Some(field) = name.path.get_ident() => Ok(vec![field.clone()]),
        syn::Expr::Field(access) if let syn::Member::Named(field) = &access.member => {
            let mut fields = path(&access.base)?;
            fields.push(field.clone());
            Ok(fields)
        }
        _ => Err(Error::new_spanned(
            expr,
            "follow Ref fields to a watched value",
        )),
    }
}

struct Change {
    method: Ident,
    watcher: Ident,
    links: Vec<Hop>,
    aggregate: Option<Ident>,
    source: Ident,
    ty: syn::Type,
    initial: syn::Expr,
    field: Ident,
    predicate: Option<Ident>,
    seen: Ident,
    prior: Ident,
}

#[derive(Default)]
pub(super) struct Changes(BTreeMap<Ident, Vec<Change>>);

impl Changes {
    pub fn collect(items: &mut [Item]) -> Result<Self> {
        let mut changes = Self::default();
        let types = items
            .iter()
            .filter_map(|item| match item {
                Item::Struct(entity) => Some((entity.ident.clone(), entity.clone())),
                _ => None,
            })
            .collect::<BTreeMap<_, _>>();
        let column = |entity: &Ident, field: &Ident| {
            types
                .get(entity)
                .and_then(|item| item.fields.iter().find(|f| f.ident.as_ref() == Some(field)))
                .map(|f| f.ty.clone())
        };
        for item in items {
            if let Item::Impl(block) = item {
                let owner = population::name(&block.self_ty)?;
                for member in &mut block.items {
                    if let ImplItem::Fn(method) = member
                        && let Some(attr) = method
                            .attrs
                            .iter()
                            .find(|attr| attr.path().is_ident("when_changed"))
                    {
                        let watches = attr.parse_args_with(syn::punctuated::Punctuated::<syn::Expr,syn::Token![,]>::parse_terminated)?;
                        if watches.is_empty() {
                            Err(Error::new_spanned(attr, "watch at least one field"))?;
                        }
                        method
                            .attrs
                            .retain(|attr| !attr.path().is_ident("when_changed"));
                        let mutable = method
                            .sig
                            .receiver()
                            .is_some_and(|r| r.mutability.is_some());
                        let scheduled = method
                            .attrs
                            .iter()
                            .any(|a| !a.path().is_ident("doc") && !a.path().is_ident("named"));
                        if scheduled
                            || !mutable
                            || !matches!(method.sig.output, ReturnType::Default)
                        {
                            Err(Error::new_spanned(
                                &method.sig.ident,
                                "use #[when_changed(field)] on a mutable rule without another schedule",
                            ))?;
                        }
                        let mut prepare = TokenStream::new();
                        let mut condition = quote!(false);
                        let mut save = TokenStream::new();
                        for (slot, watch) in watches.iter().enumerate() {
                            let mut predicate = None;
                            let total = format_ident!("__watched_total_{slot}");
                            let mut links = Vec::new();
                            let mut aggregate = None;
                            let mut source = owner.clone();
                            let mut row: syn::Expr = parse_quote!(self);
                            let mut setup = TokenStream::new();
                            let mut fields = match watch {
                                syn::Expr::Call(call)
                                    if matches!(&*call.func, syn::Expr::Path(name) if name.path.is_ident("sum"))
                                        && (1..=2).contains(&call.args.len()) =>
                                {
                                    let parts = path(&call.args[0])?;
                                    let [entity, link, value] = parts.as_slice() else {
                                        Err(Error::new_spanned(
                                            call,
                                            "watch sum(Entity.link.value)",
                                        ))?
                                    };
                                    let target = column(entity, link)
                                        .and_then(|ty| argument(&ty, "Ref").cloned());
                                    if target.as_ref().map(population::name).transpose()?.as_ref()
                                        != Some(&owner)
                                    {
                                        Err(Error::new_spanned(
                                            link,
                                            format!("expected a Ref to {owner}"),
                                        ))?;
                                    }
                                    aggregate = Some(link.clone());
                                    source = entity.clone();
                                    let list = format_ident!("__related_{slot}");
                                    method.sig.inputs.push(parse_quote!(#list: &[#entity]));
                                    let filter = match call.args.get(1) {
                                        Some(arg) => {
                                            let fields = path(arg)?;
                                            let [flag] = fields.as_slice() else {
                                                Err(Error::new_spanned(
                                                    arg,
                                                    "filter a sum with a boolean field on the related population",
                                                ))?
                                            };
                                            if !column(entity, flag)
                                                .is_some_and(|ty| type_name(&ty) == "bool")
                                            {
                                                Err(Error::new_spanned(
                                                    flag,
                                                    "filter a sum with a boolean field on the related population",
                                                ))?;
                                            }
                                            predicate = Some(flag.clone());
                                            quote!(.filter(|item| item.#flag))
                                        }
                                        None => quote!(),
                                    };
                                    setup = quote! {
                                        let #total = #list.related(|item| item.#link) #filter
                                            .map(|item| item.#value as u64).sum::<u64>();
                                    };
                                    vec![value.clone()]
                                }
                                _ => path(watch)?,
                            };
                            let field = fields.pop().expect("field path");
                            for (depth, link) in fields.into_iter().enumerate() {
                                let ty = column(&source, &link)
                                    .and_then(|ty| argument(&ty, "Ref").cloned())
                                    .ok_or_else(|| {
                                        Error::new_spanned(
                                            &link,
                                            format!("watch a Ref field on {source}"),
                                        )
                                    })?;
                                let target = population::name(&ty)?;
                                let list = format_ident!("__watched_{slot}_{depth}");
                                method.sig.inputs.push(parse_quote!(#list: &[#target]));
                                row = parse_quote!(#list[#row.#link.row()]);
                                links.push(Hop {
                                    owner: source,
                                    field: link,
                                });
                                source = target;
                            }
                            let ty = column(&source, &field).ok_or_else(|| {
                                Error::new_spanned(&field, "watch a u32, u64, i32 or bool field")
                            })?;
                            let read: syn::Expr = match &aggregate {
                                Some(_) => parse_quote!(#total),
                                None => parse_quote!(#row.#field),
                            };
                            let ty = match &aggregate {
                                Some(_)
                                    if matches!(
                                        type_name(&ty).as_str(),
                                        "u32" | "u64" | "bool"
                                    ) =>
                                {
                                    parse_quote!(u64)
                                }
                                Some(_) => Err(Error::new_spanned(
                                    &ty,
                                    "sum a boolean or an unsigned value",
                                ))?,
                                None => ty,
                            };
                            let initial: syn::Expr = match type_name(&ty).as_str() {
                                "u32" => parse_quote!(0u32),
                                "u64" => parse_quote!(0u64),
                                "i32" => parse_quote!(0i32),
                                "bool" => parse_quote!(false),
                                _ => Err(Error::new_spanned(
                                    &ty,
                                    "watch a u32, u64, i32 or bool field",
                                ))?,
                            };
                            let rule = &method.sig.ident;
                            let seen = format_ident!("__seen_{rule}_{slot}");
                            let prior = format_ident!("__before_{rule}_{slot}");
                            let current = format_ident!("__current_{slot}");
                            prepare.extend(quote!(#setup let #current = #read;));
                            condition =
                                quote!(#condition || !self.#seen || self.#prior != #current);
                            save.extend(quote!(self.#prior = #current; self.#seen = true;));
                            changes.0.entry(owner.clone()).or_default().push(Change {
                                field,
                                aggregate,
                                links,
                                source,
                                ty,
                                initial,
                                method: rule.clone(),
                                watcher: attribute::<Ident>(&method.attrs, "named")?
                                    .unwrap_or_else(|| {
                                        format_ident!("{}_{rule}", crate::table::snake(&owner))
                                    }),
                                seen,
                                prior,
                                predicate,
                            });
                        }
                        let body = &method.block;
                        method.block = parse_quote!({
                            #prepare
                            if #condition {
                                #save
                                #body
                            }
                        });
                    }
                }
            }
        }
        Ok(changes)
    }

    pub fn watchers(
        &self,
        owner: &Ident,
        field: &Ident,
    ) -> impl Iterator<Item = population::Input> {
        self.0
            .values()
            .flatten()
            .filter(move |change| {
                change.source == *owner
                    && (change.field == *field || change.predicate.as_ref() == Some(field))
            })
            .map(|change| population::Input::Journal {
                column: field.clone(),
                watcher: change.watcher.clone(),
            })
    }

    pub fn filter(&self, owner: &Ident, method: &Ident, name: &Ident) -> Option<TokenStream> {
        let mut paths = BTreeMap::new();
        let mut inputs = Vec::new();
        for change in self
            .0
            .get(owner)?
            .iter()
            .filter(|change| change.method == *method)
        {
            let source = &change.source;
            for field in std::iter::once(&change.field).chain(&change.predicate) {
                let id = (source, field);
                let route = (&change.links, &change.aggregate);
                match paths.insert(id, route) {
                    Some(previous) if previous != route => None?,
                    Some(_) => (),
                    None => {
                        let links = change.links.iter().rev().map(|Hop {owner,field}| {
                            quote!(::bad_econ_core::table::ColumnId { table: <#owner as ::bad_econ_core::table::TableName>::NAME, name: stringify!(#field) })
                        });
                        let input = quote!(::bad_econ_core::table::ColumnId { table: <#source as ::bad_econ_core::table::TableName>::NAME, name: stringify!(#field) });
                        let dependency = quote!(::bad_econ_core::filter::Dependency);
                        inputs.push(match &change.aggregate {
                            Some(link) => quote!(#dependency::aggregate(#input,
                                ::bad_econ_core::table::ColumnId { table: <#source as ::bad_econ_core::table::TableName>::NAME, name: stringify!(#link) })),
                            None => quote!(#dependency::through(#input, vec![#(#links),*])),
                        });
                    }
                }
            }
        }
        (!inputs.is_empty()).then(||quote!(#[model_changes(::bad_econ_core::filter::Changes::watch(
            ::std::any::type_name::<#name>(), <#owner as ::bad_econ_core::table::TableName>::NAME, vec![#(#inputs),*]))]))
    }

    pub fn columns(&self, storage: &mut ItemStruct) -> Result<()> {
        if let Fields::Named(fields) = &mut storage.fields
            && let Some(changes) = self.0.get(&storage.ident)
        {
            for Change {
                ty, seen, prior, ..
            } in changes
            {
                fields.named.push(parse_quote!(#[opening] pub #prior: #ty));
                fields.named.push(parse_quote!(#[opening] pub #seen: bool));
            }
        }
        Ok(())
    }

    pub fn initialize(&self, owner: &Ident) -> TokenStream {
        let reset = self.0.get(owner).into_iter().flatten().map(|change| {
            let initial = &change.initial;
            let first = format_ident!("set_{}", change.seen);
            let prior = format_ident!("set_{}", change.prior);
            quote!(child.#first(false); child.#prior(#initial);)
        });
        quote!(#(#reset)*)
    }
}
