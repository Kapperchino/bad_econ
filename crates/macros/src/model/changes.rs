use super::population;
use crate::{
    columns::{argument, type_name},
    syntax::attribute,
};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::BTreeMap;
use syn::{Error, Fields, Ident, ImplItem, Item, ItemStruct, Result, ReturnType, parse_quote};

struct Change {
    method: Ident,
    watcher: Ident,
    link: Option<Ident>,
    source: Ident,
    ty: syn::Type,
    initial: syn::Expr,
    field: Ident,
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
                        && let Some(watch) = attribute::<syn::Expr>(&method.attrs, "when_changed")?
                    {
                        let (source, field, link, read) = match &watch {
                            syn::Expr::Path(path) if let Some(field) = path.path.get_ident() => (
                                owner.clone(),
                                field.clone(),
                                None,
                                parse_quote!(self.#field),
                            ),
                            syn::Expr::Field(access)
                                if let syn::Member::Named(field) = &access.member
                                    && let syn::Expr::Path(path) = &*access.base
                                    && let Some(link) = path.path.get_ident() =>
                            {
                                let source = column(&owner, link)
                                    .and_then(|ty| argument(&ty, "Ref").cloned())
                                    .ok_or_else(|| {
                                        Error::new_spanned(link, "watch a Ref field on this entity")
                                    })?;
                                let source = population::name(&source)?;
                                method.sig.inputs.push(parse_quote!(__watched: &[#source]));
                                (
                                    source,
                                    field.clone(),
                                    Some(link.clone()),
                                    parse_quote!(__watched[self.#link.row()].#field),
                                )
                            }
                            _ => Err(Error::new_spanned(&watch, "watch a field or link.field"))?,
                        };
                        let ty = column(&source, &field).ok_or_else(|| {
                            Error::new_spanned(&field, "watch a u32, u64, i32 or bool field")
                        })?;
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
                        let read: syn::Expr = read;
                        let rule = &method.sig.ident;
                        let seen = format_ident!("__seen_{rule}");
                        let prior = format_ident!("__before_{rule}");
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
                                rule,
                                "use #[when_changed(field)] on a mutable rule without another schedule",
                            ))?;
                        }
                        let body = &method.block;
                        method.block = parse_quote!({
                            if !self.#seen || self.#prior != #read {
                                self.#prior = #read;
                                self.#seen = true;
                                #body
                            }
                        });
                        changes.0.entry(owner.clone()).or_default().push(Change {
                            field,
                            link,
                            source,
                            ty,
                            initial,
                            method: rule.clone(),
                            watcher: attribute::<Ident>(&method.attrs, "named")?.unwrap_or_else(
                                || format_ident!("{}_{rule}", crate::table::snake(&owner)),
                            ),
                            seen,
                            prior,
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
            .filter(move |change| change.source == *owner && change.field == *field)
            .map(|change| population::Input::Journal {
                column: change.field.clone(),
                watcher: change.watcher.clone(),
            })
    }

    pub fn filter(&self, owner: &Ident, method: &Ident, name: &Ident) -> Option<TokenStream> {
        let change = self.0.get(owner)?.iter().find(|c| c.method == *method)?;
        let source = &change.source;
        let field = &change.field;
        let link = match &change.link {
            None => quote!(None),
            Some(link) => {
                quote!(Some(::bad_econ_core::table::ColumnId { table: <#owner as ::bad_econ_core::table::TableName>::NAME, name: stringify!(#link) }))
            }
        };
        Some(
            quote!(#[model_changes(::bad_econ_core::filter::Changes::filter(
                ::std::any::type_name::<#name>(),
                ::bad_econ_core::table::ColumnId { table: <#source as ::bad_econ_core::table::TableName>::NAME, name: stringify!(#field) },
                #link,
            ))]),
        )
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
