use super::population;
use crate::{columns::type_name, syntax::attribute};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::BTreeMap;
use syn::{Error, Fields, Ident, ImplItem, Item, ItemStruct, Result, ReturnType, parse_quote};

struct Change {
    field: Ident,
    seen: Ident,
    prior: Ident,
}

#[derive(Default)]
pub(super) struct Changes(BTreeMap<Ident, Vec<Change>>);

impl Changes {
    pub fn collect(items: &mut [Item]) -> Result<Self> {
        let mut changes = Self::default();
        for item in items {
            if let Item::Impl(block) = item {
                let owner = population::name(&block.self_ty)?;
                for member in &mut block.items {
                    if let ImplItem::Fn(method) = member
                        && let Some(field) = attribute::<Ident>(&method.attrs, "when_changed")?
                    {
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
                            if !self.#seen || self.#prior != self.#field {
                                self.#prior = self.#field;
                                self.#seen = true;
                                #body
                            }
                        });
                        changes.0.entry(owner.clone()).or_default().push(Change {
                            field,
                            seen,
                            prior,
                        });
                    }
                }
            }
        }
        Ok(changes)
    }

    pub fn columns(&self, storage: &mut ItemStruct) -> Result<()> {
        if let Fields::Named(fields) = &mut storage.fields
            && let Some(changes) = self.0.get(&storage.ident)
        {
            for Change { field, seen, prior } in changes {
                let ty = fields
                    .named
                    .iter()
                    .find(|f| f.ident.as_ref() == Some(field))
                    .map(|f| &f.ty)
                    .filter(|ty| matches!(type_name(ty).as_str(), "u32" | "u64" | "i32" | "bool"))
                    .ok_or_else(|| {
                        Error::new_spanned(
                            field,
                            "watch a u32, u64, i32 or bool field on this entity",
                        )
                    })?;
                fields.named.push(parse_quote!(#[opening] pub #prior: #ty));
                fields.named.push(parse_quote!(#[opening] pub #seen: bool));
            }
        }
        Ok(())
    }

    pub fn initialize(&self, owner: &Ident) -> TokenStream {
        let reset = self.0.get(owner).into_iter().flatten().map(|change| {
            let field = &change.field;
            let first = format_ident!("set_{}", change.seen);
            let prior = format_ident!("set_{}", change.prior);
            quote!(child.#first(false); child.#prior(value.#field);)
        });
        quote!(#(#reset)*)
    }
}
