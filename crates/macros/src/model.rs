mod lifecycle;
mod population;
mod rule;

use crate::{
    columns::type_name,
    syntax::{marked, named_fields},
    table,
};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::BTreeSet;
use syn::{Error, Ident, ImplItem, Item, ItemMod, ItemStruct, Result, parse_quote, parse2};

#[derive(Default)]
struct Model {
    quantities: BTreeSet<Ident>,
    metrics: BTreeSet<Ident>,
    spawned: BTreeSet<Ident>,
    types: Vec<TokenStream>,
    setup: Vec<TokenStream>,
    steps: Vec<TokenStream>,
}

impl Model {
    fn column(&mut self, field: &mut syn::Field) -> Result<()> {
        let ty = type_name(&field.ty);
        let counted = matches!(ty.as_str(), "u32" | "u64" | "bool");
        let mut account = None;
        for attr in std::mem::take(&mut field.attrs) {
            let key = attr
                .path()
                .get_ident()
                .map(ToString::to_string)
                .unwrap_or_default();
            match key.as_str() {
                "doc" => (),
                "sight" => field.attrs.push(attr),
                "observe" if counted => {
                    let metric = attr.parse_args::<Ident>()?;
                    self.metrics
                        .insert(metric.clone())
                        .then_some(())
                        .ok_or_else(|| {
                            Error::new_spanned(&metric, "each observation needs a distinct name")
                        })?;
                    let marker = format_ident!("__metric_{metric}");
                    field.attrs.push(parse_quote!(#[policy(Observed<#marker>)]));
                }
                "conserved" | "produced" | "consumed" if counted => {
                    let quantity = attr.parse_args::<Ident>()?;
                    let marker = format_ident!("__quantity_{quantity}");
                    self.quantities.insert(quantity);
                    let policy: syn::Attribute = match key.as_str() {
                        "conserved" => parse_quote!(#[policy(Conserved<#marker>)]),
                        "produced" => parse_quote!(#[policy(Produces<#marker>)]),
                        _ => parse_quote!(#[policy(Consumes<#marker>)]),
                    };
                    if key != "conserved" {
                        field.attrs.push(parse_quote!(#[policy(Reset<Daily>)]));
                    }
                    if account.replace(policy).is_some() {
                        Err(Error::new_spanned(
                            attr,
                            "use one accounting role per field",
                        ))?;
                    }
                }
                "observe" | "conserved" | "produced" | "consumed" => Err(Error::new_spanned(
                    &field.ty,
                    "totals require u32, u64 or bool",
                ))?,
                _ => Err(Error::new_spanned(
                    attr,
                    "expected observe, conserved, produced, consumed or sight",
                ))?,
            }
        }
        field.attrs.extend(account);
        field.attrs.push(parse_quote!(#[opening]));
        Ok(())
    }

    fn entity(&mut self, mut storage: ItemStruct) -> Result<()> {
        let mut host = storage.clone();
        for field in &mut host.fields {
            field.attrs.retain(|attr| attr.path().is_ident("doc"));
        }
        storage
            .fields
            .iter_mut()
            .try_for_each(|field| self.column(field))?;
        let fields = named_fields(&host, "an entity needs named fields")?;
        let names = fields
            .iter()
            .filter_map(|field| field.ident.as_ref())
            .collect::<Vec<_>>();
        let setters = names.iter().map(|name| format_ident!("set_{name}"));
        let name = &host.ident;
        let table = table::entity(&storage, quote!(#host))?;
        self.types.push(quote! {
            #table

            impl ::bad_econ_core::model::Entity for #name {
                fn store(self, rows: &mut Self::Mirror, index: usize) {
                    #(rows.#setters(index, self.#names);)*
                }

                fn load(rows: &Self::Mirror, index: usize) -> Self {
                    Self { #(#names: rows.#names(index),)* }
                }
            }
        });
        self.setup.push(quote!(builder.table::<#name>();));
        Ok(())
    }

    fn add(&mut self, item: Item) -> Result<()> {
        match item {
            Item::Struct(mut settings) if marked(&settings.attrs, "settings") => {
                settings
                    .attrs
                    .retain(|attr| !attr.path().is_ident("settings"));
                self.types
                    .push(quote!(#[::bad_econ_core::parameters] #settings));
            }
            Item::Struct(entity) => self.entity(entity)?,
            Item::Impl(block) if block.trait_.is_none() => {
                let owner = &block.self_ty;
                for item in block.items {
                    let method = match item {
                        ImplItem::Fn(method) => Ok(method),
                        other => Err(Error::new_spanned(other, "expected a model method")),
                    }?;
                    let rule = rule::Rule::compile(owner, method)?;
                    if let lifecycle::Stage::Spawn(target) = rule.stage {
                        self.spawned.insert(target);
                    }
                    self.types.push(rule.definition);
                    self.steps.push(rule.step);
                }
            }
            Item::Fn(function) => self.types.push(quote!(#[cube] #function)),
            Item::Use(_) | Item::Const(_) => self.types.push(quote!(#item)),
            other => Err(Error::new_spanned(
                other,
                "expected an entity, settings, methods or a calculation",
            ))?,
        }
        Ok(())
    }

    fn emit(self) -> TokenStream {
        let quantities = self.quantities.iter().map(|q| {
            let name = format_ident!("__quantity_{q}");
            quote! {
                #[allow(non_camel_case_types)]
                struct #name;
                impl Quantity for #name {
                    const NAME: &'static str = stringify!(#q);
                }
            }
        });
        let metrics = self.metrics.iter().map(|m| {
            let name = format_ident!("__metric_{m}");
            quote! {
                #[allow(non_camel_case_types)]
                struct #name;
                impl Metric for #name {
                    const NAME: &'static str = stringify!(#m);
                }
            }
        });
        let Self {
            types,
            setup,
            steps,
            ..
        } = self;
        quote! {
            use ::bad_econ_core::prelude::*;
            use ::bad_econ_core::model::backend::{bad_econ_compute, cubecl};
            #(#quantities)*
            #(#metrics)*
            #(#types)*

            pub fn builder() -> ::bad_econ_core::world::WorldBuilder {
                let mut builder = ::bad_econ_core::world::WorldBuilder::default();
                #(#setup)*
                #(#steps)*
                builder
            }
        }
    }
}

pub fn expand(arguments: TokenStream, item: TokenStream) -> Result<TokenStream> {
    let module: ItemMod = parse2(item)?;
    let attrs = module.attrs;
    let visibility = module.vis;
    let name = module.ident;
    let mut model = Model::default();
    match module.content {
        Some((_, items)) if arguments.is_empty() => {
            items.iter().cloned().try_for_each(|item| model.add(item))?;
            model.spawned.iter().try_for_each(|name| {
                let target = items
                    .iter()
                    .find_map(|item| match item {
                        Item::Struct(item)
                            if item.ident == *name && !marked(&item.attrs, "settings") =>
                        {
                            Some(item)
                        }
                        _ => None,
                    })
                    .ok_or_else(|| {
                        Error::new_spanned(name, "spawn requires an entity in this model")
                    })?;
                model.types.push(lifecycle::initializer(target)?);
                Ok::<_, Error>(())
            })
        }
        _ => Err(Error::new_spanned(
            &name,
            "use #[model] on an inline module",
        )),
    }?;
    let body = model.emit();
    Ok(quote! {
        #(#attrs)*
        #visibility mod #name { #body }
    })
}
