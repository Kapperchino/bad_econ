mod aggregate;
pub(crate) mod calculation;
mod changes;
mod events;
mod external;
mod ir;
mod lifecycle;
mod materialize;
mod optimizer;
mod ownership;
mod population;
mod query;
mod queue;
mod rule;
mod search;
mod storage;
mod timing;

use crate::{
    columns::{argument, type_name, value_type},
    syntax::{attribute, marked, named_fields},
    table,
};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::{BTreeMap, BTreeSet};
use syn::{Error, Ident, ImplItem, Item, ItemMod, ItemStruct, Result, parse_quote, parse2};

#[derive(Clone, Copy, PartialEq)]
enum Flow {
    Production,
    Consumption,
}

struct Stock {
    resource: Ident,
    width: syn::Type,
}

struct Counter {
    entity: Ident,
    field: Ident,
    quantity: Ident,
    flow: Flow,
}

#[derive(Default)]
struct Model {
    analysis_types: ir::flow::Types,
    imports: query::Imports,
    changes: changes::Changes,
    graph: optimizer::Graph,
    contributions: optimizer::Contributions,
    layout: optimizer::Layout,
    keys: materialize::Keys,
    quantities: BTreeSet<Ident>,
    cascades: BTreeMap<Ident, BTreeSet<Ident>>,
    links: BTreeMap<Ident, BTreeMap<Ident, Ident>>,
    stocks: BTreeMap<Ident, BTreeMap<Ident, Stock>>,
    counters: Vec<Counter>,
    timers: BTreeMap<Ident, BTreeSet<Ident>>,
    queues: BTreeMap<Ident, BTreeMap<Ident, queue::Queue>>,
    metrics: BTreeSet<Ident>,
    spawned: BTreeSet<Ident>,
    types: Vec<TokenStream>,
    setup: Vec<TokenStream>,
    steps: Vec<TokenStream>,
}

impl Model {
    fn column(&mut self, entity: &Ident, field: &mut syn::Field) -> Result<()> {
        if let Some(target) = argument(&field.ty, "Ref")
            && let Some(name) = &field.ident
        {
            self.links
                .entry(entity.clone())
                .or_default()
                .insert(name.clone(), population::name(target)?);
        }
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
                "cascade" if matches!(attr.meta, syn::Meta::Path(_)) => {
                    let parent = argument(&field.ty, "Ref")
                        .or_else(|| {
                            argument(&field.ty, "Option").and_then(|ty| argument(ty, "Ref"))
                        })
                        .ok_or_else(|| {
                            Error::new_spanned(&field.ty, "cascade needs a Ref or Option<Ref>")
                        })?;
                    let parent = population::name(parent)?;
                    let mut pending = vec![parent.clone()];
                    let mut visited = BTreeSet::new();
                    while let Some(next) = pending.pop() {
                        if next == *entity {
                            Err(Error::new_spanned(
                                &attr,
                                "cascade relationships must be acyclic",
                            ))?;
                        }
                        if visited.insert(next.clone()) {
                            pending.extend(self.cascades.get(&next).into_iter().flatten().cloned());
                        }
                    }
                    self.cascades
                        .entry(entity.clone())
                        .or_default()
                        .insert(parent);
                    field.attrs.push(parse_quote!(#[removed(Drop)]));
                }
                "timer" if ty == "u32" && matches!(attr.meta, syn::Meta::Path(_)) => {
                    let timer = field
                        .ident
                        .clone()
                        .ok_or_else(|| Error::new_spanned(&attr, "name the timer"))?;
                    self.timers.entry(entity.clone()).or_default().insert(timer);
                }
                "timer" => Err(Error::new_spanned(attr, "use #[timer] on a u32 field"))?,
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
                    if let Some(name) = &field.ident
                        && ty != "bool"
                    {
                        match key.as_str() {
                            "conserved" => {
                                self.stocks.entry(entity.clone()).or_default().insert(
                                    name.clone(),
                                    Stock {
                                        resource: quantity.clone(),
                                        width: field.ty.clone(),
                                    },
                                );
                            }
                            _ => self.counters.push(Counter {
                                entity: entity.clone(),
                                field: name.clone(),
                                quantity: quantity.clone(),
                                flow: match key.as_str() {
                                    "produced" => Flow::Production,
                                    _ => Flow::Consumption,
                                },
                            }),
                        }
                    }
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
                    "expected observe, conserved, produced, consumed, timer, cascade or sight",
                ))?,
            }
        }
        if account.is_some()
            && field.ident.as_ref().is_some_and(|name| {
                self.timers
                    .get(entity)
                    .is_some_and(|fields| fields.contains(name))
            })
        {
            Err(Error::new_spanned(&*field, "a timer cannot be a resource"))?;
        }
        field.attrs.extend(account);
        field.attrs.push(parse_quote!(#[opening]));
        Ok(())
    }

    fn queue(&self, owner: &Ident, field: &Ident) -> Option<&queue::Queue> {
        self.queues.get(owner)?.get(field)
    }

    fn timer(&self, entity: &Ident, field: &Ident) -> Result<&Ident> {
        self.timers
            .get(entity)
            .and_then(|fields| fields.get(field))
            .ok_or_else(|| Error::new_spanned(field, "declare a #[timer] field on this entity"))
    }

    fn stock(&self, entity: &Ident, column: &Ident) -> Result<&Ident> {
        Ok(&self.account(entity, column)?.resource)
    }

    fn account(&self, entity: &Ident, column: &Ident) -> Result<&Stock> {
        self.stocks
            .get(entity)
            .and_then(|fields| fields.get(column))
            .ok_or_else(|| {
                Error::new_spanned(
                    column,
                    "transfers need an integer field with #[conserved(quantity)]",
                )
            })
    }

    fn counter(&self, entity: &Ident, column: &Ident, flow: Flow) -> Result<&Ident> {
        let quantity = self.stock(entity, column)?;
        let mut counters = self.counters.iter().filter(|counter| {
            counter.entity == *entity && counter.quantity == *quantity && counter.flow == flow
        });
        match (counters.next(), counters.next()) {
            (Some(counter), None) => Ok(&counter.field),
            _ => {
                let role = match flow {
                    Flow::Production => "produced",
                    Flow::Consumption => "consumed",
                };
                Err(Error::new_spanned(
                    column,
                    format!("declare one integer #[{role}({quantity})] counter on {entity}"),
                ))
            }
        }
    }

    fn entity(&mut self, mut storage: ItemStruct) -> Result<()> {
        let percent = attribute::<syn::LitInt>(&storage.attrs, "spare_percent")?
            .map(|value| value.base10_parse::<u32>())
            .transpose()?
            .unwrap_or_default();
        let identified = marked(&storage.attrs, "identified");
        storage.attrs.retain(|attr| {
            !attr.path().is_ident("spare_percent") && !attr.path().is_ident("identified")
        });
        let mut visibility = None;
        for field in &mut storage.fields {
            if marked(&field.attrs, "visible") {
                if !matches!(type_name(&field.ty).as_str(), "bool" | "u32" | "i32")
                    || visibility.is_some()
                {
                    Err(Error::new_spanned(
                        &*field,
                        "mark one boolean or single-word integer as visible",
                    ))?;
                }
                visibility = field.ident.clone();
                field.attrs.retain(|attr| !attr.path().is_ident("visible"));
            }
        }
        let visibility = visibility.map(|field| {
            quote! {
                const VISIBILITY: Option<&'static str> = Some(stringify!(#field));
            }
        });
        let mut host = storage.clone();
        self.contributions.include(&mut storage);
        let queues = queue::Queue::expand(&mut storage)?;
        for field in &mut host.fields {
            field.attrs.retain(|attr| attr.path().is_ident("doc"));
            let value = value_type(&field.ty);
            if matches!(type_name(&value).as_str(), "Ref" | "Link" | "Unique") {
                field.ty = parse_quote!(<#value as ::bad_econ_core::table::Column>::Host);
            }
        }
        storage
            .fields
            .iter_mut()
            .try_for_each(|field| self.column(&storage.ident, field))?;
        let fields = named_fields(&host, "an entity needs named fields")?;
        let names = fields
            .iter()
            .filter_map(|field| field.ident.as_ref())
            .collect::<Vec<_>>();
        let stores = names.iter().map(|name| match queues.get(*name) {
            Some(queue) => queue.store(name),
            None => {
                let setter = format_ident!("set_{name}");
                quote!(rows.#setter(index, self.#name);)
            }
        });
        let loads = names.iter().map(|name| match queues.get(*name) {
            Some(queue) => queue.load(),
            None => quote!(rows.#name(index)),
        });
        let name = &host.ident;
        if identified && let syn::Fields::Named(fields) = &mut storage.fields {
            fields
                .named
                .push(parse_quote!(#[identity] #[opening] pub stable_id: ::bad_econ_core::Ticks));
        }
        let decoders = storage.fields.iter().map(|field| {
            let name = field.ident.as_ref().expect("named entity field");
            let decoder = format_ident!("__project_{name}");
            let ty = value_type(&field.ty);
            let visibility = &field.vis;
            quote! {
                #[doc(hidden)]
                #visibility fn #decoder(words: &[u32], index: usize) -> <#ty as ::bad_econ_core::table::Column>::Host {
                    ::bad_econ_core::model::decode::<#ty>(words,index)
                }
            }
        });
        let decoders = decoders.collect::<Vec<_>>();
        self.changes.columns(&mut storage)?;
        self.keys.columns(&mut storage);
        self.graph.columns(&mut storage);
        self.layout.place(&mut storage);
        let table = table::entity(&storage, quote!(#host), percent)?;
        self.types.push(quote! {
            #table
            impl #name { #(#decoders)* }

            impl ::bad_econ_core::model::Entity for #name {
                #visibility
                fn store(self, rows: &mut Self::Mirror, index: usize) {
                    #(#stores)*
                }

                fn load(rows: &Self::Mirror, index: usize) -> Self {
                    Self { #(#names: #loads,)* }
                }
            }
        });
        self.queues.insert(name.clone(), queues);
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
            Item::Struct(mut value) if marked(&value.attrs, "value") => {
                for attr in &mut value.attrs {
                    if attr.path().is_ident("value") {
                        match &mut attr.meta {
                            syn::Meta::Path(path) => *path = parse_quote!(::bad_econ_core::value),
                            syn::Meta::List(list) => {
                                list.path = parse_quote!(::bad_econ_core::value)
                            }
                            other => Err(Error::new_spanned(
                                other,
                                "use #[value] on an intermediate record",
                            ))?,
                        }
                    }
                }
                self.types.push(quote!(#value));
            }
            Item::Struct(entity) => self.entity(entity)?,
            Item::Impl(block) if block.trait_.is_none() => {
                let owner = &block.self_ty;
                let entity = population::name(owner)?;
                let mut methods = block.items.into_iter().peekable();
                while let Some(item) = methods.next() {
                    let mut method = match item {
                        ImplItem::Fn(method) => Ok(method),
                        other => Err(Error::new_spanned(other, "expected a model method")),
                    }?;
                    let fusion = rule::Fusion::plan(&mut method, &mut methods);
                    let origin = method.sig.ident.clone();
                    for method in lifecycle::split(method) {
                        let stream = (method.sig.ident != origin).then_some(&origin);
                        let derived = self.graph.derived(&entity, &method.sig.ident);
                        let rule =
                            rule::Rule::compile(self, owner, method, derived, stream, &fusion)?;
                        if let lifecycle::Stage::Spawn(target) = rule.stage {
                            self.spawned.insert(target);
                        }
                        self.types.push(rule.definition);
                        self.steps.push(rule.step);
                    }
                }
            }
            Item::Enum(states) => self.types.push(quote!(#[::bad_econ_core::states] #states)),
            Item::Fn(function) => self
                .types
                .push(quote!(#[::bad_econ_core::calculation] #function)),
            Item::Use(import) => {
                self.imports.add(&import.tree);
                self.types.push(quote!(#import));
            }
            Item::Const(_) => self.types.push(quote!(#item)),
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
            use ::bad_econ_core::model::Scheduled;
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

pub(crate) fn system_summary(item: &syn::ItemFn) -> Result<syn::Expr> {
    ir::flow::system(item)
}

pub fn expand(arguments: TokenStream, item: TokenStream) -> Result<TokenStream> {
    match parse2::<Item>(item)? {
        Item::Fn(rule) => external::expand(arguments, rule),
        Item::Mod(module) => inline(arguments, module),
        other => Err(Error::new_spanned(other, "expected a model module or rule")),
    }
}

fn inline(arguments: TokenStream, module: ItemMod) -> Result<TokenStream> {
    let attrs = module.attrs;
    let visibility = module.vis;
    let name = module.ident;
    let mut model = Model::default();
    match module.content {
        Some((_, mut items)) if arguments.is_empty() => {
            events::expand(&mut items)?;
            optimizer::project(&mut items);
            query::infer(&mut items)?;
            model.changes = changes::Changes::collect(&mut items)?;
            model.keys = materialize::Keys::collect(&mut items)?;
            model.contributions = optimizer::Contributions::expand(&mut items);
            model.analysis_types = ir::flow::Types::of(&items);
            model.graph = optimizer::Graph::compile(&mut items, &mut model.layout)?;
            model.contributions.hide(&mut items);
            let (methods, declarations): (Vec<_>, Vec<_>) = items
                .iter()
                .cloned()
                .partition(|item| matches!(item, Item::Impl(_)));
            declarations
                .into_iter()
                .chain(methods)
                .try_for_each(|item| model.add(item))?;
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
                model.types.push(lifecycle::initializer(
                    target,
                    model.changes.initialize(name),
                )?);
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
