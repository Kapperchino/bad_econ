mod contributions;
mod relationships;
use super::{Derivation, Derived, Functions, Optimizer, Scalar, population, slice};
use crate::{
    columns::argument,
    model::ir::{Aggregate, Call, Op, Value, member},
};
pub(in crate::model) use contributions::Contributions;
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::{BTreeMap, BTreeSet};
use syn::{Expr, FnArg, Ident, ImplItem, Item, ItemImpl, Member, Pat, Result};

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Column {
    table: Ident,
    name: Ident,
}

impl Column {
    fn new(table: &Ident, name: &Ident) -> Self {
        Self {
            table: table.clone(),
            name: name.clone(),
        }
    }

    fn id(&self) -> TokenStream {
        let Self { table, name } = self;
        quote!(::bad_econ_core::table::ColumnId {
            table: <#table as ::bad_econ_core::table::TableName>::NAME,
            name: stringify!(#name),
        })
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Route {
    Local,
    Linked(Vec<Column>),
    Group(Column),
}

impl Route {
    fn tokens(&self, input: &Column) -> TokenStream {
        let from = input.id();
        let path = quote!(::bad_econ_core::filter::Dependency);
        match self {
            Self::Local => quote!(#path::through(#from, vec![])),
            Self::Linked(hops) => {
                let links = hops.iter().rev().map(Column::id);
                quote!(#path::through(#from, vec![#(#links),*]))
            }
            Self::Group(link) => {
                let link = link.id();
                quote!(#path::aggregate(#from, #link))
            }
        }
    }
}

#[derive(Default)]
struct Schema {
    types: BTreeMap<Ident, BTreeMap<Ident, Scalar>>,
    links: BTreeMap<Column, Ident>,
}

impl Schema {
    fn scalar(&self, column: &Column) -> Option<Scalar> {
        self.types
            .get(&column.table)?
            .get(&column.name)
            .copied()
            .filter(|ty| *ty != Scalar::Unknown)
    }

    fn collect(items: &[Item]) -> Self {
        let mut schema = Self::default();
        for item in items {
            if let Item::Struct(entity) = item {
                for field in &entity.fields {
                    if let Some(name) = &field.ident {
                        let column = Column::new(&entity.ident, name);
                        schema
                            .types
                            .entry(entity.ident.clone())
                            .or_default()
                            .insert(name.clone(), Scalar::declared(&field.ty));
                        if let Some(target) = argument(&field.ty, "Ref")
                            && let Ok(target) = population::name(target)
                        {
                            schema.links.insert(column, target);
                        }
                    }
                }
            }
        }
        schema
    }
}

pub(in crate::model) enum Total<'a> {
    Sum(&'a Ident),
    Count(&'a Ident),
}

struct GroupSum {
    value: Option<Column>,
    link: Column,
    predicate: Option<Column>,
}

struct Inputs<'a> {
    schema: &'a Schema,
    owner: &'a Ident,
    slices: BTreeMap<Ident, Ident>,
    routes: BTreeMap<Column, Route>,
    sum: Option<GroupSum>,
}

impl Inputs<'_> {
    fn add(&mut self, column: Column, route: Route) -> Option<()> {
        self.schema.scalar(&column)?;
        self.routes
            .get(&column)
            .is_none_or(|prior| prior == &route)
            .then_some(())?;
        self.routes.insert(column, route);
        Some(())
    }

    fn linked(&self, expr: &Expr, path: &mut Vec<Column>) -> Option<Ident> {
        match expr {
            Expr::Path(p) if p.path.is_ident("self") => Some(self.owner.clone()),
            Expr::Index(index) => {
                let Expr::Path(pop) = &*index.expr else { None? };
                let table = self.slices.get(pop.path.get_ident()?)?;
                let Expr::MethodCall(call) = &*index.index else {
                    None?
                };
                (call.method == "row" && call.args.is_empty()).then_some(())?;
                let Expr::Field(link) = &*call.receiver else {
                    None?
                };
                let Member::Named(name) = &link.member else {
                    None?
                };
                let parent = self.linked(&link.base, path)?;
                let column = Column::new(&parent, name);
                (self.schema.links.get(&column) == Some(table)).then_some(())?;
                path.push(column);
                Some(table.clone())
            }
            _ => None,
        }
    }

    fn group(&mut self, call: &syn::ExprMethodCall) -> Option<()> {
        let aggregate = Aggregate::of(call)?;
        let source = self.slices.get(&aggregate.list)?;
        let link = Column::new(source, &aggregate.link);
        (self.schema.links.get(&link) == Some(self.owner)).then_some(())?;
        let value = aggregate
            .value
            .as_ref()
            .map(|field| Column::new(source, field));
        let predicate = aggregate
            .predicate
            .as_ref()
            .map(|field| Column::new(source, field));
        for field in value.iter().chain(predicate.iter()) {
            self.add(field.clone(), Route::Group(link.clone()))?;
        }
        if aggregate.incremental()
            && value.as_ref().is_none_or(|column| {
                matches!(
                    self.schema.scalar(column),
                    Some(Scalar::Integer(_) | Scalar::Bool)
                )
            })
            && predicate
                .as_ref()
                .is_none_or(|column| self.schema.scalar(column) == Some(Scalar::Bool))
        {
            self.sum = Some(GroupSum {
                value,
                link,
                predicate,
            });
        }
        Some(())
    }

    fn read(&mut self, value: &Value<'_>) -> Option<()> {
        match value.op {
            Op::Literal | Op::Load(_) => Some(()),
            Op::Helper(_) => value
                .inputs
                .iter()
                .skip(1)
                .try_for_each(|arg| self.read(arg)),
            Op::Name(id) if !self.slices.contains_key(id) => Some(()),
            Op::Branch | Op::Block => {
                let mut grouped = false;
                value.walk(&mut |part| grouped |= matches!(part.op, Op::Call(Call::Iterator)));
                (!grouped).then_some(())?;
                value.inputs.iter().try_for_each(|input| self.read(input))
            }
            Op::Group | Op::Cast | Op::Unary | Op::Binary(_) => {
                value.inputs.iter().try_for_each(|input| self.read(input))
            }
            Op::Project
                if let Expr::Field(f) = value.source
                    && let Member::Named(name) = &f.member =>
            {
                let mut path = Vec::new();
                let table = self.linked(&f.base, &mut path)?;
                for (slot, link) in path.iter().enumerate() {
                    let route = match slot {
                        0 => Route::Local,
                        _ => Route::Linked(path[..slot].to_vec()),
                    };
                    self.routes
                        .get(link)
                        .is_none_or(|known| *known == route)
                        .then_some(())?;
                    self.routes.insert(link.clone(), route);
                }
                self.add(Column::new(&table, name), Route::Linked(path))
            }
            Op::Call(Call::Iterator) if let Expr::MethodCall(call) = value.source => {
                self.group(call)
            }
            _ => None,
        }
    }

    fn direct_sum(&mut self, derived: &Derived<'_>) -> Option<GroupSum> {
        let output = derived.program.output()?;
        let target = Column::new(self.owner, output.field);
        let Expr::MethodCall(call) = output.expression else {
            None?
        };
        let sum = self.sum.take()?;
        let ty = self.schema.scalar(&target)?;
        match &sum.value {
            Some(_) if call.method == "sum" && ty.wide() => (),
            None if call.method == "count" && matches!(ty, Scalar::Integer(_)) && !ty.wide() => (),
            _ => None?,
        }
        self.routes
            .insert(sum.link.clone(), Route::Group(sum.link.clone()));
        Some(sum)
    }

    fn infer(&mut self, derived: &Derived<'_>) -> Option<()> {
        for arg in derived.signature.inputs.iter().skip(1) {
            let FnArg::Typed(input) = arg else { None? };
            let Pat::Ident(binding) = &*input.pat else {
                None?
            };
            self.slices
                .insert(binding.ident.clone(), population::name(slice(arg)?).ok()?);
        }
        if !self.slices.is_empty() {
            for step in &derived.program.steps {
                self.read(step.value.as_ref()?)?;
            }
        }
        for field in &derived.summary.inputs {
            let column = Column::new(self.owner, field);
            let structural = self
                .routes
                .values()
                .any(|route| matches!(route,Route::Linked(path) if path.contains(&column)));
            if !structural {
                self.add(column, Route::Local)?;
            }
        }
        (!self.routes.is_empty() || self.sum.is_some()).then_some(())
    }
}

struct Node {
    summary: Derivation,
    sum: Option<GroupSum>,
    inputs: BTreeMap<Column, Route>,
    watcher: Ident,
}

#[derive(Default)]
pub(in crate::model) struct Graph {
    nodes: BTreeMap<Ident, BTreeMap<Ident, Node>>,
    shared: super::shared::Shared,
    sparse: BTreeSet<Column>,
}

impl Graph {
    pub fn compile(items: &mut [Item], layout: &mut super::Layout) -> Result<Self> {
        let mut schema = Schema::collect(items);
        for owner in schema.types.keys() {
            layout.usage(owner);
        }
        let mut blocks = BTreeMap::<Ident, ItemImpl>::new();
        for item in items.iter() {
            if let Item::Impl(block) = item {
                let owner = population::name(&block.self_ty)?;
                blocks
                    .entry(owner)
                    .and_modify(|all| all.items.extend(block.items.clone()))
                    .or_insert_with(|| block.clone());
            }
        }
        let settings = items
            .iter()
            .filter_map(|item| match item {
                Item::Struct(item) if crate::syntax::marked(&item.attrs, "settings") => {
                    Some(item.ident.clone())
                }
                _ => None,
            })
            .collect();
        let functions = Functions::collect(items);
        let mut optimizers = blocks
            .iter()
            .map(|(owner, block)| {
                (
                    owner.clone(),
                    Optimizer::new(
                        block,
                        &settings,
                        schema.types.get(owner).cloned().unwrap_or_default(),
                        &functions,
                    ),
                )
            })
            .collect::<BTreeMap<_, _>>();
        let mut graph = Self::default();
        for item in items {
            if let Item::Impl(block) = item {
                let owner = population::name(&block.self_ty)?;
                let optimizer = optimizers.get_mut(&owner).expect("model owner");
                block.items.retain(
                    |item| !matches!(item,ImplItem::Fn(method) if optimizer.helper(method)),
                );
                for item in &mut block.items {
                    if let ImplItem::Fn(method) = item {
                        optimizer.expand(method)?;
                        optimizer.partial_stores(method);
                        relationships::infer(&schema, &owner, method);
                    }
                }
                optimizer.partition(block);
                graph.shared.isolate(&owner, block, optimizer);
                graph.shared.plan(&owner, block, optimizer);
                schema.types.entry(owner.clone()).or_default().extend(
                    graph
                        .shared
                        .fields(&owner)
                        .map(|(name, ty)| (name.clone(), Scalar::declared(ty))),
                );
                for member in &mut block.items {
                    if let ImplItem::Fn(method) = member {
                        let sparse = layout.usage(&owner).record(method, &optimizer.symbols);
                        if method.attrs.iter().all(|attr| attr.path().is_ident("doc")) {
                            graph
                                .sparse
                                .extend(sparse.iter().map(|name| Column::new(&owner, name)));
                        }
                        super::scalar::optimize(optimizer, &method.sig, &mut method.block);
                        if let Some(derived) = optimizer.plan(method, &block.self_ty) {
                            let mut inputs = Inputs {
                                schema: &schema,
                                owner: &owner,
                                slices: BTreeMap::new(),
                                routes: BTreeMap::new(),
                                sum: None,
                            };
                            let sum = match inputs.infer(&derived) {
                                Some(()) => inputs.direct_sum(&derived),
                                None => {
                                    inputs.routes.clear();
                                    None
                                }
                            };
                            let name = &derived.signature.ident;
                            let watcher = format_ident!("{}_{name}", crate::table::snake(&owner));
                            graph.nodes.entry(owner.clone()).or_default().insert(
                                name.clone(),
                                Node {
                                    summary: derived.summary,
                                    sum,
                                    inputs: inputs.routes,
                                    watcher,
                                },
                            );
                        }
                    }
                }
                optimizer.available.clear();
            }
        }
        graph.propagate();
        Ok(graph)
    }

    pub fn columns(&self, storage: &mut syn::ItemStruct) {
        if let syn::Fields::Named(fields) = &mut storage.fields {
            for (name, ty) in self.shared.fields(&storage.ident) {
                fields
                    .named
                    .push(syn::parse_quote!(#[opening] pub #name: #ty));
            }
        }
    }

    fn propagate(&mut self) {
        let mut count = 0;
        while count < self.sparse.len() {
            count = self.sparse.len();
            for (owner, nodes) in &self.nodes {
                for node in nodes.values() {
                    if node
                        .inputs
                        .keys()
                        .any(|column| self.sparse.contains(column))
                    {
                        self.sparse.extend(
                            node.summary
                                .outputs
                                .iter()
                                .map(|field| Column::new(owner, field)),
                        );
                    }
                }
            }
        }
        for node in self.nodes.values_mut().flat_map(|nodes| nodes.values_mut()) {
            if !node
                .inputs
                .keys()
                .any(|column| self.sparse.contains(column))
            {
                node.inputs.clear();
            }
        }
    }

    fn node(&self, owner: &Ident, method: &Ident) -> Option<&Node> {
        self.nodes.get(owner)?.get(method)
    }

    pub fn derived(&self, owner: &Ident, method: &Ident) -> Option<TokenStream> {
        let summary = &self.node(owner, method)?.summary;
        let fields = summary
            .inputs
            .union(&summary.outputs)
            .map(|name| Column::new(owner, name).id());
        Some(quote!(vec![#(#fields),*]))
    }

    pub fn watchers(
        &self,
        owner: &Ident,
        field: &Ident,
    ) -> impl Iterator<Item = population::Input> {
        let column = Column::new(owner, field);
        self.nodes
            .values()
            .flat_map(|nodes| nodes.values())
            .filter(move |node| node.inputs.contains_key(&column))
            .map(|node| population::Input::Journal {
                column: field.clone(),
                watcher: node.watcher.clone(),
            })
    }

    pub fn total(&self, owner: &Ident, method: &Ident) -> Option<Total<'_>> {
        let node = self.node(owner, method)?;
        (!node.inputs.is_empty()).then_some(())?;
        let sum = node.sum.as_ref()?;
        let output = node.summary.outputs.first()?;
        Some(match sum.value {
            Some(_) => Total::Sum(output),
            None => Total::Count(output),
        })
    }

    pub fn filter(&self, owner: &Ident, method: &Ident, name: &Ident) -> Option<TokenStream> {
        let node = self.node(owner, method)?;
        (!node.inputs.is_empty()).then_some(())?;
        let watcher = quote!(::std::any::type_name::<#name>());
        let changes = quote!(::bad_econ_core::filter::Changes);
        let plan = match &node.sum {
            Some(sum) => {
                let owner_link = sum.link.id();
                let predicate = match &sum.predicate {
                    Some(column) => {
                        let column = column.id();
                        quote!(Some(#column))
                    }
                    None => quote!(None),
                };
                let output = Column::new(owner, node.summary.outputs.first()?).id();
                match &sum.value {
                    Some(column) => {
                        let value = column.id();
                        quote!(#changes::sum(#watcher, #value, #owner_link, #predicate, #output))
                    }
                    None => quote!(#changes::count(#watcher, #owner_link, #predicate, #output)),
                }
            }
            None => {
                let paths = node.inputs.iter().map(|(input, route)| route.tokens(input));
                let outputs = node
                    .summary
                    .outputs
                    .iter()
                    .map(|field| Column::new(owner, field).id());
                quote!(#changes::derived(
                    #watcher, <#owner as ::bad_econ_core::table::TableName>::NAME,
                    vec![#(#paths),*], vec![#(#outputs),*]
                ))
            }
        };
        Some(quote!(#[model_changes(#plan)]))
    }
}
