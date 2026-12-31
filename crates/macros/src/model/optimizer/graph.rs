use super::{Derivation, Optimizer, field, local, population, slice};
use crate::columns::{argument, type_name};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::{BTreeMap, BTreeSet};
use syn::{
    Expr, FnArg, Ident, ImplItem, ImplItemFn, Item, ItemImpl, Member, Pat, Result, Stmt,
    visit::{self, Visit},
};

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
    scalars: BTreeMap<Column, String>,
    links: BTreeMap<Column, Ident>,
}

impl Schema {
    fn collect(items: &[Item]) -> Self {
        let mut schema = Self::default();
        for item in items {
            if let Item::Struct(entity) = item {
                for field in &entity.fields {
                    if let Some(name) = &field.ident {
                        let column = Column::new(&entity.ident, name);
                        if let Some(target) = argument(&field.ty, "Ref")
                            && let Ok(target) = population::name(target)
                        {
                            schema.links.insert(column, target);
                        } else if matches!(
                            type_name(&field.ty).as_str(),
                            "u32" | "u64" | "i32" | "bool"
                        ) {
                            schema.scalars.insert(column, type_name(&field.ty));
                        }
                    }
                }
            }
        }
        schema
    }
}

struct GroupSum {
    value: Column,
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

fn member(expr: &Expr, row: &Ident) -> Option<Ident> {
    match expr {
        Expr::Field(f)
            if let Member::Named(name) = &f.member
                && matches!(&*f.base,Expr::Path(p) if p.path.is_ident(row)) =>
        {
            Some(name.clone())
        }
        Expr::Paren(paren) => member(&paren.expr, row),
        _ => None,
    }
}

pub(super) fn projection(call: &syn::ExprMethodCall) -> Option<Ident> {
    (call.args.len() == 1).then_some(())?;
    let Expr::Closure(closure) = call.args.first()? else {
        None?
    };
    (closure.inputs.len() == 1).then_some(())?;
    let Pat::Ident(binding) = closure.inputs.first()? else {
        None?
    };
    let body = match &*closure.body {
        Expr::Cast(cast) if call.method == "map" && type_name(&cast.ty) == "u64" => &cast.expr,
        body => body,
    };
    member(body, &binding.ident)
}

impl Inputs<'_> {
    fn add(&mut self, column: Column, route: Route) -> Option<()> {
        self.schema.scalars.contains_key(&column).then_some(())?;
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
        (call.method == "sum" && call.args.is_empty()).then_some(())?;
        let Expr::MethodCall(map) = &*call.receiver else {
            None?
        };
        (map.method == "map").then_some(())?;
        let value = projection(map)?;
        let Expr::MethodCall(next) = &*map.receiver else {
            None?
        };
        let mut predicate = None;
        let related = match &*next.receiver {
            Expr::MethodCall(related) if next.method == "filter" => {
                predicate = Some(projection(next)?);
                related
            }
            _ => next,
        };
        (related.method == "related").then_some(())?;
        let Expr::Path(pop) = &*related.receiver else {
            None?
        };
        let source = self.slices.get(pop.path.get_ident()?)?.clone();
        let link = Column::new(&source, &projection(related)?);
        (self.schema.links.get(&link) == Some(self.owner)).then_some(())?;
        let value = Column::new(&source, &value);
        let predicate = predicate.map(|field| Column::new(&source, &field));
        for field in std::iter::once(&value).chain(predicate.iter()) {
            self.add(field.clone(), Route::Group(link.clone()))?;
        }
        let result = call.turbofish.as_ref().and_then(|args| args.args.first());
        let wide = matches!(result, Some(syn::GenericArgument::Type(ty)) if type_name(ty) == "u64");
        let unsigned = matches!(
            self.schema.scalars.get(&value)?.as_str(),
            "u32" | "u64" | "bool"
        );
        if wide && unsigned && predicate.as_ref() != Some(&value) {
            self.sum = Some(GroupSum {
                value,
                link,
                predicate,
            });
        }
        Some(())
    }

    fn read(&mut self, expr: &Expr) -> Option<()> {
        match expr {
            Expr::Lit(_) => Some(()),
            Expr::Path(p) if !self.slices.contains_key(p.path.get_ident()?) => Some(()),
            Expr::Paren(p) => self.read(&p.expr),
            Expr::Cast(c) => self.read(&c.expr),
            Expr::Unary(u) => self.read(&u.expr),
            Expr::Binary(b) => {
                self.read(&b.left)?;
                self.read(&b.right)
            }
            Expr::Field(f) if let Member::Named(name) = &f.member => {
                let mut path = Vec::new();
                let table = self.linked(&f.base, &mut path)?;
                match path.is_empty() {
                    true => Some(()),
                    false => self.add(Column::new(&table, name), Route::Linked(path)),
                }
            }
            Expr::MethodCall(call) => self.group(call),
            _ => None,
        }
    }

    fn direct_sum(&mut self, method: &ImplItemFn) -> Option<GroupSum> {
        let (assignment, locals) = method.block.stmts.split_last()?;
        let Stmt::Expr(Expr::Assign(assign), _) = assignment else {
            None?
        };
        let source = match locals {
            [] => &*assign.right,
            [binding @ Stmt::Local(name)]
                if let Pat::Ident(local_name) = &name.pat
                    && matches!(&*assign.right, Expr::Path(p) if p.path.is_ident(&local_name.ident)) =>
            {
                &local(binding)?.expr
            }
            _ => None?,
        };
        let target = Column::new(self.owner, field(&assign.left)?);
        (self.schema.scalars.get(&target)? == "u64"
            && matches!(source, Expr::MethodCall(call) if call.method == "sum"))
        .then_some(())?;
        self.sum.take()
    }

    fn infer(&mut self, method: &ImplItemFn, graph: &Derivation) -> Option<()> {
        for arg in method.sig.inputs.iter().skip(1) {
            let FnArg::Typed(input) = arg else { None? };
            let Pat::Ident(binding) = &*input.pat else {
                None?
            };
            self.slices
                .insert(binding.ident.clone(), population::name(slice(arg)?).ok()?);
        }
        if !self.slices.is_empty() {
            for statement in &method.block.stmts {
                let value = match statement {
                    Stmt::Expr(Expr::Assign(assign), _) => &assign.right,
                    _ => &local(statement)?.expr,
                };
                self.read(value)?;
            }
        }
        for field in &graph.inputs {
            let column = Column::new(self.owner, field);
            let structural = self
                .routes
                .values()
                .any(|route| matches!(route,Route::Linked(path) if path.contains(&column)));
            if !structural {
                self.add(column, Route::Local)?;
            }
        }
        (!self.routes.is_empty() && self.routes.len() <= 4).then_some(())
    }
}

struct Writes<'a> {
    table: &'a Ident,
    conditional: usize,
    sparse: &'a mut BTreeSet<Column>,
}

impl<'ast> Visit<'ast> for Writes<'_> {
    fn visit_expr(&mut self, expr: &'ast Expr) {
        let branch = usize::from(matches!(expr, Expr::If(_) | Expr::Match(_)));
        self.conditional += branch;
        let lhs = match expr {
            Expr::Assign(assign) => Some(&assign.left),
            Expr::Binary(b) if super::super::query::assignment(&b.op) => Some(&b.left),
            _ => None,
        };
        if self.conditional > 0
            && let Some(name) = lhs.and_then(|lhs| field(lhs))
        {
            self.sparse.insert(Column::new(self.table, name));
        }
        visit::visit_expr(self, expr);
        self.conditional -= branch;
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
    pub fn compile(items: &mut [Item]) -> Result<Self> {
        let mut schema = Schema::collect(items);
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
        let mut optimizers = blocks
            .iter()
            .map(|(owner, block)| (owner.clone(), Optimizer::new(block, &settings)))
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
                    }
                }
                optimizer.partition(block);
                graph.shared.isolate(&owner, block, optimizer);
                graph.shared.plan(&owner, block, optimizer);
                schema.scalars.extend(
                    graph
                        .shared
                        .fields(&owner)
                        .map(|(name, ty)| (Column::new(&owner, name), type_name(ty))),
                );
                for member in &mut block.items {
                    if let ImplItem::Fn(method) = member {
                        if method.attrs.iter().all(|attr| attr.path().is_ident("doc")) {
                            Writes {
                                table: &owner,
                                conditional: 0,
                                sparse: &mut graph.sparse,
                            }
                            .visit_block(&method.block);
                        }
                        super::scalar::optimize(optimizer, &method.sig, &mut method.block);
                        if let Some(summary) = optimizer.plan(method, &block.self_ty) {
                            let mut inputs = Inputs {
                                schema: &schema,
                                owner: &owner,
                                slices: BTreeMap::new(),
                                routes: BTreeMap::new(),
                                sum: None,
                            };
                            let routes = match inputs.infer(method, &summary) {
                                Some(()) => std::mem::take(&mut inputs.routes),
                                None => BTreeMap::new(),
                            };
                            let name = &method.sig.ident;
                            let watcher = format_ident!("{}_{name}", crate::table::snake(&owner));
                            graph.nodes.entry(owner.clone()).or_default().insert(
                                name.clone(),
                                Node {
                                    summary,
                                    sum: inputs.direct_sum(method),
                                    inputs: routes,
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

    pub fn total(&self, owner: &Ident, method: &Ident) -> Option<&Ident> {
        let node = self.node(owner, method)?;
        (!node.inputs.is_empty()).then_some(())?;
        node.sum.as_ref()?;
        node.summary.outputs.first()
    }

    pub fn filter(&self, owner: &Ident, method: &Ident, name: &Ident) -> Option<TokenStream> {
        let node = self.node(owner, method)?;
        (!node.inputs.is_empty()).then_some(())?;
        let watcher = quote!(::std::any::type_name::<#name>());
        let changes = quote!(::bad_econ_core::filter::Changes);
        let plan = match &node.sum {
            Some(sum) => {
                let value = sum.value.id();
                let owner_link = sum.link.id();
                let predicate = match &sum.predicate {
                    Some(column) => {
                        let column = column.id();
                        quote!(Some(#column))
                    }
                    None => quote!(None),
                };
                let output = Column::new(owner, node.summary.outputs.first()?).id();
                quote!(#changes::sum(#watcher, #value, #owner_link, #predicate, #output))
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
