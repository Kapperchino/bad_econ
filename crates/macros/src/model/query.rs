mod accumulate;
use super::ir::{Adapter, Query, Relation, chain};
mod cost;
mod delegate;
mod helpers;
mod lazy;
pub(super) use helpers::{helpers, infer, methods};
mod ordered;
mod packing;
mod position;
mod ranking;
mod reduction;
mod scan;
mod stages;
mod storage;
mod targets;
pub(super) use targets::Imports;

pub(super) use super::ir::Reads;
use super::ir::assignment;
use super::ir::{Delegation, Execution, Plan, Sequence, Step};
use super::{
    Model,
    population::{Input, Population},
};
use crate::columns::type_name;
use chain::{Chain, Reduction, Source, Storage, Traversal};
use delegate::Delegate;
pub(super) use delegate::infer_workflow;
use quote::quote;
use reduction::Fold;
use scan::Scan;
use std::collections::BTreeSet;
use syn::{Block, Expr, FnArg, Ident, Pat, Result, Stmt, parse_quote, parse2, visit_mut::VisitMut};

pub(super) fn edge(expr: &Expr) -> Result<Expr> {
    let value = chain::closure(expr, Storage::Population, &["__query_entry"])?;
    Reads::accepts(&value)
        .then_some(value)
        .ok_or_else(|| syn::Error::new_spanned(expr, "edge calculations must be read-only"))
}

struct Sources<'a> {
    model: &'a Model,
    owner: &'a Ident,
    populations: &'a [Population],
    lists: BTreeSet<Ident>,
    spaces: storage::StoragePlan,
    sparse: BTreeSet<Ident>,
}

impl Sources<'_> {
    fn collections(&mut self, block: &Block) {
        for stmt in &block.stmts {
            if let Stmt::Local(local) = stmt
                && let Pat::Ident(binding) = &local.pat
                && let Some(init) = &local.init
                && matches!(&*init.expr,Expr::MethodCall(call) if call.method == "collect")
            {
                self.lists.insert(binding.ident.clone());
            }
        }
    }

    fn list(&mut self, name: &Ident, ty: &syn::Type) {
        self.lists.insert(name.clone());
        if type_name(ty) == "Listed" {
            self.sparse.insert(name.clone());
        }
    }

    fn population(&self, name: &Ident) -> Option<&Population> {
        self.populations
            .iter()
            .find(|population| population.named(name))
    }

    fn storage(&self, name: &Ident) -> Option<Storage> {
        match self.population(name) {
            Some(_) => Some(Storage::Population),
            None => self.lists.contains(name).then_some(Storage::Records),
        }
    }

    fn indexed(&self, mut chain: Chain) -> Chain {
        if let Source::Rows(list) = &chain.source
            && let Some(population) = self.population(list)
            && let Some(links) = self.model.links.get(population.entity())
            && let Some(Expr::MethodCall(key)) = chain.filters.first().and_then(Relation::key)
            && key.args.is_empty()
            && key.turbofish.is_none()
            && matches!(&*key.receiver, Expr::Path(path) if path.path.is_ident("__query_entry"))
            && links.get(&key.method) == Some(self.owner)
        {
            chain.source = Source::Related {
                list: list.clone(),
                column: key.method.clone(),
            };
            chain.filters.remove(0);
        }
        chain
    }

    fn read(&self, source: &Source, inputs: &mut BTreeSet<Input>, name: &str) -> Read {
        match source {
            Source::Full {
                left,
                right,
                first,
                second,
            } => {
                let a = self.population(left).expect("left population");
                let b = self.population(right).expect("right population");
                let first_rows = a.reader(inputs);
                let second_rows = b.reader(inputs);
                let pairs = Second::Matching {
                    kind: chain::JoinKind::Left,
                    order: sorted(b, second, None, inputs),
                    reader: second_rows.clone(),
                    key: Box::new(parse_quote!(#first_rows.indexed(__query_index).#first())),
                    column: second.clone(),
                };
                let missing = Second::Matching {
                    kind: chain::JoinKind::Anti,
                    order: sorted(a, first, None, inputs),
                    reader: first_rows.clone(),
                    key: Box::new(
                        parse_quote!(#second_rows.indexed(__query_other_index).#second()),
                    ),
                    column: first.clone(),
                };
                inputs.insert(Input::QueryFaults);
                Read {
                    setup: quote!(let __both = ::bad_econ_core::model::query::length(#first_rows.count(), #second_rows.count(), &mut __query_faults);),
                    count: parse_quote!(__both),
                    index: parse_quote!(__query_pos),
                    element: parse_quote!(__query_pos),
                    present: Vec::new(),
                    other: Second::Full(first_rows, Box::new(pairs), Box::new(missing)),
                }
            }
            Source::Concat { left, right } => {
                let a = self.read(left, inputs, &format!("{name}_a"));
                let b = self.read(right, inputs, &format!("{name}_b"));
                let first = &a.count;
                let last = &b.count;
                let mut setup = a.setup.clone();
                setup.extend(b.setup.clone());
                let bound = quote::format_ident!("__{name}_both");
                setup.extend(quote!(let #bound = ::bad_econ_core::model::query::length(#first, #last, &mut __query_faults);));
                inputs.insert(Input::QueryFaults);
                Read {
                    setup,
                    count: parse_quote!(#bound),
                    index: parse_quote!(__query_pos),
                    element: parse_quote!(__query_pos),
                    present: Vec::new(),
                    other: Second::Concat(Box::new(a), Box::new(b)),
                }
            }
            Source::Flat {
                outer,
                prefix,
                left,
                inner,
                adapters,
            } => {
                let mut primary = self.read(left, inputs, "left");
                let child = self.read(inner, inputs, &outer.to_string());
                primary.other = Second::Flat {
                    child: Box::new(child),
                    outer: outer.clone(),
                    prefix: prefix.clone(),
                    adapters: adapters.clone(),
                };
                primary
            }
            Source::Rows(list) => match self.population(list) {
                Some(population) => {
                    let reader = population.reader(inputs);
                    Read {
                        other: Second::None,
                        present: Vec::new(),
                        setup: quote!(),
                        count: parse_quote!(#reader.count()),
                        index: parse_quote!(__query_pos),
                        element: parse_quote!(#reader.indexed(__query_index)),
                    }
                }
                None => Read {
                    other: Second::None,
                    present: self
                        .sparse
                        .contains(list)
                        .then(|| parse_quote!(#list.holds(__query_index)))
                        .into_iter()
                        .collect(),
                    setup: quote!(),
                    count: match self.sparse.contains(list) {
                        true => parse_quote!(#list.capacity()),
                        false => parse_quote!(#list.count()),
                    },
                    index: parse_quote!(__query_pos),
                    element: parse_quote!(#list.at(__query_index)),
                },
            },
            Source::Sorted { list, column, tie } => {
                let population = self.population(list).expect("sorted population");
                let reader = population.reader(inputs);
                let order = sorted(population, column, tie.clone(), inputs);
                Read {
                    other: Second::None,
                    present: Vec::new(),
                    setup: quote!(),
                    count: parse_quote!(#order.count()),
                    index: parse_quote!(#order.position(__query_pos)),
                    element: parse_quote!(#reader.indexed(__query_index)),
                }
            }
            Source::Expand { left, first, past } => {
                let mut primary = self.read(left, inputs, "left");
                primary.other = Second::Expand {
                    first: first.clone(),
                    past: past.clone(),
                };
                primary
            }
            Source::Matching {
                kind,
                left,
                right,
                key,
                column,
            } => {
                let mut primary = self.read(left, inputs, "left");
                let population = self.population(right).expect("join target");
                primary.other = Second::Matching {
                    kind: *kind,
                    order: sorted(population, column, None, inputs),
                    reader: population.reader(inputs),
                    key: key.clone(),
                    column: column.clone(),
                };
                primary
            }
            Source::Related { list, column } => {
                let population = self
                    .population(list)
                    .expect("index belongs to a model population");
                let reader = population.reader(inputs);
                let partition = Input::Partition {
                    entity: population.entity().clone(),
                    column: column.clone(),
                };
                let binding = partition.binding();
                inputs.insert(partition);
                Read {
                    other: Second::None,
                    present: Vec::new(),
                    setup: quote!(let __owner = __entity.id().row();),
                    count: parse_quote!(#binding.count(__owner)),
                    index: parse_quote!(#binding.nth(__owner, __query_pos).row()),
                    element: parse_quote!(#reader.indexed(__query_index)),
                }
            }
            Source::Range { first, past } => {
                let start = quote::format_ident!("__{}_start", name);
                let end = quote::format_ident!("__{}_end", name);
                Read {
                    other: Second::None,
                    present: Vec::new(),
                    setup: quote! {
                        let #start: u32 = #first;
                        let #end: u32 = #past;
                    },
                    count: parse_quote!(#end - min(#start, #end)),
                    index: parse_quote!(__query_pos),
                    element: parse_quote!(#start + __query_index),
                }
            }
            Source::Join { left, right, link } => {
                let mut primary = self.read(left, inputs, "left");
                let target = self
                    .population(right)
                    .expect("join target is an entity slice");
                let reader = target.reader(inputs);
                primary.other = Second::One(quote! {
                    let __query_other = #reader.joined(#link);
                    let __query_other_index = __query_other.id().row();
                });
                primary
            }
            Source::Zip { left, right } => {
                let mut primary = self.read(left, inputs, "left");
                let mut second = self.read(right, inputs, "right");
                primary.setup.extend(second.setup);
                let a = &primary.count;
                let b = second.count;
                primary.count = parse_quote!(min(#a,#b));
                let index = second.index;
                for condition in &mut second.present {
                    Index(&index).visit_expr_mut(condition);
                }
                primary.present.extend(second.present);
                let mut element = second.element;
                Index(&parse_quote!(__query_other_index)).visit_expr_mut(&mut element);
                primary.other = Second::One(quote! {
                    let __query_other_index = #index;
                    let __query_other = #element;
                });
                primary
            }
        }
    }
}

struct Index<'a>(&'a Expr);

impl VisitMut for Index<'_> {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match expr {
            Expr::Path(p) if p.path.is_ident("__query_index") => *expr = self.0.clone(),
            _ => syn::visit_mut::visit_expr_mut(self, expr),
        }
    }
}

fn sorted(
    population: &Population,
    column: &Ident,
    tie: Option<Ident>,
    inputs: &mut BTreeSet<Input>,
) -> Ident {
    let input = Input::Sorted {
        tie,
        entity: population.entity().clone(),
        column: column.clone(),
    };
    let order = input.binding();
    inputs.insert(input);
    order
}

enum Second {
    Full(Ident, Box<Second>, Box<Second>),
    Concat(Box<Read>, Box<Read>),
    Flat {
        outer: Ident,
        child: Box<Read>,
        prefix: Vec<Adapter>,
        adapters: Vec<Adapter>,
    },
    None,
    One(proc_macro2::TokenStream),
    Expand {
        first: Box<Expr>,
        past: Box<Expr>,
    },
    Matching {
        kind: chain::JoinKind,
        reader: Ident,
        order: Ident,
        key: Box<Expr>,
        column: Ident,
    },
}

impl Second {
    fn visit(
        &self,
        traversal: &Traversal<'_>,
        update: &proc_macro2::TokenStream,
        resume: Option<&Ident>,
    ) -> proc_macro2::TokenStream {
        let active = match traversal {
            Traversal::Pull | Traversal::PullFold => quote!(__pull),
            _ => quote!(true),
        };
        let restore = resume.map(|cursor| quote!(__low = max(__low, #cursor);));
        let save = resume.map(|cursor| quote!(#cursor = select(__pull, 0u32, __low);));
        match self {
            Self::Full(rows, pairs, missing) => {
                let pair = pairs.visit(traversal, &quote! {
                    let __query_entry = ::bad_econ_core::model::query::Match {index: __query_index, key: __key};
                    #update
                }, resume);
                let extra = missing.visit(traversal, &quote! {
                    let __query_entry = ::bad_econ_core::model::query::Match {index: u32::MAX, key: __key};
                    let __query_other = ::bad_econ_core::model::query::Match {index: __query_other_index, key: __key};
                    #update
                }, None);
                quote! {
                    if __query_pos < #rows.count() {
                        #pair
                    } else {
                        let __query_other_index = __query_pos - #rows.count();
                        #extra
                    }
                }
            }
            Self::Concat(a, b) => {
                let first = a.count.clone();
                let left = a.bind(traversal, update, None);
                let right = b.bind(traversal, update, None);
                quote! {
                    if __query_pos < #first { #left } else {
                        let __query_pos = __query_pos - (#first);
                        #right
                    }
                }
            }
            Self::Flat {
                child,
                outer,
                prefix,
                adapters,
            } => {
                let setup = &child.setup;
                let count = &child.count;
                let step = adapters
                    .iter()
                    .enumerate()
                    .rev()
                    .fold(update.clone(), |body, (i, adapter)| {
                        lazy::wrap(adapter, i, None, &mut quote!(), body)
                    });
                let index = quote::format_ident!("{outer}_index");
                let inner = resume
                    .filter(|_| matches!(child.other, Self::Flat { .. }))
                    .map(|id| quote::format_ident!("{id}_inner"));
                let body = child.bind(traversal, &step, inner.as_ref());
                let advance = match &inner {
                    Some(id) => quote!(if #id == 0 { __low += 1; }),
                    None => quote!(__low += 1;),
                };
                let restore = resume.map(|cursor| quote!(__low = max(#cursor, 1u32) - 1u32;));
                let save =
                    resume.map(|cursor| quote!(#cursor = select(__pull, 0u32, __low + 1u32);));
                let loop_body = quote! {
                    let #index = __query_index;
                    let #outer = __query_entry;
                    #setup
                    let mut __low = 0u32;
                    let __length = #count;
                    #restore
                    while #active && __low < __length {
                        let __query_pos = __low;
                        #body
                        #advance
                    }
                    #save
                };
                prefix
                    .iter()
                    .enumerate()
                    .rev()
                    .fold(loop_body, |body, (i, adapter)| {
                        lazy::wrap(adapter, i, None, &mut quote!(), body)
                    })
            }
            Self::None => update.clone(),
            Self::One(binding) => quote!(#binding #update),
            Self::Expand { first, past } => quote! {
                let mut __low = 0u32; __low += #first;
                let __length: u32 = #past;
                #restore
                while #active && __low < __length {
                    let __query_entry = __low;
                    #update
                    __low += 1;
                }
                #save
            },
            Self::Matching {
                kind,
                reader,
                order,
                key,
                column,
            } => {
                let consume = match kind {
                    chain::JoinKind::Left => {
                        let unmatched = resume.map(|c| quote!(#c == 0)).unwrap_or(quote!(true));
                        let end = resume.map(|c| quote!(#c = 0u32;));
                        quote! {
                            let mut __matched = false;
                            if __low < __length {
                                __matched = #reader.indexed(#order.position(__low)).#column() == __key;
                            }
                            if __matched {
                                #restore
                                while #active && __low < __length {
                                    let __query_other_index = #order.position(__low);
                                    if #reader.indexed(__query_other_index).#column() == __key {
                                        let __query_other = ::bad_econ_core::model::query::Match { index: __query_other_index, key: __key };
                                        #update
                                        __low += 1;
                                    } else {
                                        __low = __length;
                                    }
                                }
                                #save
                            } else if #unmatched {
                                let __query_other_index = const { u32::MAX };
                                let __query_other = ::bad_econ_core::model::query::Match { index: __query_other_index, key: __key };
                                #update
                                #end
                            }
                        }
                    }
                    chain::JoinKind::Pairs => quote! {
                        #restore
                        while #active && __low < __length {
                            let __query_other_index = #order.position(__low);
                            let __query_other = #reader.indexed(__query_other_index);
                            if __query_other.#column() == __key {
                                #update
                                __low += 1;
                            } else {
                                __low = __length;
                            }
                        }
                        #save
                    },
                    chain::JoinKind::Semi | chain::JoinKind::Anti => {
                        let present = match kind {
                            chain::JoinKind::Semi => quote!(__matched),
                            _ => quote!(!__matched),
                        };
                        quote! {
                            let mut __matched = false;
                            if __low < __length {
                                __matched = #reader.indexed(#order.position(__low)).#column() == __key;
                            }
                            if #present { #update }
                        }
                    }
                };
                quote! {
                    let __key: u32 = #key;
                    let __length = #order.count();
                    let mut __low = 0u32;
                    let mut __high = __length;
                    while __low < __high {
                        let __middle = __low + (__high - __low) / 2;
                        let __test = #reader.indexed(#order.position(__middle)).#column();
                        if __test < __key { __low = __middle + 1; } else { __high = __middle; }
                    }
                    #consume
                }
            }
        }
    }
}

struct Read {
    other: Second,
    present: Vec<Expr>,
    setup: proc_macro2::TokenStream,
    count: Expr,
    index: Expr,
    element: Expr,
}

impl Read {
    fn bind(
        &self,
        traversal: &Traversal<'_>,
        update: &proc_macro2::TokenStream,
        resume: Option<&Ident>,
    ) -> proc_macro2::TokenStream {
        let index = &self.index;
        let element = &self.element;
        let update = self.other.visit(traversal, update, resume);
        let body = self.present.iter().rev().fold(
            quote!(let __query_entry = #element; #update),
            |body, test| quote!(if #test { #body }),
        );
        quote!(let __query_index = #index; #body)
    }
}

pub(super) struct Launch {
    pub decisions: Vec<String>,
    pub lanes: Option<Ident>,
    pub hint: proc_macro2::TokenStream,
}

impl Launch {
    pub fn annotate(&self, analysis: Expr) -> Expr {
        let decisions = &self.decisions;
        parse_quote!(::bad_econ_core::model::query::FunctionInfo {
            optimizations:&[#(#decisions),*], ..#analysis
        })
    }
}

pub(super) fn compile<'a>(
    model: &Model,
    owner: &Ident,
    block: &mut Block,
    populations: &[Population],
    output: &syn::ReturnType,
    args: impl Iterator<Item = &'a FnArg>,
    inputs: &mut BTreeSet<Input>,
) -> Result<Launch> {
    let mut sources = Sources {
        model,
        owner,
        populations,
        sparse: BTreeSet::new(),
        lists: BTreeSet::new(),
        spaces: Default::default(),
    };
    let mut plan = match output {
        syn::ReturnType::Default => Plan::Cooperative,
        syn::ReturnType::Type(..) => Plan::Serial,
    };
    for arg in args {
        if let FnArg::Typed(input) = arg
            && let Pat::Ident(binding) = &*input.pat
        {
            match type_name(&input.ty).as_str() {
                "Packed" | "Listed" => sources.list(&binding.ident, &input.ty),
                "Group" | "Emit" | "Listing" => plan = Plan::Serial,
                _ => (),
            }
        }
    }
    super::ownership::References.visit_block_mut(block);
    sources.collections(block);
    lazy::Deferred::expand(&sources, block)?;
    sources.spaces = storage::StoragePlan::plan(&sources, block)?;
    let mut compiler = Compiler {
        sources,
        inputs,
        schedule: Schedule::Search,
        work: Some(Vec::new()),
    };
    compiler.lower(block, plan)?;
    let lanes = compiler
        .inputs
        .contains(&Input::QueryGroup)
        .then(|| match compiler.schedule {
            Schedule::Search | Schedule::Calculation => parse_quote!(Search),
            Schedule::Whole => parse_quote!(Workgroup),
        });
    if compiler
        .inputs
        .iter()
        .any(|input| matches!(input, Input::Vector { .. }))
        && (lanes.is_some() || compiler.sources.model.types.is_empty())
    {
        Err(syn::Error::new_spanned(
            owner,
            "collect a Vec inside an ordinary model update without a cooperative block",
        ))?;
    }
    let hint = match compiler.work {
        Some(work) if !work.is_empty() && matches!(compiler.schedule, Schedule::Search) => {
            quote!(#[query_work([#(#work),*])])
        }
        _ => quote!(),
    };
    Ok(Launch {
        lanes,
        hint,
        decisions: compiler.sources.spaces.decisions,
    })
}

fn lower_calculation(
    sig: &mut syn::Signature,
    block: &mut Block,
) -> Result<Option<syn::Signature>> {
    let original = sig.clone();
    calculation(sig, block)?;
    Ok((sig.inputs.len() != original.inputs.len()).then(|| {
        sig.ident = quote::format_ident!("query_with_{}", sig.ident);
        original
    }))
}

fn wrapper_body(block: &Block, target: Option<proc_macro2::TokenStream>) -> Block {
    let target = match target {
        Some(name) => quote!(Some(#name)),
        None => quote!(None),
    };
    let mut body = block.clone();
    body.stmts.insert(
        0,
        parse_quote!(let __context = ::bad_econ_core::model::query::context(comptime!(#target));),
    );
    body
}

pub(super) fn calculations(item: &mut syn::Item) -> Result<Option<syn::Item>> {
    match item {
        syn::Item::Fn(f) => Ok(lower_calculation(&mut f.sig, &mut f.block)?.map(|sig| {
            let mut wrapper = f.clone();
            wrapper.attrs.push(parse_quote!(#[allow(dead_code)]));
            wrapper.sig = sig;
            let target = wrapper.sig.generics.params.is_empty().then(|| {
                let name = &wrapper.sig.ident;
                quote!(::std::any::Any::type_id(&#name::expand))
            });
            *wrapper.block = wrapper_body(&f.block, target);
            syn::Item::Fn(wrapper)
        })),
        syn::Item::Impl(implementation) => {
            let mut wrappers = Vec::new();
            for item in &mut implementation.items {
                if let syn::ImplItem::Fn(f) = item
                    && let Some(sig) = lower_calculation(&mut f.sig, &mut f.block)?
                {
                    f.attrs.push(parse_quote!(#[allow(dead_code)]));
                    let mut wrapper = f.clone();
                    wrapper.sig = sig;
                    let target = match &*implementation.self_ty {
                        syn::Type::Path(ty)
                            if wrapper.sig.generics.params.is_empty()
                                && implementation.trait_.is_none() =>
                        {
                            delegate::receiver(&ty.path).map(|path| {
                                let name = &wrapper.sig.ident;
                                match wrapper.sig.receiver() {
                                    Some(_) => crate::kernel::identity(&parse_quote!(#path::#name)),
                                    None => {
                                        let method = quote::format_ident!("__expand_{name}");
                                        quote!(::std::any::Any::type_id(&#path::#method))
                                    }
                                }
                            })
                        }
                        _ => None,
                    };
                    wrapper.block = wrapper_body(&f.block, target);
                    wrappers.push(syn::ImplItem::Fn(wrapper));
                }
            }
            implementation.items.extend(wrappers);
            Ok(None)
        }
        _ => Ok(None),
    }
}

fn calculation(sig: &mut syn::Signature, block: &mut Block) -> Result<()> {
    let model = Model::default();
    let mut sources = Sources {
        model: &model,
        owner: &sig.ident,
        populations: &[],
        sparse: BTreeSet::new(),
        lists: BTreeSet::new(),
        spaces: Default::default(),
    };
    for arg in &sig.inputs {
        if let FnArg::Typed(input) = arg
            && let Pat::Ident(binding) = &*input.pat
        {
            let ty = match &*input.ty {
                syn::Type::Reference(reference) => &*reference.elem,
                other => other,
            };
            if matches!(type_name(ty).as_str(), "Packed" | "Listed") {
                sources.list(&binding.ident, ty);
            }
        }
    }
    delegate::forward(block);
    helpers::operations(sig, block);
    super::ownership::References.visit_block_mut(block);
    sources.collections(block);
    lazy::Deferred::expand(&sources, block)?;
    sources.spaces = storage::StoragePlan::plan(&sources, block)?;
    let mut inputs = BTreeSet::new();
    Compiler {
        sources,
        inputs: &mut inputs,
        schedule: Schedule::Calculation,
        work: None,
    }
    .lower(block, Plan::Inherited)?;
    if !inputs.is_empty() {
        sig.inputs
            .push(parse_quote!(__context: ::bad_econ_core::model::query::Context));
        block.stmts.insert(
            0,
            parse_quote!(let mut __query_faults = __context.faults();),
        );
        block
            .stmts
            .insert(0, parse_quote!(let __query_group = __context.group();));
    }
    Ok(())
}

struct Nested<'a, 'b> {
    plan: Plan,
    compiler: &'a mut Compiler<'b>,
    error: Option<syn::Error>,
}

impl VisitMut for Nested<'_, '_> {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        let query = match expr {
            Expr::MethodCall(call) if call.method != "for_each" => {
                Chain::parse(expr, |name| self.compiler.sources.storage(name))
            }
            _ => Ok(None),
        };
        match query {
            Ok(Some(chain)) => match self.compiler.nested_query(chain) {
                Ok(value) => *expr = value,
                Err(error) => self.error = Some(error),
            },
            Ok(None) => syn::visit_mut::visit_expr_mut(self, expr),
            Err(error) => self.error = Some(error),
        }
    }

    fn visit_block_mut(&mut self, block: &mut Block) {
        if let Err(error) = self.compiler.lower(block, self.plan) {
            self.error = Some(error);
        }
    }
}

enum Schedule {
    Calculation,
    Search,
    Whole,
}

struct Compiler<'a> {
    work: Option<Vec<proc_macro2::TokenStream>>,
    schedule: Schedule,
    sources: Sources<'a>,
    inputs: &'a mut BTreeSet<Input>,
}

impl Compiler<'_> {
    fn query(&self, stmt: &Stmt) -> Result<Option<Query>> {
        match stmt {
            Stmt::Expr(Expr::ForLoop(walk), _) => {
                let source = &walk.expr;
                let pat = &walk.pat;
                let body = &walk.body;
                match &**source {
                    Expr::MethodCall(call) if call.method != "iter" => {
                        let consumer: Expr = parse_quote!(#source.for_each(|#pat| #body));
                        Chain::parse(&consumer, |name| self.sources.storage(name))?
                            .map(|mut chain| {
                                chain.reduction = Reduction::Sequential;
                                Query::each(self.sources.indexed(chain))
                            })
                            .transpose()
                    }
                    _ => Ok(accumulate::ordered(&self.sources, walk)),
                }
            }
            Stmt::Expr(expr @ Expr::MethodCall(call), _) if call.method == "for_each" => {
                Chain::parse(expr, |name| self.sources.storage(name))?
                    .map(|chain| Query::each(self.sources.indexed(chain)))
                    .transpose()
            }
            Stmt::Local(local) => match &local.init {
                Some(init) => Chain::parse(&init.expr, |name| self.sources.storage(name))?
                    .map(|chain| Query::new(local, self.sources.indexed(chain)))
                    .transpose(),
                None => Ok(None),
            },
            _ => Ok(None),
        }
    }

    fn workflow(&mut self, call: &mut syn::ExprCall, plan: Plan) -> Result<Option<Stmt>> {
        let name = match &*call.func {
            Expr::Path(path) => path.path.get_ident().map(ToString::to_string),
            _ => None,
        };
        match (name.as_deref(), call.args.len(), call.args.first_mut()) {
            (Some(name @ ("query" | "once" | "commit")), 1, Some(Expr::Closure(action))) => {
                if !action.inputs.is_empty() {
                    Err(syn::Error::new_spanned(
                        &*action,
                        "use a closure with no parameters",
                    ))?;
                }
                let mut wrapped;
                let body = match &mut *action.body {
                    Expr::Block(block) => &mut block.block,
                    value => {
                        wrapped = parse_quote!({ #value; });
                        &mut wrapped
                    }
                };
                let result = match (name, plan) {
                    (_, Plan::Serial) => {
                        self.lower(body, Plan::Serial)?;
                        parse_quote!(#body)
                    }
                    ("query", _) => {
                        self.inputs.insert(Input::QueryGroup);
                        self.lower(body, Plan::Inherited)?;
                        parse_quote!(#body)
                    }
                    (_, Plan::Inherited) => {
                        self.inputs.insert(Input::QueryGroup);
                        self.lower(body, Plan::Serial)?;
                        match name {
                            "commit" => {
                                self.schedule = match self.schedule {
                                    Schedule::Calculation => Err(syn::Error::new_spanned(
                                        &*body,
                                        "commit belongs in a model rule",
                                    ))?,
                                    _ => Schedule::Whole,
                                };
                                parse_quote!({
                                    __query_group.settle();
                                    if __query_group.leader() #body
                                    __query_group.settle();
                                })
                            }
                            _ => parse_quote!(if __query_group.leader() #body),
                        }
                    }
                    _ => Err(syn::Error::new_spanned(
                        call,
                        "use once or commit inside a query",
                    ))?,
                };
                Ok(Some(result))
            }
            _ => Ok(None),
        }
    }

    fn nested(&mut self, stmt: &mut Stmt, plan: Plan) -> Result<()> {
        let mut nested = Nested {
            plan,
            compiler: self,
            error: None,
        };
        nested.visit_stmt_mut(stmt);
        match nested.error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn nested_query(&mut self, chain: Chain) -> Result<Expr> {
        let result: Ident = parse_quote!(__consumed);
        let query = Query::build(result.clone(), self.sources.indexed(chain))?;
        let mut body = Vec::new();
        match position::lookup(&query, &mut self.sources, self.inputs) {
            Some(stmt) => body.push(stmt),
            None => self.flush(&mut vec![query], Plan::Serial, &mut body)?,
        }
        Ok(parse_quote!({ #(#body)* #result }))
    }

    fn lower(&mut self, block: &mut Block, plan: Plan) -> Result<()> {
        let mut statements = std::mem::take(&mut block.stmts).into_iter().peekable();
        let mut steps = Vec::new();
        while let Some(stmt) = statements.next() {
            let stmt = match &stmt {
                Stmt::Expr(Expr::ForLoop(walk), _) => stages::expand(walk, self)?.unwrap_or(stmt),
                _ => stmt,
            };
            let inferred = match (&stmt, statements.peek(), &self.schedule) {
                (_, _, Schedule::Calculation) => None,
                (Stmt::Local(local), Some(next), _) => {
                    accumulate::recognize(&self.sources, local, next)
                }
                _ => None,
            };
            match inferred {
                Some(query) => {
                    statements.next();
                    steps.push(Step::query(query, &stmt));
                }
                None if matches!(plan, Plan::Inherited)
                    && statements.peek().is_none()
                    && let Stmt::Expr(expr @ Expr::MethodCall(call), None) = &stmt
                    && call.method != "for_each"
                    && let Some(chain) = Chain::parse(expr, |name| self.sources.storage(name))? =>
                {
                    let name: Ident = parse_quote!(__query_result);
                    let query = Query::build(name.clone(), self.sources.indexed(chain))?;
                    steps.push(Step::query(query, &stmt));
                    steps.push(Step::statement(Stmt::Expr(parse_quote!(#name), None)));
                }
                None => match self.query(&stmt)? {
                    Some(query) => steps.push(Step::query(query, &stmt)),
                    None => steps.push(Step::statement(stmt)),
                },
            }
        }
        packing::reuse(&mut steps, &mut self.sources);
        packing::group(&mut steps, &self.sources);
        position::simplify(&mut steps, &mut self.sources, self.inputs);
        let plan = match plan {
            Plan::Cooperative if steps.iter().all(|step| !step.delegation().present()) => {
                ranking::reserve(&steps, &mut self.sources, self.inputs).unwrap_or(plan)
            }
            _ => plan,
        };
        let sequence = Sequence::analyze(&steps, plan, &self.sources.sparse);
        let Sequence {
            plan,
            last,
            execution,
            delegation,
        } = sequence;
        if matches!(plan, Plan::Cooperative) {
            if execution == Execution::Whole {
                self.schedule = Schedule::Whole;
            }
            if delegation.present() {
                self.work = None;
            }
        }
        let end = steps.len().saturating_sub(1);
        let mut result = Vec::new();
        let mut pending = Vec::new();
        let mut tail = Vec::new();
        for (at, step) in steps.into_iter().enumerate() {
            let separate = match &step {
                Step::Query { query, .. } if !pending.is_empty() => {
                    ranking::index(&self.sources, query).is_some()
                        || pending
                            .first()
                            .is_some_and(|q| ranking::index(&self.sources, q).is_some())
                }
                _ => false,
            };
            if separate || !step.compatible(&pending) {
                self.flush(&mut pending, plan, &mut result)?;
            }
            match step {
                Step::Query { query, .. } => pending.push(*query),
                Step::Statement { source, .. } => {
                    let mut stmt = *source;
                    match &mut stmt {
                        _ if matches!(plan, Plan::Cooperative)
                            && last.is_some_and(|last| at > last) =>
                        {
                            self.nested(&mut stmt, Plan::Serial)?;
                            tail.push(stmt);
                        }
                        Stmt::Expr(Expr::If(branch), _)
                            if last.is_none()
                                && at == end
                                && branch.else_branch.is_none()
                                && Reads::accepts(&branch.cond) =>
                        {
                            self.lower(&mut branch.then_branch, plan)?;
                            result.push(stmt);
                        }
                        Stmt::Expr(Expr::Call(call), _)
                            if matches!(call.args.first(), Some(Expr::Closure(_))) =>
                        {
                            match self.workflow(call, plan)? {
                                Some(workflow) => result.push(workflow),
                                None => result.push(stmt),
                            }
                        }
                        _ => {
                            let nested = match plan {
                                Plan::Inherited => Plan::Inherited,
                                _ => Plan::Serial,
                            };
                            self.nested(&mut stmt, nested)?;
                            Delegate::apply(&mut stmt, plan, self.inputs)?;
                            result.push(stmt);
                        }
                    }
                }
            }
        }
        self.flush(&mut pending, plan, &mut result)?;
        if !tail.is_empty() {
            result.push(parse_quote!(if __query_group.leader() { #(#tail)* }));
        }
        block.stmts = result;
        Ok(())
    }

    fn flush(
        &mut self,
        pending: &mut Vec<Query>,
        plan: Plan,
        result: &mut Vec<Stmt>,
    ) -> Result<()> {
        if let Some(lookup) = ranking::lookup(pending, &mut self.sources, self.inputs) {
            result.push(lookup);
            pending.clear();
        } else if let Some(first) = pending.first() {
            if pending.len() > 1 {
                let names = pending
                    .iter()
                    .map(|q| q.result.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                self.sources
                    .spaces
                    .decisions
                    .push(format!("one traversal for {names}"));
            }
            let read = self.sources.read(&first.chain.source, self.inputs, "range");
            if matches!(plan, Plan::Cooperative) {
                for query in pending.iter().filter(|query| {
                    Execution::estimate(query, &self.sources.sparse) == Execution::Search
                }) {
                    self.work = self.work.take().and_then(|mut work| {
                        work.push(cost::runtime(query, &self.sources)?);
                        Some(work)
                    });
                }
            }
            if matches!(plan, Plan::Cooperative) && !read.present.is_empty() {
                self.schedule = Schedule::Whole;
            }
            let short = match plan {
                Plan::Serial => packing::small(pending, &self.sources),
                _ => None,
            };
            if let Some(count) = short {
                self.sources
                    .spaces
                    .decisions
                    .push(format!("expanded {count} entries for {}", first.result));
            }
            for query in pending.iter_mut() {
                if let Some(bounded) = ranking::bound(&self.sources, query) {
                    self.sources
                        .spaces
                        .decisions
                        .push(format!("inferred score bound for {}", query.result));
                    query.chain.reduction = bounded;
                }
            }
            let scan = Scan::compile(pending, self.inputs, &mut self.sources)?;
            let first = &pending[0];
            let iter = first.chain.traversal();
            result.extend(self.expand(plan, read, scan, iter, short)?.stmts);
            pending.clear();
        }
        Ok(())
    }

    fn expand(
        &mut self,
        plan: Plan,
        read: Read,
        scan: Scan,
        iter: Traversal<'_>,
        short: Option<u32>,
    ) -> Result<Block> {
        let Read {
            other,
            present,
            setup,
            count,
            index,
            element,
        } = read;
        let Scan {
            resume,
            before_join,
            begin,
            update,
            finish,
        } = scan;
        let group = match plan {
            Plan::Inherited if matches!(iter, Traversal::Ordered | Traversal::PullFold) => quote!(),
            Plan::Cooperative | Plan::Inherited => {
                self.inputs.insert(Input::QueryGroup);
                quote!()
            }
            Plan::Serial => quote!(let __query_group = ::bad_econ_core::system::Group::alone();),
        };

        let joined = before_join.iter().rev().fold(
            other.visit(&iter, &update, resume.as_ref()),
            |inner, condition| quote!(if #condition { #inner }),
        );
        let body = present.iter().rev().fold(
            quote! {
                let __query_entry = #element;
                #joined
            },
            |body, predicate| quote!(if #predicate { #body }),
        );
        let mut begin = begin;
        let traversal = match iter {
            Traversal::Pull | Traversal::PullFold => {
                let active = match iter {
                    Traversal::Pull => quote!(__query_group.leader()),
                    _ => quote!(true),
                };
                let advance = match resume {
                    Some(inner) => quote!(if #inner == 0 { __query_pos += 1; }),
                    None => quote!(__query_pos += 1;),
                };
                begin = quote! { let mut __query_pos = 0u32; let mut __pull = #active; #begin };
                quote! {
                    let __query_count = #count;
                    while __pull && __query_pos < __query_count {
                        let __query_index = #index;
                        #body
                        #advance
                    }
                }
            }
            Traversal::Candidates(source) => {
                let ty = &source.turbofish;
                let choices = &source.args[0];
                quote! {
                    let __query_count = #count;
                    let mut __query_pos = __query_group.first #ty (#choices);
                    while __query_pos < __query_count {
                        let __query_index = #index;
                        if __query_group.includes #ty (#choices, __query_pos) {
                            #body
                        }
                        __query_pos = __query_group.following #ty (#choices, __query_pos);
                    }
                }
            }
            Traversal::Rounds(ordered) => {
                if !present.is_empty() {
                    Err(syn::Error::new_spanned(
                        &element,
                        "pack sparse rows before ordered scans",
                    ))?;
                }
                let rounds = ordered::expand(ordered, self, &element, &update);
                quote! { let __query_count = #count; #rounds }
            }
            Traversal::Independent if let Some(length) = short => {
                let entries = (0..length).map(|pos| {
                    quote!({
                        let __query_pos = #pos;
                        let __query_index = #index;
                        #body
                    })
                });
                quote!(#(#entries)*)
            }
            traversal => {
                let positions = match traversal {
                    Traversal::Ordered => quote!(0u32..#count),
                    _ => quote!(__query_group.split(0u32, #count)),
                };
                quote! {
                    for __query_pos in #positions {
                        let __query_index = #index;
                        #body
                    }
                }
            }
        };
        parse2(quote!({
            #group
            #setup
            #begin
            #traversal
            #finish
        }))
    }
}
