mod accumulate;
mod chain;
mod cost;
mod delegate;
mod ordered;
mod reduction;
mod scan;

use super::{
    Model,
    population::{Input, Population},
};
use crate::columns::type_name;
use chain::{Chain, Reduction, Source, Storage};
use cost::Execution;
use delegate::Delegate;
use quote::quote;
use reduction::Fold;
pub(super) use scan::Reads;
use scan::{Query, Scan};
use std::collections::BTreeSet;
use syn::{Block, Expr, FnArg, Ident, Pat, Result, Stmt, parse_quote, parse2, visit_mut::VisitMut};

struct Sources<'a> {
    model: &'a Model,
    owner: &'a Ident,
    populations: &'a [Population],
    lists: BTreeSet<Ident>,
    sparse: BTreeSet<Ident>,
}

impl Sources<'_> {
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
            && let Some(Expr::Binary(predicate)) = chain.filters.first()
            && matches!(predicate.op, syn::BinOp::Eq(_))
        {
            let owner: Expr = parse_quote!(self.index());
            let matched = links.iter().find(|(field, target)| {
                let link: Expr = parse_quote!(__query_entry.#field().row());
                *target == self.owner
                    && ((*predicate.left == link && *predicate.right == owner)
                        || (*predicate.left == owner && *predicate.right == link))
            });
            if let Some((column, _)) = matched {
                chain.source = Source::Related {
                    list: list.clone(),
                    column: column.clone(),
                };
                chain.filters.remove(0);
            }
        }
        chain
    }

    fn read(&self, source: &Source, inputs: &mut BTreeSet<Input>, name: &str) -> Read {
        match source {
            Source::Rows(list) => match self.population(list) {
                Some(population) => {
                    let reader = population.reader(inputs);
                    Read {
                        other: None,
                        present: Vec::new(),
                        setup: quote!(),
                        count: parse_quote!(#reader.count()),
                        index: parse_quote!(__query_pos),
                        element: parse_quote!(#reader.indexed(__query_index)),
                    }
                }
                None => Read {
                    other: None,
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
                    other: None,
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
                    other: None,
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
                primary.other = Some(quote! {
                    let __query_other = #reader.joined(#link);
                    let __query_other_index = __query_other.id().row();
                });
                primary
            }
            Source::Zip { left, right } => {
                let mut primary = self.read(left, inputs, "left");
                let second = self.read(right, inputs, "right");
                primary.setup.extend(second.setup);
                primary.present.extend(second.present);
                let a = &primary.count;
                let b = second.count;
                primary.count = parse_quote!(min(#a,#b));
                let element = second.element;
                primary.other = Some(quote! {
                    let __query_other = #element;
                    let __query_other_index = __query_index;
                });
                primary
            }
        }
    }
}

struct Read {
    other: Option<proc_macro2::TokenStream>,
    present: Vec<Expr>,
    setup: proc_macro2::TokenStream,
    count: Expr,
    index: Expr,
    element: Expr,
}

enum Traversal<'a> {
    Independent,
    Ordered,
    Rounds(&'a ordered::Ordered),
    Candidates(&'a syn::ExprMethodCall),
}

#[derive(Clone, Copy)]
enum Plan {
    Cooperative,
    Inherited,
    Serial,
}

pub(super) fn compile<'a>(
    model: &Model,
    owner: &Ident,
    block: &mut Block,
    populations: &[Population],
    output: &syn::ReturnType,
    args: impl Iterator<Item = &'a FnArg>,
    inputs: &mut BTreeSet<Input>,
) -> Result<Option<Ident>> {
    let mut sources = Sources {
        model,
        owner,
        populations,
        sparse: BTreeSet::new(),
        lists: BTreeSet::new(),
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
    let mut compiler = Compiler {
        sources,
        inputs,
        schedule: Schedule::Search,
    };
    compiler.lower(block, plan)?;
    Ok(compiler
        .inputs
        .contains(&Input::QueryGroup)
        .then(|| match compiler.schedule {
            Schedule::Search | Schedule::Calculation => parse_quote!(Search),
            Schedule::Whole => parse_quote!(Workgroup),
        }))
}

pub(super) fn calculations(item: &mut syn::Item) -> Result<()> {
    match item {
        syn::Item::Fn(f) => calculation(&mut f.sig, &mut f.block)?,
        syn::Item::Impl(implementation) => {
            for item in &mut implementation.items {
                if let syn::ImplItem::Fn(f) = item {
                    calculation(&mut f.sig, &mut f.block)?;
                }
            }
        }
        _ => (),
    }
    Ok(())
}

fn calculation(sig: &mut syn::Signature, block: &mut Block) -> Result<()> {
    let model = Model::default();
    let mut sources = Sources {
        model: &model,
        owner: &sig.ident,
        populations: &[],
        sparse: BTreeSet::new(),
        lists: BTreeSet::new(),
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
    let mut inputs = BTreeSet::new();
    Compiler {
        sources,
        inputs: &mut inputs,
        schedule: Schedule::Calculation,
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
    schedule: Schedule,
    sources: Sources<'a>,
    inputs: &'a mut BTreeSet<Input>,
}

impl Compiler<'_> {
    fn query(&self, stmt: &Stmt) -> Result<Option<Query>> {
        match stmt {
            Stmt::Expr(Expr::ForLoop(walk), _) => Ok(accumulate::ordered(&self.sources, walk)),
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

    fn lower(&mut self, block: &mut Block, plan: Plan) -> Result<()> {
        if matches!(plan, Plan::Inherited)
            && let Some(Stmt::Expr(expr @ Expr::MethodCall(call), None)) = block.stmts.last()
            && call.method != "for_each"
            && Chain::parse(expr, |name| self.sources.storage(name))?.is_some()
        {
            let result: Stmt = parse_quote!(let __query_result = #expr;);
            block.stmts.pop();
            block.stmts.push(result);
            block
                .stmts
                .push(Stmt::Expr(parse_quote!(__query_result), None));
        }
        let mut statements = std::mem::take(&mut block.stmts).into_iter().peekable();
        let mut queries = Vec::new();
        while let Some(stmt) = statements.next() {
            let inferred = match (&stmt, statements.peek(), &self.schedule) {
                (_, _, Schedule::Calculation) => None,
                (Stmt::Local(local), Some(next), _) => {
                    accumulate::recognize(&self.sources, local, next)
                }
                _ => None,
            };
            let query = match inferred {
                Some(query) => {
                    statements.next();
                    Some(query)
                }
                None => self.query(&stmt)?,
            };
            block.stmts.push(stmt);
            queries.push(query);
        }
        let last = queries
            .iter()
            .zip(&block.stmts)
            .rposition(|(query, stmt)| query.is_some() || Delegate::present(stmt));
        let end = block.stmts.len().saturating_sub(1);
        let mut result = Vec::new();
        let mut pending = Vec::new();
        let mut tail = Vec::new();
        let independent = queries.iter().flatten().all(Query::independent)
            && block
                .stmts
                .iter()
                .zip(&queries)
                .take(last.unwrap_or(end))
                .all(|(stmt, query)| match stmt {
                    Stmt::Local(local) => {
                        query.is_some()
                            || local
                                .init
                                .as_ref()
                                .is_some_and(|init| Reads::accepts(&init.expr))
                    }
                    _ => false,
                });
        let writes_result = block.stmts.iter().any(|stmt| {
            matches!(stmt, Stmt::Expr(Expr::Assign(_) | Expr::Binary(_), _))
                && Delegate::present(stmt)
        });
        let execution = queries
            .iter()
            .zip(&block.stmts)
            .filter_map(|(query, stmt)| match query {
                Some(query) => Some(Execution::estimate(&query.chain, &self.sources)),
                None => Delegate::present(stmt).then_some(Execution::Search),
            })
            .max()
            .unwrap_or(Execution::Search);
        let plan = match plan {
            Plan::Inherited => Plan::Inherited,
            Plan::Cooperative
                if independent && execution != Execution::Serial && !writes_result =>
            {
                if execution == Execution::Whole {
                    self.schedule = Schedule::Whole;
                }
                Plan::Cooperative
            }
            _ => Plan::Serial,
        };
        for (at, (mut stmt, query)) in std::mem::take(&mut block.stmts)
            .into_iter()
            .zip(queries)
            .enumerate()
        {
            if query.as_ref().is_none_or(|next| !next.compatible(&pending)) {
                self.flush(&mut pending, plan, &mut result)?;
            }
            match (&mut stmt, query) {
                (_, Some(query)) => pending.push(query),
                _ if matches!(plan, Plan::Cooperative) && last.is_some_and(|last| at > last) => {
                    self.nested(&mut stmt, Plan::Serial)?;
                    tail.push(stmt);
                }
                (Stmt::Expr(Expr::If(branch), _), _)
                    if last.is_none()
                        && at == end
                        && branch.else_branch.is_none()
                        && Reads::accepts(&branch.cond) =>
                {
                    self.lower(&mut branch.then_branch, plan)?;
                    result.push(stmt);
                }
                (Stmt::Expr(Expr::Call(call), _), _)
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
        if let Some(first) = pending.first() {
            let read = self.sources.read(&first.chain.source, self.inputs, "range");
            if matches!(plan, Plan::Cooperative) && !read.present.is_empty() {
                self.schedule = Schedule::Whole;
            }
            let scan = Scan::compile(pending, self.inputs)?;
            let iter = match (&first.chain.reduction, &first.chain.candidates) {
                (Reduction::Each, Some(source)) => Traversal::Candidates(source),
                (Reduction::Each | Reduction::Reduce(_), _) if !first.chain.ordered.is_empty() => {
                    Traversal::Rounds(&first.chain.ordered)
                }
                (Reduction::Fold(_) | Reduction::Sequential, _) => Traversal::Ordered,
                _ => Traversal::Independent,
            };
            result.extend(self.expand(plan, read, scan, iter)?.stmts);
            pending.clear();
        }
        Ok(())
    }

    fn expand(&mut self, plan: Plan, read: Read, scan: Scan, iter: Traversal<'_>) -> Result<Block> {
        let Read {
            other,
            present,
            setup,
            count,
            index,
            element,
        } = read;
        let Scan {
            begin,
            update,
            finish,
        } = scan;
        let group = match plan {
            Plan::Inherited if matches!(iter, Traversal::Ordered) => quote!(),
            Plan::Cooperative | Plan::Inherited => {
                self.inputs.insert(Input::QueryGroup);
                quote!()
            }
            Plan::Serial => quote!(let __query_group = ::bad_econ_core::system::Group::alone();),
        };

        let body = present.iter().rev().fold(
            quote! {
                let __query_entry = #element;
                #other
                #update
            },
            |body, predicate| quote!(if #predicate { #body }),
        );
        let traversal = match iter {
            Traversal::Candidates(source) => {
                let ty = &source.turbofish;
                let choices = &source.args[0];
                quote! {
                    let __query_count = #count;
                    let mut __query_pos = __query_group.first #ty (#choices);
                    while __query_pos < __query_count {
                        let __query_index = #index;
                        #body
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
                let rounds = ordered.expand(self.inputs, &element, &update);
                quote! { let __query_count = #count; #rounds }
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
