mod chain;
mod reduction;
mod scan;

use super::{
    Model,
    population::{Input, Population},
};
use crate::columns::type_name;
use chain::{Chain, Source, Storage};
use quote::quote;
use reduction::Fold;
use scan::{Query, Reads, Scan};
use std::collections::BTreeSet;
use syn::{Block, Expr, FnArg, Ident, Pat, Result, Stmt, parse_quote, parse2, visit_mut::VisitMut};

struct Sources<'a> {
    model: &'a Model,
    owner: &'a Ident,
    populations: &'a [Population],
    lists: BTreeSet<Ident>,
}

impl Sources<'_> {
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

    fn read(&self, source: &Source, inputs: &mut BTreeSet<Input>) -> Read {
        match source {
            Source::Rows(list) => match self.population(list) {
                Some(population) => {
                    let reader = population.reader(inputs);
                    Read {
                        setup: quote!(),
                        count: parse_quote!(#reader.count()),
                        index: parse_quote!(__query_pos),
                        element: parse_quote!(#reader.indexed(__query_index)),
                    }
                }
                None => Read {
                    setup: quote!(),
                    count: parse_quote!(#list.count()),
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
                    setup: quote!(let __owner = __entity.id().row();),
                    count: parse_quote!(#binding.count(__owner)),
                    index: parse_quote!(#binding.nth(__owner, __query_pos).row()),
                    element: parse_quote!(#reader.indexed(__query_index)),
                }
            }
            Source::Range { first, past } => Read {
                setup: quote! {
                    let __range_first: u32 = #first;
                    let __range_past: u32 = #past;
                },
                count: parse_quote!(__range_past - min(__range_first, __range_past)),
                index: parse_quote!(__query_pos),
                element: parse_quote!(__range_first + __query_index),
            },
        }
    }
}

struct Read {
    setup: proc_macro2::TokenStream,
    count: Expr,
    index: Expr,
    element: Expr,
}

#[derive(Clone, Copy)]
enum Plan {
    Cooperative,
    Serial,
}

pub(super) fn compile<'a>(
    model: &Model,
    owner: &Ident,
    block: &mut Block,
    populations: &[Population],
    args: impl Iterator<Item = &'a FnArg>,
    inputs: &mut BTreeSet<Input>,
) -> Result<()> {
    let mut sources = Sources {
        model,
        owner,
        populations,
        lists: BTreeSet::new(),
    };
    let mut plan = Plan::Cooperative;
    for arg in args {
        if let FnArg::Typed(input) = arg
            && let Pat::Ident(binding) = &*input.pat
        {
            match type_name(&input.ty).as_str() {
                "Packed" => {
                    sources.lists.insert(binding.ident.clone());
                }
                "Group" | "At" | "Emit" | "Listing" => plan = Plan::Serial,
                _ => (),
            }
        }
    }
    Compiler { sources, inputs }.lower(block, plan)
}

struct Nested<'a, 'b> {
    compiler: &'a mut Compiler<'b>,
    error: Option<syn::Error>,
}

impl VisitMut for Nested<'_, '_> {
    fn visit_block_mut(&mut self, block: &mut Block) {
        if let Err(error) = self.compiler.lower(block, Plan::Serial) {
            self.error = Some(error);
        }
    }
}

struct Compiler<'a> {
    sources: Sources<'a>,
    inputs: &'a mut BTreeSet<Input>,
}

impl Compiler<'_> {
    fn query(&self, stmt: &Stmt) -> Result<Option<Query>> {
        match stmt {
            Stmt::Local(local) => match &local.init {
                Some(init) => Chain::parse(&init.expr, |name| self.sources.storage(name))?
                    .map(|chain| Query::new(local, self.sources.indexed(chain)))
                    .transpose(),
                None => Ok(None),
            },
            _ => Ok(None),
        }
    }

    fn nested(&mut self, stmt: &mut Stmt) -> Result<()> {
        let mut nested = Nested {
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
        let queries = block
            .stmts
            .iter()
            .map(|stmt| self.query(stmt))
            .collect::<Result<Vec<_>>>()?;
        let last = queries.iter().rposition(Option::is_some);
        let end = block.stmts.len().saturating_sub(1);
        let mut result = Vec::new();
        let mut pending = Vec::new();
        let mut tail = Vec::new();
        let independent = block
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
        let plan = match plan {
            Plan::Cooperative if independent => Plan::Cooperative,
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
                    self.nested(&mut stmt)?;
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
                _ => {
                    self.nested(&mut stmt)?;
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
            let read = self.sources.read(&first.chain.source, self.inputs);
            let scan = Scan::compile(pending, self.inputs)?;
            result.extend(self.expand(plan, read, scan)?.stmts);
            pending.clear();
        }
        Ok(())
    }

    fn expand(&mut self, plan: Plan, read: Read, scan: Scan) -> Result<Block> {
        let Read {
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
            Plan::Cooperative => {
                self.inputs.insert(Input::QueryGroup);
                quote!()
            }
            Plan::Serial => quote!(let __query_group = ::bad_econ_core::system::Group::alone();),
        };
        parse2(quote!({
            #group
            #setup
            #begin
            for __query_pos in __query_group.split(0u32, #count) {
                let __query_index = #index;
                let __query_entry = #element;
                #update
            }
            #finish
        }))
    }
}
