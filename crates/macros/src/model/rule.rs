mod fusion;
mod transaction;
pub(super) use fusion::Fusion;

use super::population::{self, Input, Population, Target};
use super::{Flow, lifecycle::Stage, timing::Timing};
use crate::{syntax::attribute, table::snake};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::BTreeSet;
use syn::{
    BinOp, Error, Expr, ExprField, Ident, ImplItemFn, Member, Pat, Result, ReturnType, Type,
    parse_quote,
    visit_mut::{self, VisitMut},
};

pub(super) struct Rule {
    pub stage: Stage,
    pub definition: TokenStream,
    pub step: TokenStream,
}

impl Rule {
    pub fn compile(
        model: &super::Model,
        owner: &Type,
        mut method: ImplItemFn,
        derived: Option<TokenStream>,
        stream: Option<&Ident>,
        fusion: &Fusion,
    ) -> Result<Self> {
        let sig = &method.sig;
        let analysis =
            super::ir::flow::summary(sig, &method.block, Some(owner), &model.analysis_types)?;
        if sig.asyncness.is_some()
            || sig.unsafety.is_some()
            || sig.constness.is_some()
            || !sig.generics.params.is_empty()
        {
            Err(Error::new_spanned(
                sig,
                "a model method must be a concrete synchronous function",
            ))?;
        }
        let label = attribute::<Ident>(&method.attrs, "named")?;
        method
            .attrs
            .retain(|attr| !attr.path().is_ident("doc") && !attr.path().is_ident("named"));
        let timing = Timing::parse(&method.attrs)?;
        let entity = population::name(owner)?;
        let row = format_ident!("{entity}Row");
        let draws = stream.map(|origin| {
            let label = format_ident!("{}_{origin}", snake(&entity));
            quote!(#[draws_with(#owner, #label)])
        });
        let name = label.unwrap_or_else(|| {
            format_ident!(
                "{}_{}",
                snake(&entity),
                method.sig.ident,
                span = method.sig.ident.span()
            )
        });
        let receiver = method
            .sig
            .receiver()
            .filter(|arg| arg.reference.is_some())
            .ok_or_else(|| {
                Error::new_spanned(&method.sig, "use &self or &mut self on a model method")
            })?;
        let mutable = receiver.mutability;
        let mut body = Body::new(model, &entity);
        let mut inputs = Vec::new();
        for arg in method.sig.inputs.iter().skip(1) {
            match Population::parse(arg)? {
                Some(population) => body.populations.push(population),
                None => inputs.push(arg),
            }
        }
        if let Timing::When(field) = &timing {
            body.handler = Some(field.clone());
        }
        timing.apply(model, &entity, &mut method.block)?;
        let row_program = super::ir::row::method(&method);
        let delegate = match &method.sig.output {
            ReturnType::Default if method.attrs.is_empty() => {
                model.imports.delegate(&mut method.block)
            }
            _ => None,
        };
        let delegation = delegate.map(|path| {
            body.inputs.insert(Input::QueryGroup);
            quote!(#[model_delegate(#(#path),*)])
        });
        let mut lanes = super::query::compile(
            model,
            &entity,
            &mut method.block,
            &body.populations,
            &method.sig.output,
            inputs.iter().copied(),
            &mut body.inputs,
        )?;
        let changed = model
            .changes
            .filter(&entity, &method.sig.ident, &name)
            .or_else(|| model.graph.filter(&entity, &method.sig.ident, &name));
        lanes.decisions.extend(fusion.describe());
        let analysis = lanes.annotate(analysis);
        let hint = lanes.hint;
        let lanes = lanes.lanes.map(|mode| quote!(, lanes = #mode));
        fusion.lower(&mut body, &mut method.block);
        super::calculation::Calculation.visit_block_mut(&mut method.block);
        if let Some(error) = body.error.take() {
            Err(error)?;
        }
        if !matches!(method.sig.output, ReturnType::Default) {
            method
                .block
                .stmts
                .insert(0, super::ir::flow::marker(&analysis));
        }
        let block = &method.block;
        let running = model.graph.total(&entity, &method.sig.ident).map(|total| {
            use super::optimizer::Total;
            let running = quote!(::bad_econ_core::filter::RunningSum);
            let (field, result) = match total {
                Total::Sum(field) => (
                    field,
                    quote!(#running::total(__totals,__entity.id().row(),&mut __query_faults)),
                ),
                Total::Count(field) => {
                    (field, quote!(#running::count(__totals,__entity.id().row())))
                }
            };
            let record = body.update(field, "set", &parse_quote!(__new_sum));
            let store = quote! {
                let __new_sum = #result;
                #record;
            };
            let store = match lanes {
                Some(_) => quote!(if __query_group.leader() { #store }),
                None => store,
            };
            quote! {
                #[comptime]
                match &__running.words {
                    ComptimeOption::Some(__totals) => { #store }
                    ComptimeOption::None => #block
                }
            }
        });
        let cached = running
            .as_ref()
            .map(|_| quote!(__running: ::bad_econ_core::filter::RunningSum,));
        let block = match running {
            Some(sum) => quote!({ #sum }),
            None => quote!(#block),
        };
        let extra = body.inputs.iter().map(|input| input.parameter(&entity));
        let step = match derived {
            Some(columns) => quote!(builder.derived_step(#name, #columns);),
            None => body.stage.step(&entity, &name, &timing)?,
        };
        let prep = model.keys.prepare(model, &name, &body.inputs)?;
        let prepared = prep.steps;
        let producers = prep.definition;
        let events = body.stage.parameter(&entity);
        match &method.sig.output {
            ReturnType::Default if let Some(batch) = &body.batch => {
                if !matches!(body.stage, Stage::Update)
                    || mutable.is_none()
                    || body.inputs.iter().any(|input| {
                        !matches!(input, Input::Participants(entity) if batch.serves(entity))
                            && !matches!(
                                input,
                                Input::Clock
                                    | Input::Population(_)
                                    | Input::Journal { .. }
                                    | Input::QueryFaults
                                    | Input::Partition { .. }
                                    | Input::Sorted { .. }
                                    | Input::Sum { .. }
                            )
                    })
                {
                    Err(Error::new_spanned(
                        &method.sig,
                        "batch transactions require a mutable update rule without random draws, other partner debits or cooperative queries",
                    ))?;
                }
                let step = match batch.collective(&body.inputs) {
                    true => {
                        let cadence = timing.cadence().unwrap_or_else(|| quote!(Cadence::Daily));
                        quote!(builder.ranked_batch(#cadence, #name);)
                    }
                    false => step,
                };
                Ok(Self {
                    definition: batch.definition(
                        &body,
                        &name,
                        quote!(#(#inputs,)* #(#extra,)*),
                        &method.block,
                        &analysis,
                        fusion,
                    ),
                    stage: body.stage,
                    step,
                })
            }
            ReturnType::Default => Ok(Self {
                stage: body.stage,
                definition: quote! {
                    #producers
                    #[::bad_econ_core::system(over = #owner #lanes)]
                    #[model_context]
                    #[model_analysis(#analysis)]
                    #row_program
                    #changed
                    #delegation
                    #draws
                    #hint
                    fn #name(#mutable __entity: #row, #(#inputs,)* #(#extra,)* #cached #events) #block
                },
                step: quote!(#prepared #step),
            }),
            output
                if mutable.is_none()
                    && body.inputs.is_empty()
                    && body.populations.is_empty()
                    && matches!(body.stage, Stage::Update)
                    && method.attrs.is_empty() =>
            {
                Ok(Self {
                    stage: Stage::Update,
                    definition: quote! {
                        #[cube(debug_symbols)]
                        fn #name(__entity: &#row, #(#inputs,)*) #output #block
                    },
                    step: TokenStream::new(),
                })
            }
            _ => Err(Error::new_spanned(
                &method.sig,
                "calculations with a result take &self and ordinary values",
            )),
        }
    }
}

pub(super) fn slices(
    rule: &mut syn::ItemFn,
    model: &super::Model,
    owner: Option<&Ident>,
) -> Result<super::query::Launch> {
    let mut body = Body::new(model, owner.unwrap_or(&rule.sig.ident));
    if crate::syntax::marked(&rule.attrs, "model_delegate") {
        body.inputs.insert(Input::QueryGroup);
    }
    for input in std::mem::take(&mut rule.sig.inputs) {
        match Population::parse(&input)? {
            Some(population) => body.populations.push(population),
            None => rule.sig.inputs.push(input),
        }
    }
    let lanes = super::query::compile(
        model,
        &body.owner,
        &mut rule.block,
        &body.populations,
        &rule.sig.output,
        rule.sig.inputs.iter(),
        &mut body.inputs,
    )?;
    if !body.populations.is_empty() {
        body.visit_block_mut(&mut rule.block);
    }
    if let Some(error) = body.error {
        Err(error)?;
    }
    for input in body.inputs {
        rule.sig
            .inputs
            .push(syn::parse2(input.parameter(&body.owner))?);
    }
    Ok(lanes)
}

enum Neighborhood {
    Grid,
    Spatial,
}

struct Neighbor {
    name: Ident,
    kind: Neighborhood,
}

struct Body<'a> {
    model: &'a super::Model,
    owner: Ident,
    stage: Stage,
    handler: Option<Ident>,
    batch: Option<transaction::Batch>,
    loops: usize,
    inputs: BTreeSet<Input>,
    neighbors: Vec<Neighbor>,
    populations: Vec<Population>,
    error: Option<Error>,
}

fn named(expr: &Expr, name: &str) -> bool {
    matches!(expr, Expr::Path(path) if path.path.is_ident(name))
}

pub(super) fn own(expr: &Expr) -> Option<&Ident> {
    match expr {
        Expr::Field(ExprField {
            base,
            member: Member::Named(field),
            ..
        }) if named(base, "self") => Some(field),
        _ => None,
    }
}

impl<'a> Body<'a> {
    fn new(model: &'a super::Model, entity: &Ident) -> Self {
        Self {
            model,
            owner: entity.clone(),
            stage: Stage::Update,
            handler: None,
            batch: None,
            loops: 0,
            inputs: BTreeSet::new(),
            neighbors: Vec::new(),
            populations: Vec::new(),
            error: None,
        }
    }

    fn neighbor(&self, base: &Expr) -> Option<&Neighborhood> {
        self.neighbors
            .iter()
            .rev()
            .find_map(|other| named(base, &other.name.to_string()).then_some(&other.kind))
    }

    fn neighborhood(
        &mut self,
        call: &syn::ExprMethodCall,
        walk: &syn::ExprForLoop,
    ) -> Result<Expr> {
        let mut walk = walk.clone();
        let name = match &*walk.pat {
            Pat::Ident(pat) => Ok(pat.ident.clone()),
            pat => Err(Error::new_spanned(pat, "name the neighbor in this loop")),
        }?;
        self.inputs.insert(Input::Neighbors);
        let kind = match call.method.to_string().as_str() {
            "neighbors" if call.args.is_empty() => {
                walk.expr = parse_quote!(__neighbors.around(__entity.id()));
                Neighborhood::Grid
            }
            "in_region" if call.args.len() == 2 => {
                let field = own(&call.args[0]).ok_or_else(|| {
                    Error::new_spanned(call, "use a position field with #[sight]")
                })?;
                let mut extent = call.args[1].clone();
                self.visit_expr_mut(&mut extent);
                let input = Input::Near(field.clone());
                let near = input.binding();
                self.inputs.insert(input);
                walk.expr = parse_quote!(#near.within(__entity.#field(), (#extent).length()).except(__entity.id()));
                let body = &walk.body;
                walk.body = parse_quote!({ if #name.offset().inside(#extent) #body });
                Neighborhood::Spatial
            }
            "nearby" if call.args.len() == 2 => {
                let field = own(&call.args[0]).ok_or_else(|| {
                    Error::new_spanned(call, "use a position field with #[sight]")
                })?;
                let mut radius = call.args[1].clone();
                self.visit_expr_mut(&mut radius);
                let input = Input::Near(field.clone());
                let near = input.binding();
                self.inputs.insert(input);
                walk.expr =
                    parse_quote!(#near.within(__entity.#field(), #radius).except(__entity.id()));
                Neighborhood::Spatial
            }
            _ => Err(Error::new_spanned(
                call,
                "use self.neighbors() or self.nearby(self.position, radius)",
            ))?,
        };
        self.neighbors.push(Neighbor { name, kind });
        self.visit_block_mut(&mut walk.body);
        self.neighbors.pop();
        Ok(Expr::ForLoop(walk))
    }

    fn target(&self, expr: &Expr) -> Option<Target> {
        self.populations
            .iter()
            .find_map(|population| population.field(expr))
    }

    fn update(&mut self, field: &Ident, op: &str, value: &Expr) -> Expr {
        let method = format_ident!("{op}_{field}");
        let mut value = value.clone();
        self.visit_expr_mut(&mut value);
        let mut record = TokenStream::new();
        for journal in self
            .model
            .changes
            .watchers(&self.owner, field)
            .chain(self.model.graph.watchers(&self.owner, field))
        {
            let log = journal.binding();
            self.inputs.insert(journal);
            record.extend(quote!(#log.mark(__entity.id().row());));
        }
        let ty = self.model.analysis_types.column_type(&self.owner, field);
        let kind = ty.map(crate::columns::type_name);
        let changed = match (op, kind.as_deref()) {
            ("set", Some("u32" | "u64" | "i32" | "bool")) => {
                Some(quote!(__entity.#field() != __next))
            }
            ("set", Some("Ref")) => Some(quote!(__entity.#field().row() != __next.row())),
            ("add" | "sub", Some("u32" | "u64")) => Some(quote!(__next != 0)),
            _ => None,
        };
        match changed {
            Some(predicate) if !record.is_empty() => parse_quote!({
                let __next = #value;
                if #predicate {
                    #record
                    __entity.#method(__next);
                }
            }),
            _ if record.is_empty() => parse_quote!(__entity.#method(#value)),
            _ => parse_quote!({ #record __entity.#method(#value) }),
        }
    }

    fn flow(&mut self, call: &syn::ExprMethodCall, field: &Ident) -> Result<Expr> {
        let (flow, change) = match call.method.to_string().as_str() {
            "produce" => (Flow::Production, "add"),
            _ => (Flow::Consumption, "sub"),
        };
        let counter = self.model.counter(&self.owner, field, flow)?;
        let mut amount = match call.args.len() {
            1 => Ok(call.args[0].clone()),
            _ => Err(Error::new_spanned(call, "supply one amount")),
        }?;
        self.visit_expr_mut(&mut amount);
        let adjust = self.update(field, change, &parse_quote!(__amount));
        let record = self.update(counter, "add", &parse_quote!(__amount));
        Ok(parse_quote!({
            let __amount = #amount;
            #adjust;
            #record;
        }))
    }

    fn transfer(&mut self, call: &syn::ExprMethodCall, field: &Ident) -> Result<Expr> {
        let mut target = match call.args.first() {
            Some(Expr::Reference(destination))
                if destination.mutability.is_some() && call.args.len() == 2 =>
            {
                self.target(&destination.expr)
            }
            _ => None,
        }
        .ok_or_else(|| {
            Error::new_spanned(
                call,
                "use field.transfer(&mut population[index].field, amount)",
            )
        })?;
        let quantity = self.model.stock(&self.owner, field)?;
        let receiving = self.model.stock(&target.entity, &target.column)?;
        if quantity != receiving {
            Err(Error::new_spanned(
                &target.column,
                format!("expected a deposit of {quantity}, found {receiving}"),
            ))?;
        }
        let mut row = std::mem::replace(&mut target.row, parse_quote!(__destination));
        let mut amount = call.args[1].clone();
        self.visit_expr_mut(&mut row);
        self.visit_expr_mut(&mut amount);
        let take = self.update(field, "sub", &parse_quote!(__amount));
        let give = target.contribute(&mut self.inputs, parse_quote!(__amount))?;
        Ok(parse_quote!({
            let __destination = #row;
            let __amount = #amount;
            #take;
            #give;
        }))
    }

    fn compound(&mut self, binary: &syn::ExprBinary) -> Result<Option<Expr>> {
        let op = match binary.op {
            BinOp::MulAssign(_) => Some(quote!(*)),
            BinOp::DivAssign(_) => Some(quote!(/)),
            BinOp::RemAssign(_) => Some(quote!(%)),
            BinOp::BitAndAssign(_) => Some(quote!(&)),
            BinOp::BitOrAssign(_) => Some(quote!(|)),
            BinOp::BitXorAssign(_) => Some(quote!(^)),
            BinOp::ShlAssign(_) => Some(quote!(<<)),
            BinOp::ShrAssign(_) => Some(quote!(>>)),
            _ => None,
        };
        let left = &binary.left;
        let right = &binary.right;
        match (op, own(left)) {
            (Some(op), Some(field)) => Ok(Some(self.update(
                field,
                "set",
                &parse_quote!(#left #op (#right)),
            ))),
            (Some(_), None) if self.target(left).is_some() => {
                Err(Error::new_spanned(binary, "use += to sum contributions"))
            }
            _ => Ok(None),
        }
    }

    fn rewrite(&mut self, expr: &Expr) -> Result<Option<Expr>> {
        let changed = match expr {
            Expr::Assign(assign) if self.target(&assign.left).is_some() => {
                Err(Error::new_spanned(
                    &assign.left,
                    "concurrent assignments are ambiguous, use += to sum contributions",
                ))?
            }
            Expr::Assign(assign) => {
                own(&assign.left).map(|field| self.update(field, "set", &assign.right))
            }
            Expr::Binary(binary)
                if matches!(binary.op, BinOp::AddAssign(_) | BinOp::SubAssign(_)) =>
            {
                let op = match binary.op {
                    BinOp::AddAssign(_) => "add",
                    _ => "sub",
                };
                match self.target(&binary.left) {
                    Some(mut target) if matches!(binary.op, BinOp::AddAssign(_)) => {
                        let mut value = (*binary.right).clone();
                        self.visit_expr_mut(&mut value);
                        self.visit_expr_mut(&mut target.row);
                        Some(target.contribute(&mut self.inputs, value)?)
                    }
                    Some(_) => Err(Error::new_spanned(binary, "use += to sum contributions"))?,
                    None => own(&binary.left).map(|field| self.update(field, op, &binary.right)),
                }
            }
            Expr::Binary(binary) => self.compound(binary)?,
            Expr::Field(field) => {
                let member = &field.member;
                let base = &field.base;
                match &**base {
                    Expr::Path(path) if path.path.is_ident("self") => {
                        Some(parse_quote!(__entity.#member()))
                    }
                    _ if matches!(self.neighbor(base), Some(Neighborhood::Grid)) => {
                        Some(parse_quote!(__neighbors.at(#base).#member()))
                    }
                    _ if matches!(self.neighbor(base), Some(Neighborhood::Spatial)) => {
                        Some(parse_quote!(__neighbors.at(#base.id).#member()))
                    }
                    _ => self.target(expr).map(|mut target| {
                        self.visit_expr_mut(&mut target.row);
                        target.read(&mut self.inputs)
                    }),
                }
            }
            Expr::MethodCall(call)
                if named(&call.receiver, "self")
                    && matches!(
                        call.method.to_string().as_str(),
                        "transaction"
                            | "batch_transaction"
                            | "batch_lots"
                            | "batch_lots_by"
                            | "batch_transaction_by"
                    ) =>
            {
                let mut transaction = transaction::Transaction::default().plan(self, call)?;
                self.visit_expr_mut(&mut transaction);
                Some(transaction)
            }
            Expr::MethodCall(call)
                if let Some(field) = own(&call.receiver)
                    && let Some(queue) = self.model.queue(&self.owner, field) =>
            {
                if call.method == "payload" && self.handler.as_ref() != Some(field) {
                    Err(Error::new_spanned(
                        call,
                        format!("read this payload inside #[when({field})]"),
                    ))?;
                }
                let mut operation = queue.operation(call, &mut self.inputs)?;
                self.visit_expr_mut(&mut operation);
                Some(operation)
            }
            Expr::MethodCall(call)
                if matches!(call.method.to_string().as_str(), "schedule" | "cancel")
                    && let Some(field) = own(&call.receiver) =>
            {
                let field = self.model.timer(&self.owner, field)?;
                let value = match (call.method.to_string().as_str(), call.args.len()) {
                    ("cancel", 0) => parse_quote!(0u32),
                    ("schedule", 1) => {
                        self.inputs.insert(Input::Clock);
                        self.inputs.insert(Input::QueryFaults);
                        let delay = &call.args[0];
                        parse_quote!(::bad_econ_core::model::deadline(__clock.day(), #delay, &mut __query_faults))
                    }
                    _ => Err(Error::new_spanned(
                        call,
                        "use schedule(delay) or cancel() on a timer",
                    ))?,
                };
                Some(self.update(field, "set", &value))
            }
            Expr::MethodCall(call) if call.method == "produce" || call.method == "consume" => {
                own(&call.receiver)
                    .map(|field| self.flow(call, field))
                    .transpose()?
            }
            Expr::MethodCall(call) if call.method == "transfer" => own(&call.receiver)
                .map(|field| self.transfer(call, field))
                .transpose()?,
            Expr::MethodCall(call) if call.method == "claim" && call.args.is_empty() => self
                .target(&call.receiver)
                .map(|mut target| {
                    self.visit_expr_mut(&mut target.row);
                    target.claim(&mut self.inputs)
                })
                .transpose()?,
            Expr::MethodCall(call) if named(&call.receiver, "self") => {
                let mut args = call.args.clone();
                args.iter_mut().for_each(|arg| self.visit_expr_mut(arg));
                match call.method.to_string().as_str() {
                    "spawn" | "despawn" if self.loops > 0 => Err(Error::new_spanned(
                        call,
                        "spawn or despawn once outside a loop",
                    ))?,
                    "spawn" if args.len() == 1 => {
                        Some(self.stage.spawn(self.model, &self.owner, &args[0])?)
                    }
                    "despawn" if args.is_empty() => Some(self.stage.despawn(&self.owner, expr)?),
                    "nearest" if args.len() == 2 => {
                        let field = own(&call.args[0]).ok_or_else(|| {
                            Error::new_spanned(call, "use a position field with #[sight]")
                        })?;
                        let near = Input::Near(field.clone());
                        let binding = near.binding();
                        self.inputs.insert(near);
                        Some(super::search::nearest(&binding, field, &args[1]))
                    }
                    "event_deadline" if args.len() == 1 => {
                        self.inputs.insert(Input::Clock);
                        self.inputs.insert(Input::QueryFaults);
                        let delay = &args[0];
                        Some(
                            parse_quote!(::bad_econ_core::model::query::length(__clock.day(),max(#delay,1u32),&mut __query_faults)),
                        )
                    }
                    "index" if args.is_empty() => Some(parse_quote!(__entity.id().row())),
                    "day" if args.is_empty() => {
                        self.inputs.insert(Input::Clock);
                        Some(parse_quote!(__clock.day()))
                    }
                    "random" => {
                        self.inputs.insert(Input::Random);
                        Some(parse_quote!(__draw.unit(#args)))
                    }
                    _ => {
                        let function = format_ident!("{}_{}", snake(&self.owner), call.method);
                        Some(parse_quote!(#function(&__entity, #args)))
                    }
                }
            }
            Expr::MethodCall(call)
                if matches!(self.neighbor(&call.receiver), Some(Neighborhood::Spatial))
                    && matches!(
                        call.method.to_string().as_str(),
                        "offset" | "distance_squared"
                    )
                    && call.args.is_empty() =>
            {
                let other = &call.receiver;
                let method = &call.method;
                Some(parse_quote!(#other.#method))
            }
            Expr::MethodCall(call) => {
                let mut args = call.args.clone();
                let query = self
                    .populations
                    .iter()
                    .find(|population| population.matches(&call.receiver));
                match query {
                    Some(population)
                        if matches!(
                            call.method.to_string().as_str(),
                            "shortest_path" | "component" | "reachable" | "max_flow"
                        ) =>
                    {
                        let binding = population.reader(&mut self.inputs);
                        let mut route = super::search::route(&binding, call, &mut self.inputs)?;
                        self.visit_expr_mut(&mut route);
                        Some(route)
                    }
                    Some(population) => {
                        let binding = population.reader(&mut self.inputs);
                        args.iter_mut().for_each(|arg| self.visit_expr_mut(arg));
                        match call.method.to_string().as_str() {
                            "len" if args.is_empty() => Some(parse_quote!(#binding.count())),
                            "cell" if args.len() == 2 => {
                                Some(parse_quote!(#binding.cell(#args).row()))
                            }
                            _ => Err(Error::new_spanned(
                                call,
                                "use len() or cell(x, y) on a population",
                            ))?,
                        }
                    }
                    None => None,
                }
            }
            Expr::ForLoop(walk) => match &*walk.expr {
                Expr::MethodCall(call) if call.method == "transfer" => own(&call.receiver)
                    .map(|field| self.transfer(call, field))
                    .transpose()?,
                Expr::MethodCall(call) if call.method == "claim" && call.args.is_empty() => self
                    .target(&call.receiver)
                    .map(|mut target| {
                        self.visit_expr_mut(&mut target.row);
                        target.claim(&mut self.inputs)
                    })
                    .transpose()?,
                Expr::MethodCall(call) if named(&call.receiver, "self") => {
                    Some(self.neighborhood(call, walk)?)
                }
                _ => None,
            },
            _ => None,
        };
        Ok(changed)
    }
}

impl VisitMut for Body<'_> {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        let nesting = self.loops;
        self.loops += usize::from(matches!(
            expr,
            Expr::ForLoop(_) | Expr::While(_) | Expr::Loop(_)
        ));
        match self.rewrite(expr) {
            Ok(Some(changed)) => *expr = changed,
            Ok(None) => visit_mut::visit_expr_mut(self, expr),
            Err(error) => self.error = Some(error),
        }
        self.loops = nesting;
    }
}
