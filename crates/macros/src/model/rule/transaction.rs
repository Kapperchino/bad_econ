use super::{Body, Input, Target, named, own};
use crate::{model::query::Reads, table::snake};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::BTreeMap;
use syn::{Error, Expr, ExprMethodCall, Ident, Result, Stmt, parse_quote};

struct Account {
    entity: Ident,
    row: Ident,
    column: Ident,
}

struct Partner {
    field: Ident,
    table: Ident,
    row: Ident,
    index: Ident,
}

impl Partner {
    fn assign(&self, primary: &Self, owner: &Ident) -> TokenStream {
        let Self {
            field,
            table,
            row,
            index,
        } = self;
        let driver = &primary.field;
        let supplier = &primary.row;
        quote! {
            let __link = __customers.at(__entity.id()).#field();
            let mut #row = #table.claim_at(__link);
            let mut __allocated = false;
            if __link.row() < #table.count() {
                let __count = #index.count(__link.row());
                if __count > 0 {
                    let __start = Ref::<#owner>::new(__clock.day() % max(#index.total(), 1u32));
                    let __turn = #index.before(__link.row(), __start) % __count;
                    let __winner = __customers.at(#index.nth(__link.row(), __turn));
                    __allocated = __winner.#driver().row() == #supplier.id().row();
                }
            }
            __accepted = __accepted && __allocated;
        }
    }

    fn reserve(&self, owner: &Ident, partners: usize) -> TokenStream {
        let Self {
            field,
            table,
            row,
            index,
        } = self;
        let start = match partners {
            1 => quote!(__clock.day()),
            _ => quote! {
                #index.before(__link.row(), Ref::<#owner>::new(__clock.day() % max(#index.total(), 1u32)))
            },
        };
        quote! {
            let __link = __entity.#field();
            let mut #row = #table.claim_at(__link);
            let mut __selected = false;
            if __link.row() < #table.count() {
                let __candidates = #index.count(__link.row());
                if __candidates > 0 {
                    let __turn = #start % __candidates;
                    __selected = #index.nth(__link.row(), __turn).row() == __entity.id().row();
                }
            }
            __accepted = __accepted && __selected;
        }
    }
}

enum Order {
    Rotate,
    Ranked(Ident),
    Shared(Ident),
}

pub(super) struct Batch {
    order: Order,
    entity: Ident,
    partner: Partner,
    additional: BTreeMap<Ident, Partner>,
}

impl Batch {
    pub fn serves(&self, entity: &Ident) -> bool {
        self.additional.contains_key(entity)
            || matches!(self.order, Order::Shared(_)) && self.entity == *entity
    }

    pub fn collective(&self, bindings: &std::collections::BTreeSet<Input>) -> bool {
        matches!(self.order, Order::Shared(_))
            && !bindings
                .iter()
                .any(|binding| matches!(binding, Input::Population(_)))
    }

    pub fn definition(
        &self,
        body: &Body<'_>,
        name: &Ident,
        inputs: TokenStream,
        block: &syn::Block,
        analysis: &Expr,
        fusion: &super::Fusion,
    ) -> TokenStream {
        let owner = &body.owner;
        let entity = &self.entity;
        let supplier = format_ident!("{entity}Row");
        let customers = format_ident!("{owner}s");
        let Partner { index, row, .. } = &self.partner;
        match &self.order {
            Order::Shared(sorted) => {
                let partners = std::iter::once(&self.partner)
                    .chain(self.additional.values())
                    .map(|partner| {
                        let Partner {
                            table, field, row, ..
                        } = partner;
                        quote!(let mut #row = #table.claim_at(__entity.#field());)
                    });
                let apply = quote! {
                    let mut __entity = __customers.claim_at(#sorted.nth(__place));
                    #(#partners)*
                    #block
                };
                let overlaps = std::iter::once(&self.partner)
                    .chain(self.additional.values())
                    .map(|partner| {
                        let field = &partner.field;
                        quote!(__current.#field().row() == __earlier.#field().row())
                    });
                match self.collective(&body.inputs) {
                    false => quote! {
                        #[::bad_econ_core::system(over = #owner)]
                        #[model_analysis(#analysis)]
                        #[model_context]
                        fn #name(__id: ::bad_econ_core::system::RowId, __customers: #customers, #inputs) {
                            if __id.row == 0 {
                                for __place in 0u32..#sorted.count() {
                                    #apply
                                }
                            }
                        }
                    },
                    true => quote! {
                        #[::bad_econ_core::system(over = #owner, lanes = Workgroup)]
                        #[model_batch]
                        #[model_analysis(#analysis)]
                        #[model_context]
                        fn #name(__id: ::bad_econ_core::system::RowId, __customers: #customers, __crew: ::bad_econ_core::system::Group, #inputs) {
                            if __id.row == 0 {
                                let __count = #sorted.count();
                                for __round in __crew.rounds(0u32, __count) {
                                    let __place = __round.index;
                                    let __base = __place - __crew.lane();
                                    let __end = __base + min(__count - __base, __crew.width());
                                    let mut __after = __base;
                                    if __round.active {
                                        let __current = __customers.at(#sorted.nth(__place));
                                        for __prior in __base..__place {
                                            let __earlier = __customers.at(#sorted.nth(__prior));
                                            if #(#overlaps)||* {
                                                __after = __prior + 1;
                                            }
                                        }
                                    }
                                    __crew.settle();
                                    let mut __completed = __base;
                                    let mut __pending = __round.active;
                                    while __completed < __end {
                                        if __pending && __after <= __completed {
                                            #apply
                                            __pending = false;
                                        }
                                        __crew.settle();
                                        __completed = __crew.minimum(select(__pending, __place, __end));
                                    }
                                }
                            }
                        }
                    },
                }
            }
            order => {
                let (first, customer) = match order {
                    Order::Ranked(sorted) => (
                        quote!(0u32),
                        quote!(__customers.claim_at(#sorted.nth(#index.first(__key) + __place))),
                    ),
                    _ => (
                        quote!(__clock.day() % max(__count, 1u32)),
                        quote!(__customers.claim(#index.own(#row.own(), __place))),
                    ),
                };
                let passes = fusion.passes(block);
                quote! {
                    #[::bad_econ_core::system(over = #entity)]
                    #[model_analysis(#analysis)]
                    #[model_context]
                    fn #name(mut #row: #supplier, __customers: #customers, #inputs) {
                        let __key = #row.id().row();
                        let __count = #index.count(__key);
                        #(
                            let mut __place = #first;
                            for _ in 0u32..__count {
                                let mut __entity = #customer;
                                #passes
                                __place = (__place + 1u32) % max(__count, 1u32);
                            }
                        )*
                    }
                }
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Transaction {
    partners: BTreeMap<Ident, Partner>,
    first: Option<Ident>,
    checks: Vec<Expr>,
    balances: BTreeMap<Ident, Account>,
    requested: Option<Expr>,
    reserves: BTreeMap<Ident, Expr>,
    rates: BTreeMap<Ident, Vec<Ident>>,
    scale: TokenStream,
    prepare: TokenStream,
    credits: TokenStream,
}

impl Transaction {
    fn partner(&mut self, body: &mut Body<'_>, target: Target) -> Result<Account> {
        let entity = &target.entity;
        let field = match &target.row {
            Expr::MethodCall(call) if call.method == "row" && call.args.is_empty() => {
                own(&call.receiver)
            }
            _ => None,
        }
        .filter(|field| {
            body.model
                .links
                .get(&body.owner)
                .and_then(|links| links.get(*field))
                == Some(entity)
        })
        .ok_or_else(|| {
            Error::new_spanned(
                &target.row,
                "debit a partner through self.link.row() with a Ref to its population",
            )
        })?;
        let participants = target.participants()?;
        let row = format_ident!("__partner_{}", snake(entity));
        match self.partners.get(entity) {
            Some(previous) if &previous.field != field => Err(Error::new_spanned(
                field,
                "use a single debit link per partner population",
            ))?,
            Some(_) => (),
            None if entity == &body.owner || body.inputs.contains(&participants) => {
                Err(Error::new_spanned(
                    entity,
                    "debit a separate partner population in one transaction per rule",
                ))?;
            }
            None => {
                let table = participants.binding();
                body.inputs.insert(participants);
                let partition = Input::Partition {
                    entity: body.owner.clone(),
                    column: field.clone(),
                };
                let index = partition.binding();
                body.inputs.insert(partition);
                body.inputs.insert(Input::Clock);
                self.first.get_or_insert_with(|| entity.clone());
                self.partners.insert(
                    entity.clone(),
                    Partner {
                        field: field.clone(),
                        table,
                        row: row.clone(),
                        index,
                    },
                );
            }
        }
        Ok(Account {
            entity: target.entity,
            row,
            column: target.column,
        })
    }

    fn transfer(&mut self, body: &mut Body<'_>, call: &ExprMethodCall, pos: usize) -> Result<()> {
        let account = match own(&call.receiver) {
            Some(column) => Account {
                entity: body.owner.clone(),
                row: parse_quote!(__entity),
                column: column.clone(),
            },
            None => {
                let target = body.target(&call.receiver).ok_or_else(|| {
                    Error::new_spanned(&call.receiver, "expected a conserved stock")
                })?;
                self.partner(body, target)?
            }
        };
        let destination = match &call.args[0] {
            Expr::Reference(reference) if reference.mutability.is_some() => Some(&*reference.expr),
            _ => None,
        }
        .ok_or_else(|| Error::new_spanned(call, "use &mut destination.field"))?;
        let quantity = body.model.stock(&account.entity, &account.column)?;
        let amount = format_ident!("__amount_{pos}");
        let value = &call.args[1];
        let receiving = match own(destination) {
            Some(column) => {
                let add = format_ident!("add_{column}");
                self.credits.extend(quote!(__entity.#add(#amount);));
                body.model.stock(&body.owner, column)?
            }
            None => {
                let mut target = body.target(destination).ok_or_else(|| {
                    Error::new_spanned(destination, "expected a destination stock")
                })?;
                let to = format_ident!("__destination_{pos}");
                let key = std::mem::replace(&mut target.row, parse_quote!(#to));
                if !Reads::accepts(&key) {
                    Err(Error::new_spanned(&key, "a destination must be read-only"))?;
                }
                let receiving = body.model.stock(&target.entity, &target.column)?;
                let give = target.contribute(&mut body.inputs, parse_quote!(#amount))?;
                self.prepare.extend(quote!(let #to = #key;));
                self.credits.extend(quote!(#give;));
                receiving
            }
        };
        if receiving != quantity {
            Err(Error::new_spanned(
                destination,
                format!("expected a deposit of {quantity}, found {receiving}"),
            ))?;
        }
        let available = format_ident!("{}_{}_left", account.row, account.column);
        match &self.requested {
            Some(_) => {
                let width = &body.model.account(&account.entity, &account.column)?.width;
                let rate = format_ident!("__rate_{pos}");
                self.rates
                    .entry(available.clone())
                    .or_default()
                    .push(rate.clone());
                self.prepare.extend(quote!(let #rate: #width = #value;));
                self.scale.extend(quote! {
                    let #amount = ((#rate as u64) * (__lots as u64)) as #width;
                    #available -= #amount;
                });
            }
            None => self.prepare.extend(quote! {
                let #amount = #value;
                __accepted = __accepted && #available >= #amount;
                #available -= min(#available, #amount);
            }),
        }
        self.balances.entry(available.clone()).or_insert(account);
        Ok(())
    }

    pub fn plan(mut self, body: &mut Body<'_>, call: &ExprMethodCall) -> Result<Expr> {
        let batch = call.method != "transaction";
        let ranked = matches!(
            call.method.to_string().as_str(),
            "batch_transaction_by" | "batch_lots_by"
        );
        if matches!(
            call.method.to_string().as_str(),
            "batch_lots" | "batch_lots_by"
        ) {
            let request = call
                .args
                .first()
                .filter(|expr| Reads::accepts(expr))
                .ok_or_else(|| {
                    Error::new_spanned(call, "supply the maximum lot count before the transaction")
                })?;
            self.requested = Some(request.clone());
        }
        let priority = match ranked {
            true => Some(
                call.args
                    .get(usize::from(self.requested.is_some()))
                    .and_then(own)
                    .cloned()
                    .ok_or_else(|| {
                        Error::new_spanned(call, "order by a priority field on self, lowest first")
                    })?,
            ),
            false => None,
        };
        let block = match call.args.last() {
            Some(Expr::Closure(action))
                if call.args.len()
                    == 1 + usize::from(self.requested.is_some()) + usize::from(ranked)
                    && action.inputs.is_empty()
                    && body.loops == 0 =>
            {
                match &*action.body {
                    Expr::Block(block) => Some(&block.block),
                    _ => None,
                }
            }
            _ => None,
        }
        .ok_or_else(|| {
            Error::new_spanned(call, "use self.transaction(|| { ... }) outside loops")
        })?;
        let mut floors = Vec::new();
        for (pos, stmt) in block.stmts.iter().enumerate() {
            match stmt {
                Stmt::Expr(Expr::Call(check), _)
                    if named(&check.func, "require")
                        && check.args.len() == 1
                        && Reads::accepts(&check.args[0]) =>
                {
                    self.checks.push(check.args[0].clone());
                }
                Stmt::Expr(Expr::Call(reserve), _)
                    if named(&reserve.func, "reserve")
                        && reserve.args.len() == 2
                        && Reads::accepts(&reserve.args[1]) =>
                {
                    floors.push(reserve);
                }
                Stmt::Expr(Expr::MethodCall(transfer), _)
                    if transfer.method == "transfer"
                        && transfer.args.len() == 2
                        && Reads::accepts(&transfer.args[1]) =>
                {
                    self.transfer(body, transfer, pos)?;
                }
                _ => Err(Error::new_spanned(
                    stmt,
                    "transactions take require(condition) and transfers with read-only amounts",
                ))?,
            }
        }
        for reserve in floors {
            let source = &reserve.args[0];
            let key = match own(source) {
                Some(field) => format_ident!("__entity_{field}_left"),
                None => {
                    let target = body
                        .target(source)
                        .filter(|target| self.partners.contains_key(&target.entity))
                        .ok_or_else(|| Error::new_spanned(source, "reserve a debited stock"))?;
                    let account = self.partner(body, target)?;
                    format_ident!("{}_{}_left", account.row, account.column)
                }
            };
            if self.reserves.insert(key, reserve.args[1].clone()).is_some() {
                Err(Error::new_spanned(reserve, "reserve each balance once"))?;
            }
        }
        if self.balances.is_empty() {
            Err(Error::new_spanned(
                block,
                "a transaction needs at least one transfer",
            ))?;
        }
        let Self {
            mut partners,
            mut reserves,
            first,
            checks,
            balances,
            requested,
            rates,
            scale,
            prepare,
            credits,
            ..
        } = self;
        if batch {
            let (entity, partner) = first
                .and_then(|name| partners.remove_entry(&name))
                .filter(|_| body.batch.is_none())
                .ok_or_else(|| {
                    Error::new_spanned(
                        call,
                        "a batch requires a partner population and one batch per rule",
                    )
                })?;
            let order = match priority {
                Some(key) => {
                    let sorted = Input::Sorted {
                        entity: body.owner.clone(),
                        column: if partners.is_empty() {
                            partner.field.clone()
                        } else {
                            key.clone()
                        },
                        tie: partners.is_empty().then_some(key),
                    };
                    let name = sorted.binding();
                    body.inputs.insert(sorted);
                    match partners.is_empty() {
                        true => Order::Ranked(name),
                        false => Order::Shared(name),
                    }
                }
                None => Order::Rotate,
            };
            match order {
                Order::Shared(_) => {
                    for supplier in std::iter::once(&partner).chain(partners.values()) {
                        body.inputs.remove(&Input::Partition {
                            entity: body.owner.clone(),
                            column: supplier.field.clone(),
                        });
                    }
                }
                _ => {
                    body.inputs.remove(&Input::Participants(entity.clone()));
                }
            }
            body.batch = Some(Batch {
                order,
                entity,
                partner,
                additional: std::mem::take(&mut partners),
            });
        }
        let participants = match &body.batch {
            Some(driver) if matches!(driver.order, Order::Shared(_)) => Vec::new(),
            Some(driver) if batch => driver
                .additional
                .values()
                .map(|partner| partner.assign(&driver.partner, &body.owner))
                .collect::<Vec<_>>(),
            _ => partners
                .values()
                .map(|partner| partner.reserve(&body.owner, partners.len()))
                .collect(),
        };
        let mut opening = TokenStream::new();
        let mut debits = TokenStream::new();
        for (balance, account) in balances {
            let Account { row, column, .. } = account;
            let set = format_ident!("set_{column}");
            match reserves.remove(&balance) {
                None => {
                    opening.extend(quote!(let mut #balance = #row.#column();));
                    debits.extend(quote!(#row.#set(#balance);));
                }
                Some(floor) => {
                    let saved = format_ident!("{balance}_reserved");
                    opening.extend(quote! {
                        let mut #balance = #row.#column();
                        let #saved = min(#balance, #floor);
                        #balance -= #saved;
                    });
                    debits.extend(quote!(#row.#set(#balance + #saved);));
                }
            }
        }
        if let Some(unused) = reserves.values().next() {
            Err(Error::new_spanned(
                unused,
                "reserve only a balance debited by this transaction",
            ))?;
        }
        let limits = rates.iter().map(|(balance, rates)| {
            quote! {
                let mut __per_lot = 0u64;
                #(
                    let __next = __per_lot + (#rates as u64);
                    __accepted = __accepted && __next >= __per_lot;
                    __per_lot = __next;
                )*
                if __per_lot > 0u64 {
                    __lots = min(__lots as u64, (#balance as u64) / max(__per_lot, 1u64)) as u32;
                }
            }
        });
        let volume = requested.as_ref().map(|maximum| {
            quote! {
                let mut __lots = 0u32;
                __lots += #maximum;
            }
        });
        let outcome = match requested {
            Some(_) => quote!(select(__accepted, __lots, 0u32)),
            None => quote!(__accepted),
        };
        Ok(parse_quote!({
            #volume
            let mut __accepted = true;
            #(#participants)*
            #(__accepted = __accepted && (#checks);)*
            if __accepted {
                #opening
                #prepare
                #(#limits)*
                if __accepted {
                    #scale
                    #debits
                    #credits
                }
            }
            #outcome
        }))
    }
}
