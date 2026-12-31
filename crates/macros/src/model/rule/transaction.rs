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

pub(super) struct Batch {
    entity: Ident,
    partner: Partner,
}

impl Batch {
    pub fn definition(
        &self,
        owner: &Ident,
        name: &Ident,
        inputs: TokenStream,
        block: &syn::Block,
    ) -> TokenStream {
        let entity = &self.entity;
        let supplier = format_ident!("{entity}Row");
        let customers = format_ident!("{owner}s");
        let Partner { index, row, .. } = &self.partner;
        quote! {
            #[::bad_econ_core::system(over = #entity)]
            fn #name(mut #row: #supplier, __customers: #customers, #inputs) {
                let __key = #row.id().row();
                let __count = #index.count(__key);
                let mut __place = __clock.day() % max(__count, 1u32);
                for _ in 0u32..__count {
                    let mut __entity = __customers.claim(#index.own(#row.own(), __place));
                    #block
                    __place = (__place + 1u32) % max(__count, 1u32);
                }
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Transaction {
    partners: BTreeMap<Ident, Partner>,
    checks: Vec<Expr>,
    balances: BTreeMap<Ident, Account>,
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
        self.balances.entry(available.clone()).or_insert(account);
        self.prepare.extend(quote! {
            let #amount = #value;
            __accepted = __accepted && #available >= #amount;
            #available -= min(#available, #amount);
        });
        Ok(())
    }

    pub fn plan(mut self, body: &mut Body<'_>, call: &ExprMethodCall) -> Result<Expr> {
        let block = match call.args.first() {
            Some(Expr::Closure(action))
                if call.args.len() == 1 && action.inputs.is_empty() && body.loops == 0 =>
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
        for (pos, stmt) in block.stmts.iter().enumerate() {
            match stmt {
                Stmt::Expr(Expr::Call(check), _)
                    if named(&check.func, "require")
                        && check.args.len() == 1
                        && Reads::accepts(&check.args[0]) =>
                {
                    self.checks.push(check.args[0].clone());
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
        if self.balances.is_empty() {
            Err(Error::new_spanned(
                block,
                "a transaction needs at least one transfer",
            ))?;
        }
        let Self {
            partners,
            checks,
            balances,
            prepare,
            credits,
            ..
        } = self;
        let mut partners = partners;
        if call.method == "batch_transaction" {
            let (entity, partner) = partners
                .pop_first()
                .filter(|_| partners.is_empty() && body.batch.is_none())
                .ok_or_else(|| {
                    Error::new_spanned(
                        call,
                        "a batch requires exactly one partner population and one batch per rule",
                    )
                })?;
            body.inputs.remove(&Input::Participants(entity.clone()));
            body.batch = Some(Batch { entity, partner });
        }
        let participants = partners
            .values()
            .map(|partner| partner.reserve(&body.owner, partners.len()));
        let mut opening = TokenStream::new();
        let mut debits = TokenStream::new();
        for (balance, account) in balances {
            let Account { row, column, .. } = account;
            let set = format_ident!("set_{column}");
            opening.extend(quote!(let mut #balance = #row.#column();));
            debits.extend(quote!(#row.#set(#balance);));
        }
        Ok(parse_quote!({
            let mut __accepted = true;
            #(#participants)*
            #(__accepted = __accepted && (#checks);)*
            if __accepted {
                #opening
                #prepare
                if __accepted {
                    #debits
                    #credits
                }
            }
            __accepted
        }))
    }
}
