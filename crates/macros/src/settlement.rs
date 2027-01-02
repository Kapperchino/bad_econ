use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::BTreeMap;
use syn::{Block, Error, Expr, ExprMethodCall, ImplItem, Item, Member, Result, Stmt};

#[derive(Clone, Eq, PartialEq, Ord, PartialOrd)]
struct Term {
    asset: String,
    amount: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Unit {
    Cash,
    Goods,
    People,
    Homes,
    Minutes,
}

impl Unit {
    fn for_column(column: &str) -> Option<Self> {
        match column {
            "living_members" | "ages" | "female_ages" | "recovering_mothers" => Some(Self::People),
            "time" | "crew_minutes" | "research_minutes" | "cartage_minutes" | "hours" => {
                Some(Self::Minutes)
            }
            "housing_available" => Some(Self::Homes),
            "stock" | "inventory" | "goods_used" | "goods_consumed" | "consumed" | "transit"
            | "goods_transit" | "shipments" | "awaiting_cartage" | "road_freight" | "produced"
            | "pipeline" | "household_output" | "used" | "purchased" | "unscaled_produced" => {
                Some(Self::Goods)
            }
            "share" => None,
            _ => Some(Self::Cash),
        }
    }
}

#[derive(Clone, Default)]
struct Equation {
    coefficients: BTreeMap<Term, i32>,
    units: BTreeMap<String, Unit>,
    implicit: Option<syn::Ident>,
    role: String,
}

impl Equation {
    fn record_unit(
        &mut self,
        amount: String,
        unit: Unit,
        site: impl quote::ToTokens,
    ) -> Result<()> {
        match self.units.insert(amount.clone(), unit) {
            Some(previous) if previous != unit => Err(Error::new_spanned(
                site,
                format!("incompatible units for settlement amount {amount}"),
            )),
            _ => Ok(()),
        }
    }

    fn collection(&mut self, block: &mut Block) -> Result<()> {
        let entries = match block.stmts.split_first_mut() {
            Some((Stmt::Local(local), entries)) if local.attrs.is_empty() => {
                self.collect(local)?;
                entries
            }
            _ => Err(Error::new_spanned(
                block,
                "collect the incoming payment before crediting the row",
            ))?,
        };
        self.entries(entries, Scope::Parameter)
    }

    fn entries(&mut self, statements: &mut [Stmt], scope: Scope) -> Result<()> {
        statements
            .iter_mut()
            .try_for_each(|statement| match statement {
                Stmt::Expr(Expr::MethodCall(call), Some(_)) if call.attrs.is_empty() => {
                    self.post(call, scope)
                }
                Stmt::Expr(Expr::If(branch), _)
                    if branch.attrs.is_empty() && branch.else_branch.is_some() =>
                {
                    self.alternatives(branch, scope)
                }
                _ => Err(Error::new_spanned(
                    statement,
                    "a settlement must contain only unconditional ledger entries",
                )),
            })
    }

    fn collect(&mut self, local: &mut syn::Local) -> Result<()> {
        let init = local
            .init
            .as_mut()
            .filter(|init| init.diverge.is_none())
            .ok_or_else(|| {
                Error::new_spanned(&local.pat, "expected a payment from the incoming tally")
            })?;
        match (&local.pat, &mut *init.expr) {
            (syn::Pat::Ident(binding), Expr::MethodCall(call))
                if binding.attrs.is_empty()
                    && binding.mutability.is_none()
                    && binding.by_ref.is_none()
                    && binding.subpat.is_none()
                    && call.attrs.is_empty()
                    && call.method == "payment"
                    && call.args.len() == 1 =>
            {
                match Scope::Parameter.symbol(&call.receiver)?.as_str() {
                    "self" => Ok(()),
                    _ => Err(Error::new_spanned(
                        &call.receiver,
                        "read the payment from this route",
                    )),
                }?;
                Scope::Parameter.symbol(&call.args[0])?;
                call.method = format_ident!("post_payment");
                self.record_unit(binding.ident.to_string(), Unit::Cash, &binding.ident)?;
                self.add("cash", &binding.ident.to_string(), -1);
                Ok(())
            }
            _ => Err(Error::new_spanned(
                local,
                "only immutable incoming payments can be bound in a settlement",
            )),
        }
    }

    fn alternatives(&mut self, branch: &mut syn::ExprIf, scope: Scope) -> Result<()> {
        let (_, otherwise) = branch
            .else_branch
            .as_mut()
            .ok_or_else(|| Error::new_spanned(&branch.cond, "missing settlement alternative"))?;
        match (&*branch.cond, &mut **otherwise) {
            (Expr::Binary(test), Expr::Block(other))
                if matches!(test.op, syn::BinOp::Eq(_))
                    && matches!(&*test.left, Expr::Path(path) if path.path.get_ident().is_some())
                    && matches!(&*test.right, Expr::Lit(_))
                    && other.attrs.is_empty()
                    && other.label.is_none() =>
            {
                let mut alternative = self.clone();
                self.entries(&mut branch.then_branch.stmts, scope)?;
                alternative.entries(&mut other.block.stmts, scope)?;
                match self.residuals().eq(alternative.residuals()) {
                    true => alternative
                        .units
                        .into_iter()
                        .try_for_each(|(amount, unit)| self.record_unit(amount, unit, &*branch)),
                    false => Err(Error::new_spanned(
                        branch,
                        "settlement alternatives must balance identically",
                    )),
                }
            }
            _ => Err(Error::new_spanned(
                branch,
                "expected a parameter compared to a literal and two settlement blocks",
            )),
        }
    }

    fn residuals(&self) -> impl Iterator<Item = (&Term, &i32)> {
        self.coefficients
            .iter()
            .filter(|(_, coefficient)| **coefficient != 0)
    }

    fn post(&mut self, call: &mut ExprMethodCall, scope: Scope) -> Result<()> {
        let name = &call.method;
        let method = name.to_string();
        let (column, sign) = method
            .strip_prefix("add_")
            .map(|field| (field, 1))
            .or_else(|| method.strip_prefix("sub_").map(|field| (field, -1)))
            .ok_or_else(|| Error::new_spanned(name, "expected an additive ledger entry"))?;
        let receiver = Scope::Parameter.symbol(&call.receiver)?;
        let mut args = call.args.iter_mut();
        let quantity = args
            .next_back()
            .ok_or_else(|| Error::new_spanned(name, "missing transaction amount"))?;
        let keys = args
            .enumerate()
            .map(|(index, arg)| match (column, index) {
                ("shipments" | "awaiting_cartage", 1) => Scope::Parameter.symbol(arg),
                _ => scope.symbol(arg),
            })
            .collect::<Result<Vec<_>>>()?;
        let mut terms = Vec::new();
        scope.amount(quantity, sign, &mut terms)?;
        for (amount, coefficient) in terms {
            self.entry(column, &keys, &amount, coefficient, &receiver, call)?;
            if let Some(unit) = Unit::for_column(column) {
                self.record_unit(amount, unit, name)?;
            }
        }
        match column {
            "rental_income" | "cartage_income" | "business_revenue" | "purchased"
            | "unscaled_produced" | "pipeline" | "living_members" | "ages" | "female_ages"
            | "recovering_mothers" | "housing_available" | "time" | "crew_minutes"
            | "research_minutes" | "cartage_minutes" | "hours" => (),
            _ => call.method = format_ident!("post_{name}"),
        }
        Ok(())
    }

    fn entry(
        &mut self,
        column: &str,
        keys: &[String],
        amount: &str,
        sign: i32,
        receiver: &str,
        call: &ExprMethodCall,
    ) -> Result<()> {
        let row = format!("{}.{receiver}", self.role);
        match (column, keys) {
            (
                "cash" | "escrow" | "delivery_escrow" | "strike_fund" | "rent_pending"
                | "public_funds" | "foreign_credit" | "tax_treasury" | "charge_treasury"
                | "payroll_reserve" | "reserve" | "balance",
                [],
            ) => {
                self.add("cash", amount, sign);
                if column == "public_funds" {
                    self.add("public accounts", amount, sign);
                }
            }
            ("payment", [_]) if sign == 1 => self.add("cash", amount, sign),
            ("public_revenue", []) => self.add("public accounts", amount, -sign),
            ("poor_relief" | "public_wages", []) => self.add("public accounts", amount, sign),
            ("stock" | "inventory" | "goods_consumed" | "consumed", [good]) => {
                self.add(&format!("goods[{good}]"), amount, sign)
            }
            ("living_members" | "recovering_mothers" | "housing_available", []) => {
                self.add(column, amount, sign)
            }
            ("ages" | "female_ages", [band]) => {
                self.add(&format!("{column}[{band}]"), amount, sign)
            }
            ("goods_used", [good]) => {
                self.add(&format!("goods[{good}]"), amount, sign);
                self.add(&format!("{row}.used"), amount, -sign);
            }
            ("used", []) => self.add(&format!("{row}.used"), amount, sign),
            ("time" | "crew_minutes" | "research_minutes" | "cartage_minutes" | "hours", []) => {
                self.add(&format!("{row}.minutes"), amount, sign)
            }
            ("transit", []) => self.add(&format!("{row}.transit"), amount, sign),
            ("goods_transit", [good]) => {
                self.add(&format!("goods[{good}]"), amount, sign);
                self.add(&format!("{row}.transit"), amount, -sign);
                self.add(&format!("{row}.slots[{good}]"), amount, sign);
            }
            ("shipments" | "awaiting_cartage", [good, _]) => {
                self.add(&format!("{row}.slots[{good}]"), amount, -sign);
                if column == "awaiting_cartage" {
                    self.add(&format!("{row}.road_freight"), amount, -sign);
                }
            }
            ("road_freight", []) => self.add(&format!("{row}.road_freight"), amount, sign),
            ("consumed" | "produced" | "pipeline", []) => {
                let good = self.implicit.as_ref().ok_or_else(|| {
                    Error::new_spanned(call, "name the implicit good on the settlement")
                })?;
                self.add(
                    &format!("goods[{good}]"),
                    amount,
                    if column == "produced" { -sign } else { sign },
                );
            }
            ("share", [field]) => self.add(&format!("shared[{field}]"), amount, sign),
            ("household_output", [good]) => self.add(&format!("goods[{good}]"), amount, -sign),
            (
                "rent_treasury" | "rental_income" | "cartage_income" | "business_revenue"
                | "purchased" | "unscaled_produced",
                [],
            ) => (),
            _ => Err(Error::new_spanned(
                call,
                format!("unclassified ledger entry on {receiver}"),
            ))?,
        }
        Ok(())
    }

    fn add(&mut self, asset: &str, amount: &str, sign: i32) {
        let term = Term {
            asset: asset.to_owned(),
            amount: amount.to_owned(),
        };
        *self.coefficients.entry(term).or_default() += sign;
    }
}

#[derive(Clone, Copy)]
enum Scope {
    Parameter,
    Record,
}

impl Scope {
    fn amount(self, value: &mut Expr, sign: i32, terms: &mut Vec<(String, i32)>) -> Result<()> {
        match value {
            Expr::Call(call)
                if matches!(&*call.func, Expr::Path(path) if path.path.is_ident("minus"))
                    && call.args.len() == 2 =>
            {
                call.func = syn::parse_quote!(bad_econ_compute::storage::words::minus);
                self.amount(&mut call.args[0], sign, terms)?;
                self.amount(&mut call.args[1], -sign, terms)
            }
            _ => {
                terms.push((self.symbol(value)?, sign));
                Ok(())
            }
        }
    }

    fn symbol(self, value: &Expr) -> Result<String> {
        match (self, value) {
            (Self::Parameter, Expr::Path(path)) if path.path.get_ident().is_some() => {
                Ok(path.path.segments[0].ident.to_string())
            }
            (Self::Record, Expr::Field(field)) if matches!(&*field.base, Expr::Path(path) if path.path.is_ident("self")) => {
                match &field.member {
                    Member::Named(name) => Ok(name.to_string()),
                    _ => Err(Error::new_spanned(
                        field,
                        "expected a named transaction field",
                    )),
                }
            }
            _ => Err(Error::new_spanned(
                value,
                "use a single immutable amount or good from this transaction",
            )),
        }
    }
}

pub fn expand(arguments: TokenStream, input: TokenStream) -> Result<TokenStream> {
    let mut item = syn::parse2::<Item>(input)?;
    crate::model::calculation::lower(&mut item);
    let mut equation = Equation {
        implicit: syn::parse2::<Option<syn::Ident>>(arguments)?,
        ..Equation::default()
    };
    match &mut item {
        Item::Fn(function) => equation.entries(&mut function.block.stmts, Scope::Parameter),
        Item::Impl(record) if crate::columns::argument(&record.self_ty, "Incoming").is_some() => {
            match record.items.as_mut_slice() {
                [ImplItem::Fn(method)] if method.sig.ident == "collect" && method.attrs.is_empty() => {
                    equation.collection(&mut method.block)
                }
                _ => Err(Error::new_spanned(record, "an incoming route has one collection method")),
            }
        }
        Item::Impl(record) => record.items.iter_mut().try_for_each(|part| match part {
            ImplItem::Fn(method) if method.attrs.is_empty() && matches!(method.sig.receiver(), Some(receiver) if receiver.reference.is_some() && receiver.mutability.is_none()) => {
                equation.role = method.sig.ident.to_string();
                equation.entries(&mut method.block.stmts, Scope::Record)
            },
            _ => Err(Error::new_spanned(part, "expected an unconditional settlement role")),
        }),
        _ => Err(Error::new_spanned(&item, "expected a settlement function or a transaction implementation")),
    }?;
    let residuals = equation
        .residuals()
        .map(|(term, coefficient)| format!("{} {coefficient:+} * {}", term.asset, term.amount))
        .collect::<Vec<_>>();
    match (equation.coefficients.is_empty(), residuals.is_empty()) {
        (false, true) => Ok(quote!(#[device_fn] #item)),
        (true, _) => Err(Error::new_spanned(
            item,
            "no conserved entries in settlement",
        )),
        (_, false) => Err(Error::new_spanned(
            item,
            format!("unbalanced settlement: {}", residuals.join(", ")),
        )),
    }
}
