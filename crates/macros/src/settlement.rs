use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::BTreeMap;
use syn::{Block, Error, Expr, ExprMethodCall, ImplItem, Item, Member, Result, Stmt};

#[derive(Clone, Eq, PartialEq, Ord, PartialOrd)]
struct Term {
    asset: String,
    amount: String,
}

#[derive(Default)]
struct Equation {
    coefficients: BTreeMap<Term, i32>,
    implicit: Option<syn::Ident>,
}

impl Equation {
    fn block(&mut self, block: &mut Block, scope: Scope) -> Result<()> {
        block
            .stmts
            .iter_mut()
            .try_for_each(|statement| match statement {
                Stmt::Expr(Expr::MethodCall(call), Some(_)) if call.attrs.is_empty() => {
                    self.post(call, scope)
                }
                _ => Err(Error::new_spanned(
                    statement,
                    "a settlement must contain only unconditional ledger entries",
                )),
            })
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
            .map(|arg| scope.symbol(arg))
            .collect::<Result<Vec<_>>>()?;
        let mut terms = Vec::new();
        scope.amount(quantity, sign, &mut terms)?;
        for (amount, coefficient) in terms {
            self.entry(column, &keys, &amount, coefficient, &receiver, call)?;
        }
        match column {
            "used" | "rental_income" | "business_revenue" | "purchased" | "transit"
            | "unscaled_produced" | "pipeline" => (),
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
            ("public_revenue", []) => self.add("public accounts", amount, -sign),
            ("poor_relief" | "public_wages", []) => self.add("public accounts", amount, sign),
            (
                "stock" | "inventory" | "goods_used" | "goods_transit" | "goods_consumed"
                | "consumed",
                [good],
            ) => self.add(&format!("goods[{good}]"), amount, sign),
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
                "used" | "rent_treasury" | "rental_income" | "business_revenue" | "purchased"
                | "transit" | "unscaled_produced",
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
                call.func = syn::parse_quote!(::bad_econ_compute::storage::words::minus);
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
    let mut equation = Equation {
        implicit: syn::parse2::<Option<syn::Ident>>(arguments)?,
        ..Equation::default()
    };
    match &mut item {
        Item::Fn(function) => equation.block(&mut function.block, Scope::Parameter),
        Item::Impl(record) => record.items.iter_mut().try_for_each(|part| match part {
            ImplItem::Fn(method) if method.attrs.is_empty() && matches!(method.sig.receiver(), Some(receiver) if receiver.reference.is_some() && receiver.mutability.is_none()) => equation.block(&mut method.block, Scope::Record),
            _ => Err(Error::new_spanned(part, "expected an unconditional settlement role")),
        }),
        _ => Err(Error::new_spanned(&item, "expected a settlement function or a transaction implementation")),
    }?;
    let residuals = equation
        .coefficients
        .iter()
        .filter(|(_, coefficient)| **coefficient != 0)
        .map(|(term, coefficient)| format!("{} {coefficient:+} * {}", term.asset, term.amount))
        .collect::<Vec<_>>();
    match (equation.coefficients.is_empty(), residuals.is_empty()) {
        (false, true) => Ok(quote!(#[cube] #item)),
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
