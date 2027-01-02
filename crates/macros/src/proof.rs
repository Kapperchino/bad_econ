use proc_macro2::TokenStream;
use quote::quote;
use std::collections::BTreeMap;
use syn::{
    BinOp, Error, Expr, FnArg, Ident, ItemFn, Member, Pat, Result, Stmt, Token, Type,
    ext::IdentExt, parse::Parser, parse_quote, punctuated::Punctuated,
};

#[derive(Clone, Default, Eq, PartialEq, Ord, PartialOrd)]
struct Sum(BTreeMap<String, i64>);

impl Sum {
    fn variable(name: &Ident) -> Self {
        Self(BTreeMap::from([(name.unraw().to_string(), 1)]))
    }

    fn combine(&self, other: &Self, sign: i64) -> Result<Self> {
        let mut terms = self.0.clone();
        for (name, value) in &other.0 {
            let coefficient = terms.entry(name.clone()).or_default();
            *coefficient = sign
                .checked_mul(*value)
                .and_then(|term| coefficient.checked_add(term))
                .ok_or_else(|| {
                    Error::new(
                        proc_macro2::Span::call_site(),
                        "proof coefficient exceeds i64",
                    )
                })?;
        }
        terms.retain(|_, term| *term != 0);
        Ok(Self(terms))
    }

    fn product(&self, other: &Self) -> Result<Self> {
        let mut product = Self::default();
        for (left, a) in &self.0 {
            for (right, b) in &other.0 {
                let mut factors = left.split('*').chain(right.split('*')).collect::<Vec<_>>();
                factors.sort_unstable();
                let term = product.0.entry(factors.join("*")).or_default();
                *term = a
                    .checked_mul(*b)
                    .and_then(|value| term.checked_add(value))
                    .ok_or_else(|| {
                        Error::new(proc_macro2::Span::call_site(), "proof product exceeds i64")
                    })?;
            }
        }
        product.0.retain(|_, term| *term != 0);
        Ok(product)
    }

    fn nonnegative(&self) -> bool {
        self.0.values().all(|value| *value >= 0)
    }
}

struct Prefix {
    weight: Sum,
    amount: Sum,
    total: Sum,
    reached: Sum,
}

struct Capacity {
    resource: Sum,
    rate: Sum,
    count: Sum,
}

#[derive(Default)]
struct Proof {
    values: BTreeMap<String, Sum>,
    bounds: Vec<Sum>,
    limits: BTreeMap<Sum, std::collections::BTreeSet<Sum>>,
    prefixes: Vec<Prefix>,
    words: std::collections::BTreeSet<String>,
    capacities: Vec<Capacity>,
    control: Option<Ident>,
    faults: Option<Ident>,
}

fn name(expr: &Expr) -> Result<&Ident> {
    match expr {
        Expr::Path(path) if path.attrs.is_empty() && path.path.get_ident().is_some() => {
            Ok(&path.path.segments[0].ident)
        }
        _ => Err(Error::new_spanned(
            expr,
            "expected a single immutable value",
        )),
    }
}

fn binding(pattern: &Pat) -> Result<&Ident> {
    match pattern {
        Pat::Ident(binding)
            if binding.attrs.is_empty()
                && binding.by_ref.is_none()
                && binding.mutability.is_none()
                && binding.subpat.is_none() =>
        {
            Ok(&binding.ident)
        }
        _ => Err(Error::new_spanned(pattern, "expected an immutable name")),
    }
}

impl Proof {
    fn parameter(&mut self, arg: &mut FnArg) -> Result<()> {
        match arg {
            FnArg::Typed(input) if input.attrs.is_empty() => {
                let id = binding(&input.pat)?;
                match &*input.ty {
                    Type::Path(ty) if ty.path.is_ident("u32") => {
                        self.words.insert(id.unraw().to_string());
                        self.bind(id, Sum::variable(id))
                    }
                    Type::Path(ty) if ty.path.is_ident("Ticks") => {
                        *input.ty = parse_quote!(::bad_econ_core::Ticks);
                        self.bind(id, Sum::variable(id))
                    }
                    ty if *ty == parse_quote!(&mut [u32]) && self.control.is_none() => {
                        self.control = Some(id.clone());
                        Ok(())
                    }
                    ty if *ty == parse_quote!(&mut KernelFaults) && self.faults.is_none() => {
                        *input.ty =
                            parse_quote!(&mut bad_econ_compute::storage::flags::KernelFaults);
                        self.faults = Some(id.clone());
                        Ok(())
                    }
                    _ => Err(Error::new_spanned(
                        input,
                        "expected Ticks, u32, a fault accumulator or a fault buffer",
                    )),
                }
            }
            _ => Err(Error::new_spanned(arg, "expected a proof parameter")),
        }
    }

    fn bind(&mut self, id: &Ident, value: Sum) -> Result<()> {
        match self.values.insert(id.unraw().to_string(), value.clone()) {
            None if self
                .control
                .as_ref()
                .is_none_or(|control| control.unraw() != id.unraw())
                && self
                    .faults
                    .as_ref()
                    .is_none_or(|faults| faults.unraw() != id.unraw()) =>
            {
                self.bounds.push(value);
                Ok(())
            }
            _ => Err(Error::new_spanned(
                id,
                "a proof binding cannot shadow another value",
            )),
        }
    }

    fn lookup(&self, expr: &Expr) -> Result<Sum> {
        let id = name(expr)?;
        self.values
            .get(&id.unraw().to_string())
            .cloned()
            .ok_or_else(|| Error::new_spanned(id, "unknown tick value in proof"))
    }

    fn limited_by(&mut self, value: &Sum, limit: Sum) -> Result<()> {
        let mut limits = self.limits.get(&limit).cloned().unwrap_or_default();
        limits.insert(limit);
        let known = self.limits.entry(value.clone()).or_default();
        for cap in limits {
            if known.insert(cap.clone()) {
                self.bounds.push(cap.combine(value, -1)?);
            }
        }
        Ok(())
    }

    fn holds(&self, lower: &Sum, upper: &Sum) -> Result<bool> {
        let difference = upper.combine(lower, -1)?;
        let direct = difference.nonnegative() || self.bounds.contains(&difference);
        match direct {
            true => Ok(true),
            false => self.bounds.iter().try_fold(false, |found, bound| {
                let rest = difference.combine(bound, -1)?;
                Ok(found || rest.nonnegative() || self.bounds.contains(&rest))
            }),
        }
    }

    fn fits(&self, sum: &Sum) -> Result<bool> {
        let upper = sum.0.iter().fold(0u128, |bound, (symbol, coefficient)| {
            let limit = match self.words.contains(symbol) {
                true => u32::MAX as u128,
                false => u64::MAX as u128,
            };
            bound.saturating_add(limit * (*coefficient).max(0) as u128)
        });
        match upper <= u64::MAX as u128 {
            true => Ok(true),
            false => self
                .values
                .values()
                .try_fold(false, |fits, cap| Ok(fits || self.holds(sum, cap)?)),
        }
    }

    fn operation(&mut self, id: &Ident, expr: &mut Expr) -> Result<Sum> {
        let call = match expr {
            Expr::Call(call) if call.attrs.is_empty() => Ok(call),
            _ => Err(Error::new_spanned(
                &*expr,
                "expected a checked arithmetic operation",
            )),
        }?;
        let op = name(&call.func)?.to_string();
        let args = call.args.iter().collect::<Vec<_>>();
        let result = Sum::variable(id);
        match (op.as_str(), args.as_slice()) {
            ("plus", [a, b]) => {
                let sum = self.lookup(a)?.combine(&self.lookup(b)?, 1)?;
                if !self.fits(&sum)? {
                    Err(Error::new_spanned(
                        &*call,
                        "unproved addition: result can overflow",
                    ))?;
                }
                *expr = parse_quote!(bad_econ_compute::storage::words::plus(#a, #b).value);
                Ok(sum)
            }
            ("widen", [word]) => {
                let value = self.lookup(word)?;
                *expr = parse_quote!(bad_econ_compute::storage::words::ticks(#word, 0));
                Ok(value)
            }
            ("capped", [available]) => {
                self.limited_by(&result, self.lookup(available)?)?;
                self.words.insert(id.unraw().to_string());
                *call.func = parse_quote!(::bad_econ_core::proof::capped);
                Ok(result)
            }
            ("capacity" | "wide_capacity", [resource, rate]) => {
                self.capacities.push(Capacity {
                    resource: self.lookup(resource)?,
                    rate: self.lookup(rate)?,
                    count: result.clone(),
                });
                self.words.insert(id.unraw().to_string());
                *call.func = match op.as_str() {
                    "capacity" => parse_quote!(::bad_econ_core::proof::capacity),
                    _ => parse_quote!(::bad_econ_core::proof::wide_capacity),
                };
                Ok(result)
            }
            ("product" | "scaled", [a, b]) => {
                let count = self.lookup(a)?;
                let rate = self.lookup(b)?;
                let value = count.product(&rate)?;
                let mut bounded = false;
                for limit in &self.capacities {
                    if self.holds(&rate, &limit.rate)? && self.holds(&count, &limit.count)? {
                        self.bounds.push(limit.resource.combine(&value, -1)?);
                        bounded = true;
                    }
                }
                match op.as_str() {
                    "product" => {
                        *call.func = parse_quote!(bad_econ_compute::storage::words::times32)
                    }
                    _ => {
                        if !bounded {
                            Err(Error::new_spanned(
                                &*call,
                                "unproved product: count can exceed capacity",
                            ))?;
                        }
                        *expr = parse_quote!(bad_econ_compute::storage::words::times(#b, #a).value);
                    }
                }
                Ok(value)
            }
            ("minimum" | "funded" | "least", [a, b]) => {
                for limit in [a, b] {
                    self.limited_by(&result, self.lookup(limit)?)?;
                }
                *call.func = match op.as_str() {
                    "least" => {
                        self.words.insert(id.unraw().to_string());
                        parse_quote!(::bad_econ_core::proof::least)
                    }
                    "minimum" => {
                        parse_quote!(bad_econ_compute::storage::words::minimum)
                    }
                    _ => parse_quote!(::bad_econ_core::proof::funded),
                };
                Ok(result)
            }
            ("prefix", [weight, amount, total]) => {
                let weight = self.lookup(weight)?;
                let amount = self.lookup(amount)?;
                let total = self.lookup(total)?;
                if !self.holds(&weight, &total)? {
                    Err(Error::new_spanned(
                        &*call,
                        "prefix weight can exceed the total",
                    ))?;
                }
                for earlier in &self.prefixes {
                    if earlier.amount == amount
                        && earlier.total == total
                        && self.holds(&earlier.weight, &weight)?
                    {
                        self.bounds.push(result.combine(&earlier.reached, -1)?);
                    }
                }
                self.limited_by(&result, amount.clone())?;
                self.prefixes.push(Prefix {
                    weight,
                    amount,
                    total,
                    reached: result.clone(),
                });
                *call.func = parse_quote!(::bad_econ_core::proof::prefix);
                Ok(result)
            }
            ("minus", [a, b]) => {
                let from = self.lookup(a)?;
                let taken = self.lookup(b)?;
                if !self.holds(&taken, &from)? {
                    Err(Error::new_spanned(
                        &*call,
                        "unproved subtraction: amount can exceed balance",
                    ))?;
                }
                *call.func = parse_quote!(bad_econ_compute::storage::words::minus);
                from.combine(&taken, -1)
            }
            ("accumulate", [a, b, faults]) if self.faults.as_ref() == Some(name(faults)?) => {
                let sum = self.lookup(a)?.combine(&self.lookup(b)?, 1)?;
                *expr = parse_quote!(bad_econ_compute::storage::words::plus(#a, #b).accumulate(#faults));
                Ok(sum)
            }
            ("checked_add", [a, b]) => {
                let sum = self.lookup(a)?.combine(&self.lookup(b)?, 1)?;
                *expr = parse_quote!(::bad_econ_core::fault::checked(bad_econ_compute::storage::words::plus(#a,#b)));
                Ok(sum)
            }
            ("checked_sub", [a, b, fault]) => {
                let difference = self.lookup(a)?.combine(&self.lookup(b)?, -1)?;
                let kind = name(fault)?;
                *expr = parse_quote!(::bad_econ_core::fault::subtract::<#kind>(#a,#b));
                Ok(difference)
            }
            ("checked_add", [a, b, buffer]) if self.control.as_ref() == Some(name(buffer)?) => {
                let sum = self.lookup(a)?.combine(&self.lookup(b)?, 1)?;
                *call.func = parse_quote!(::bad_econ_core::proof::checked_add);
                Ok(sum)
            }
            ("checked_sub", [a, b, buffer, fault])
                if self.control.as_ref() == Some(name(buffer)?) =>
            {
                let difference = self.lookup(a)?.combine(&self.lookup(b)?, -1)?;
                let flag = name(fault)?;
                *expr = parse_quote!(::bad_econ_core::proof::checked_sub(#a, #b, #buffer,
                    comptime!(bad_econ_compute::storage::flags::FaultFlags::#flag)));
                Ok(difference)
            }
            _ => Err(Error::new_spanned(
                call,
                "unsupported proof operation or arguments",
            )),
        }
    }

    fn statement(&mut self, statement: &mut Stmt) -> Result<()> {
        match statement {
            Stmt::Local(local) if local.attrs.is_empty() => {
                let id = binding(&local.pat)?;
                let init = local
                    .init
                    .as_mut()
                    .filter(|init| init.diverge.is_none())
                    .ok_or_else(|| Error::new_spanned(id, "missing proof expression"))?;
                let value = self.operation(id, &mut init.expr)?;
                self.bind(id, value)
            }
            _ => Err(Error::new_spanned(
                statement,
                "proofs require straight-line immutable bindings",
            )),
        }
    }

    fn output(&mut self, statement: &Stmt) -> Result<()> {
        match statement {
            Stmt::Expr(Expr::Struct(result), None)
                if result.attrs.is_empty() && result.rest.is_none() =>
            {
                for field in &result.fields {
                    match &field.member {
                        Member::Named(id) if field.attrs.is_empty() => {
                            let value = self.lookup(&field.expr)?;
                            self.values.insert(format!("result.{id}"), value);
                        }
                        _ => Err(Error::new_spanned(
                            field,
                            "expected an unconditional named result",
                        ))?,
                    }
                }
                Ok(())
            }
            _ => Err(Error::new_spanned(
                statement,
                "a proven function must return a named record",
            )),
        }
    }

    fn sum(&self, expr: &Expr) -> Result<Sum> {
        match expr {
            Expr::Paren(paren) => self.sum(&paren.expr),
            Expr::Binary(add) if matches!(add.op, BinOp::Add(_)) => {
                self.sum(&add.left)?.combine(&self.sum(&add.right)?, 1)
            }
            Expr::Binary(product) if matches!(product.op, BinOp::Mul(_)) => {
                self.sum(&product.left)?.product(&self.sum(&product.right)?)
            }
            Expr::Field(field) if name(&field.base)? == "result" => {
                let key = &field.member;
                self.values
                    .get(&format!("result.{}", quote!(#key)))
                    .cloned()
                    .ok_or_else(|| Error::new_spanned(field, "unknown result field"))
            }
            _ => self.lookup(expr),
        }
    }

    fn prove(&self, claim: &Expr) -> Result<()> {
        let holds = match claim {
            Expr::Binary(test) => {
                let left = self.sum(&test.left)?;
                let right = self.sum(&test.right)?;
                match test.op {
                    BinOp::Eq(_) => left == right,
                    BinOp::Le(_) => self.holds(&left, &right)?,
                    BinOp::Ge(_) => self.holds(&right, &left)?,
                    _ => false,
                }
            }
            _ => false,
        };
        match holds {
            true => Ok(()),
            false => Err(Error::new_spanned(
                claim,
                "cannot prove this settlement invariant",
            )),
        }
    }
}

pub fn expand(arguments: TokenStream, item: TokenStream) -> Result<TokenStream> {
    let claims = Punctuated::<Expr, Token![,]>::parse_terminated.parse2(arguments)?;
    let mut function = syn::parse2::<ItemFn>(item)?;
    let mut proof = Proof::default();
    if claims.is_empty() {
        Err(Error::new_spanned(
            &function.sig,
            "a proof needs at least one invariant",
        ))?;
    }
    function
        .sig
        .inputs
        .iter_mut()
        .try_for_each(|arg| proof.parameter(arg))?;
    let (output, steps) = function
        .block
        .stmts
        .split_last_mut()
        .ok_or_else(|| Error::new_spanned(&function.sig, "missing calculation"))?;
    steps
        .iter_mut()
        .try_for_each(|step| proof.statement(step))?;
    proof.output(output)?;
    claims.iter().try_for_each(|claim| proof.prove(claim))?;
    Ok(quote!(#[device_fn] #function))
}
