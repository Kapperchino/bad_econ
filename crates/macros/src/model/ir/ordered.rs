use super::{
    Reads,
    chain::{Storage, closure},
};
use syn::{Error, Expr, ExprMethodCall, Lit, LitInt, Result};

pub(in crate::model) enum Step {
    Allocate {
        amounts: Vec<Expr>,
        total: Box<Expr>,
        weight: Expr,
    },
    Scan(Expr),
}

impl Step {
    pub fn weight(&self) -> &Expr {
        match self {
            Self::Scan(value) | Self::Allocate { weight: value, .. } => value,
        }
    }
}

#[derive(Default)]
pub(in crate::model) struct Ordered {
    pub steps: Vec<Step>,
}

impl Ordered {
    fn outputs(&self) -> usize {
        self.steps
            .iter()
            .map(|step| match step {
                Step::Scan(_) => 1,
                Step::Allocate { amounts, .. } => amounts.len(),
            })
            .sum()
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    pub fn expression(&self, arg: &Expr, storage: Storage) -> Result<Expr> {
        self.bind(arg, storage, &["__query_entry"])
    }

    pub fn bind(&self, arg: &Expr, storage: Storage, initial: &[&str]) -> Result<Expr> {
        let names = (0..self.outputs())
            .map(|i| format!("__share_{i}"))
            .collect::<Vec<_>>();
        let bindings = initial
            .iter()
            .copied()
            .chain(names.iter().map(String::as_str))
            .collect::<Vec<_>>();
        closure(arg, storage, &bindings)
    }

    pub fn push(&mut self, call: &ExprMethodCall, storage: Storage) -> Result<()> {
        let input = match (call.method.to_string().as_str(), call.args.len()) {
            ("allocate", 3) => {
                let amounts = match &call.args[0] {
                    Expr::Tuple(values) if values.elems.is_empty() => Err(Error::new_spanned(
                        values,
                        "allocate needs at least one amount",
                    ))?,
                    Expr::Tuple(values) => values.elems.iter().cloned().collect(),
                    amount => vec![amount.clone()],
                };
                let mut total = Box::new(call.args[1].clone());
                if let Expr::Lit(literal) = total.as_mut()
                    && let Lit::Int(number) = &mut literal.lit
                    && number.suffix().is_empty()
                {
                    *number = LitInt::new(&format!("{number}u64"), number.span());
                }
                let weight = self.expression(&call.args[2], storage)?;
                Ok(Step::Allocate {
                    amounts,
                    total,
                    weight,
                })
            }
            ("scan", 1) => self.expression(&call.args[0], storage).map(Step::Scan),
            _ => Err(Error::new_spanned(
                call,
                "use allocate(amount, total, weight) or scan(weight)",
            )),
        }?;
        self.steps.push(input);
        Ok(())
    }
}

pub(in crate::model) struct Range<'a> {
    pub start: &'a Expr,
    pub end: &'a Expr,
    pub limit: Option<&'a Expr>,
}

impl<'a> Range<'a> {
    fn read(expr: &'a Expr) -> Result<Self> {
        let (source, limit) = match expr {
            Expr::MethodCall(call) if call.method == "take" && call.args.len() == 1 => {
                (&*call.receiver, call.args.first())
            }
            _ => (expr, None),
        };
        let source = match source {
            Expr::Paren(paren) => &*paren.expr,
            _ => source,
        };
        match source {
            Expr::Range(range)
                if let Some(start) = &range.start
                    && let Some(end) = &range.end
                    && matches!(range.limits, syn::RangeLimits::HalfOpen(_)) =>
            {
                Ok(Self { start, end, limit })
            }
            _ => Err(Error::new_spanned(
                source,
                "use a half-open range for an ordered stage",
            )),
        }
    }
}

pub(in crate::model) struct Fallback<'a> {
    pub total: &'a Expr,
    pub weight: Expr,
}

pub(in crate::model) struct Distribution<'a> {
    pub amount: &'a Expr,
    pub claim: Expr,
    pub fallback: Option<Fallback<'a>>,
}

pub(in crate::model) struct Stages<'a> {
    pub range: Range<'a>,
    pub mapped: Option<Expr>,
    pub ordered: Ordered,
    pub distribution: Option<Distribution<'a>>,
    pub bindings: &'a syn::PatTuple,
}

impl<'a> Stages<'a> {
    pub fn parse(walk: &'a syn::ExprForLoop) -> Result<Option<Self>> {
        let mut source = &*walk.expr;
        let mut calls = Vec::new();
        while let Expr::MethodCall(call) = source
            && super::Method::of(&call.method) == super::Method::Ordered
        {
            calls.push(call);
            source = &call.receiver;
        }
        match &*walk.pat {
            syn::Pat::Tuple(bindings) if !calls.is_empty() => {
                let mapped = match source {
                    Expr::MethodCall(call) if call.method == "map" && call.args.len() == 1 => {
                        source = &call.receiver;
                        Some(Ordered::default().expression(&call.args[0], Storage::Records)?)
                    }
                    _ => None,
                };
                let range = Range::read(source)?;
                let mut ordered = Ordered::default();
                let mut calls = calls.into_iter().rev().peekable();
                while let Some(step) =
                    calls.next_if(|call| call.method == "scan" || call.method == "allocate")
                {
                    ordered.push(step, Storage::Records)?;
                }
                let distribution = match calls.next() {
                    None if bindings.elems.len() == ordered.outputs() + 1 => None,
                    Some(call)
                        if call.method == "distribute"
                            && call.args.len() == 2
                            && bindings.elems.len() == 3 =>
                    {
                        if mapped.is_some() {
                            Err(Error::new_spanned(
                                source,
                                "map the distribution weight inside distribute",
                            ))?;
                        }
                        let claim = ordered.expression(&call.args[1], Storage::Records)?;
                        let fallback = match calls.next() {
                            None => None,
                            Some(alt)
                                if alt.method == "or_else"
                                    && alt.args.len() == 2
                                    && calls.next().is_none() =>
                            {
                                Some(Fallback {
                                    total: &alt.args[0],
                                    weight: Ordered::default()
                                        .expression(&alt.args[1], Storage::Records)?,
                                })
                            }
                            Some(other) => Err(Error::new_spanned(
                                other,
                                "follow distribute with a single or_else(total, weight)",
                            ))?,
                        };
                        Some(Distribution {
                            amount: &call.args[0],
                            claim,
                            fallback,
                        })
                    }
                    _ => Err(Error::new_spanned(
                        bindings,
                        "bind the row and each scan result, or (row, share, total) for distribute",
                    ))?,
                };
                let stages = Self {
                    range,
                    mapped,
                    ordered,
                    distribution,
                    bindings,
                };
                stages.reads()?;
                Ok(Some(stages))
            }
            _ => Ok(None),
        }
    }

    fn reads(&self) -> Result<()> {
        let mut reads = Reads::default();
        reads.ordered(&self.ordered)?;
        let range = &self.range;
        for expr in [
            Some(range.start),
            Some(range.end),
            range.limit,
            self.mapped.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            reads.inspect(expr)?;
        }
        if let Some(distribution) = &self.distribution {
            reads.inspect(distribution.amount)?;
            reads.inspect(&distribution.claim)?;
            if let Some(alt) = &distribution.fallback {
                reads.inspect(alt.total)?;
                reads.inspect(&alt.weight)?;
            }
        }
        Ok(())
    }
}
