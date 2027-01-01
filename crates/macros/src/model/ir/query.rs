use super::{
    Adapter, Op, Symbols, Value,
    chain::{Chain, Reduction, Source},
    ordered::Step,
};
use std::collections::BTreeSet;
use syn::{Error, Expr, Ident, Local, Pat, Result};

#[derive(Default)]
pub(in crate::model) struct Reads {
    names: BTreeSet<Ident>,
}

impl Reads {
    pub fn accepts(expr: &Expr) -> bool {
        Self::default().inspect(expr).is_ok()
    }

    pub(super) fn inspect(&mut self, expr: &Expr) -> Result<usize> {
        let symbols = Symbols::default();
        let value = symbols.lower(expr);
        self.include(&value)?;
        Ok(value.cost)
    }

    fn include(&mut self, value: &Value<'_>) -> Result<()> {
        match value.op {
            Op::Name(name) => {
                self.names.insert(name.clone());
            }
            Op::Store(_) | Op::Control | Op::Closure => Err(Error::new_spanned(
                value.source,
                "queries read values, make changes after the query",
            ))?,
            _ => (),
        }
        value
            .inputs
            .iter()
            .try_for_each(|child| self.include(child))
    }

    pub(super) fn ordered(&mut self, ordered: &super::ordered::Ordered) -> Result<()> {
        for step in &ordered.steps {
            match step {
                Step::Scan(weight) => {
                    self.inspect(weight)?;
                }
                Step::Allocate {
                    amounts,
                    total,
                    weight,
                } => {
                    for amount in amounts {
                        self.inspect(amount)?;
                    }
                    self.inspect(total)?;
                    self.inspect(weight)?;
                }
            }
        }
        Ok(())
    }

    fn adapter(&mut self, adapter: &Adapter) -> Result<usize> {
        if let Adapter::Window {
            key, width, groups, ..
        } = adapter
        {
            self.inspect(groups)?;
            self.inspect(width)?;
            self.inspect(key)?;
        }
        self.inspect(adapter.expression())
    }

    fn source(&mut self, source: &Source) -> Result<()> {
        match source {
            Source::Range { first, past } => {
                self.inspect(first)?;
                self.inspect(past)?;
            }
            Source::Expand { left, first, past } => {
                self.source(left)?;
                self.inspect(first)?;
                self.inspect(past)?;
            }
            Source::Matching {
                left,
                key: link,
                right,
                ..
            }
            | Source::Join { left, link, right } => {
                self.source(left)?;
                self.names.insert(right.clone());
                self.inspect(link)?;
            }
            Source::Flat {
                left,
                inner,
                adapters,
                prefix,
                ..
            } => {
                self.source(left)?;
                self.source(inner)?;
                for step in prefix.iter().chain(adapters) {
                    self.adapter(step)?;
                }
            }
            Source::Zip { left, right } | Source::Concat { left, right } => {
                self.source(left)?;
                self.source(right)?;
            }
            Source::Full { left, right, .. } => {
                self.names.extend([left.clone(), right.clone()]);
            }
            Source::Rows(list) | Source::Sorted { list, .. } | Source::Related { list, .. } => {
                self.names.insert(list.clone());
            }
        }
        Ok(())
    }
}

#[derive(PartialEq, Eq)]
enum Access {
    Independent,
    Shared,
}

pub(super) struct Filter {
    pub cost: u128,
    pub divisor: u128,
}

impl Filter {
    fn analyze(expr: &Expr, reads: &mut Reads) -> Result<Self> {
        let cost = reads.inspect(expr)? as u128;
        let divisor = match expr {
            Expr::Lit(lit) if matches!(&lit.lit, syn::Lit::Bool(value) if value.value) => 1,
            Expr::Binary(test) if matches!(test.op, syn::BinOp::Eq(_)) => 4,
            _ => 2,
        };
        Ok(Self { cost, divisor })
    }
}

pub(in crate::model) struct Query {
    pub chain: Chain,
    pub result: Ident,
    reads: Reads,
    access: Access,
    pub(super) filters: Vec<Filter>,
    pub(super) body_cost: usize,
}

impl Query {
    pub fn each(chain: Chain) -> Result<Self> {
        Self::build(syn::parse_quote!(__each), chain)
    }

    pub fn new(local: &Local, chain: Chain) -> Result<Self> {
        let result = match &local.pat {
            Pat::Ident(binding) if binding.mutability.is_none() => Ok(binding.ident.clone()),
            pat => Err(Error::new_spanned(
                pat,
                "bind a query to one immutable name",
            )),
        }?;
        Self::build(result, chain)
    }

    pub fn build(result: Ident, chain: Chain) -> Result<Self> {
        let mut reads = Reads::default();
        reads.source(&chain.source)?;
        for expression in &chain.before_join {
            reads.inspect(expression)?;
        }
        reads.ordered(&chain.ordered)?;
        if let Some(candidates) = &chain.candidates {
            for arg in &candidates.args {
                reads.inspect(arg)?;
            }
        }
        if let Some(grouping) = &chain.grouping {
            reads.inspect(&grouping.key)?;
            reads.inspect(&grouping.count)?;
        }
        match &chain.reduction {
            Reduction::Fold(initial)
            | Reduction::Reduce(initial)
            | Reduction::Ranked { limit: initial, .. } => {
                reads.inspect(initial)?;
            }
            Reduction::Collect(array) => {
                reads.inspect(&array.len)?;
            }
            _ => (),
        }
        let filters = chain
            .filters
            .iter()
            .map(|expr| Filter::analyze(expr, &mut reads))
            .collect::<Result<Vec<_>>>()?;
        let mut body_cost = match &chain.reduction {
            Reduction::BoundedMinimum(lower) | Reduction::BoundedMaximum(lower) => {
                reads.inspect(lower)?
            }
            _ => 0usize,
        };
        for adapter in &chain.adapters {
            body_cost = body_cost.saturating_add(reads.adapter(adapter)?);
        }
        let mut access = Access::Independent;
        if let Some(expr) = &chain.value {
            let cost = match chain.reduction {
                Reduction::Each | Reduction::Sequential | Reduction::Reduce(_) => {
                    let symbols = Symbols::default();
                    let body = symbols.lower(expr);
                    body.walk(&mut |value| match value.op {
                        Op::Name(name) => {
                            reads.names.insert(name.clone());
                        }
                        Op::Store(write) if !write.per_entry() => access = Access::Shared,
                        _ => (),
                    });
                    body.cost
                }
                _ => reads.inspect(expr)?,
            };
            body_cost = body_cost.saturating_add(cost);
        }
        Ok(Self {
            chain,
            result,
            reads,
            access,
            filters,
            body_cost,
        })
    }

    pub fn depends_on(&self, name: &Ident) -> bool {
        self.reads.names.contains(name)
    }

    pub fn independent(&self) -> bool {
        self.chain.cursor.is_none()
            && self.access == Access::Independent
            && !matches!(
                self.chain.reduction,
                Reduction::Sequential | Reduction::Vector(_)
            )
    }

    fn live_words(&self) -> usize {
        match (&self.chain.reduction, &self.chain.grouping) {
            (_, Some(_)) | (Reduction::Ranked { .. }, _) => 8,
            (
                Reduction::WideSum
                | Reduction::Sum
                | Reduction::Minimum
                | Reduction::BoundedMinimum(_)
                | Reduction::BoundedMaximum(_)
                | Reduction::Maximum,
                _,
            ) => 2,
            _ => 1,
        }
    }

    pub fn compatible(&self, pending: &[Self]) -> bool {
        let pressure = pending.iter().map(Self::live_words).sum::<usize>() + self.live_words();
        pressure <= 16
            && pending.iter().all(|prev| {
                !self.chain.pulls()
                    && !prev.chain.pulls()
                    && !self.chain.reduction.isolated()
                    && !prev.chain.reduction.isolated()
                    && self.chain.candidates == prev.chain.candidates
                    && self.chain.source == prev.chain.source
                    && self.chain.before_join == prev.chain.before_join
                    && self.result != prev.result
                    && !self.reads.names.contains(&prev.result)
            })
    }
}
