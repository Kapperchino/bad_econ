use super::{Effect, Program, Scalar, Scope, Symbols, Target};
use std::collections::{BTreeMap, BTreeSet};
use syn::{
    Block, Ident, Item, Signature,
    visit::{self, Visit},
};

#[derive(Clone)]
pub(in crate::model) struct Helper {
    pub result: syn::Type,
    pub(super) arity: usize,
    pub columns: BTreeSet<Ident>,
    pub scalar: Scalar,
    formula: Option<std::rc::Rc<Formula>>,
    pub cost: usize,
    pub effect: Effect,
}

struct Formula {
    parameters: Vec<Ident>,
    body: Block,
}

impl Formula {
    fn of(signature: &Signature, body: &Block) -> Option<std::rc::Rc<Self>> {
        let parameters = signature
            .inputs
            .iter()
            .filter_map(|arg| match arg {
                syn::FnArg::Typed(input) => Some(&input.pat),
                _ => None,
            })
            .map(|pat| match &**pat {
                syn::Pat::Ident(binding) => Some(binding.ident.clone()),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?;
        (!parameters.is_empty()).then(|| {
            std::rc::Rc::new(Self {
                parameters,
                body: body.clone(),
            })
        })
    }

    fn evaluate(&self, arguments: impl Iterator<Item = Scalar>) -> Option<Scalar> {
        let mut scope = Scope::default();
        for (name, value) in self.parameters.iter().zip(arguments) {
            scope.define(name.clone(), value, None);
        }
        let symbols = Symbols::default();
        let program = Program::in_scope(&symbols, &self.body, scope);
        Some(program.steps.last()?.value.as_ref()?.scalar)
    }
}

impl Helper {
    pub fn specialize(&self, arguments: impl Iterator<Item = Scalar>) -> Scalar {
        let inferred = self.formula.as_ref().and_then(|f| f.evaluate(arguments));
        match (self.scalar, inferred) {
            (Scalar::Integer(prior), Some(Scalar::Integer(n))) if prior.width() == n.width() => {
                prior
                    .intersect(n.lower(), n.upper())
                    .map_or(self.scalar, Scalar::Integer)
            }
            _ => self.scalar,
        }
    }

    pub fn summarize(symbols: &Symbols, signature: &Signature, body: &Block) -> Option<Self> {
        let syn::ReturnType::Type(_, result) = &signature.output else {
            None?
        };
        let scope = Scope::parameters(signature);
        let mut locals: BTreeSet<_> = scope.names().cloned().collect();
        let arity = signature
            .inputs
            .len()
            .checked_sub(usize::from(signature.receiver().is_some()))?;
        (locals.len() == arity && locals.iter().all(|name| scope.get(name) != Scalar::Unknown))
            .then_some(())?;
        let program = Program::in_scope(symbols, body, scope);
        let (last, bindings) = program.steps.split_last()?;
        let mut columns = BTreeSet::new();
        let mut cost = 0usize;
        let mut effect = Effect::Pure;
        for binding in bindings {
            let Target::Local(id) = binding.target else {
                None?
            };
            let value = binding.value.as_ref()?;
            value.closed_over(&locals).then_some(())?;
            columns.extend(value.columns());
            cost = cost.saturating_add(value.cost);
            effect = effect.max(value.effect);
            locals.insert(id.clone());
        }
        matches!(last.target, Target::Result).then_some(())?;
        let value = last.value.as_ref()?;
        value.closed_over(&locals).then_some(())?;
        columns.extend(value.columns());
        let formula = match value.scalar {
            Scalar::Integer(n) if n.constant().is_none() && columns.is_empty() => {
                Formula::of(signature, body)
            }
            _ => None,
        };
        Some(Self {
            formula,
            columns,
            result: *result.clone(),
            arity,
            scalar: value.scalar,
            effect: effect.max(value.effect),
            cost: cost.saturating_add(value.cost),
        })
    }
}

#[derive(Clone, Default)]
pub(in crate::model) struct Functions(BTreeMap<Ident, Helper>);

#[derive(Default)]
struct Shadows(BTreeSet<Ident>);

impl<'a> Visit<'a> for Shadows {
    fn visit_pat_ident(&mut self, binding: &'a syn::PatIdent) {
        self.0.insert(binding.ident.clone());
        visit::visit_pat_ident(self, binding);
    }

    fn visit_item_fn(&mut self, function: &'a syn::ItemFn) {
        self.0.insert(function.sig.ident.clone());
        visit::visit_item_fn(self, function);
    }
}

impl Functions {
    pub fn shadowed(items: &[Item]) -> BTreeSet<Ident> {
        let mut shadows = Shadows::default();
        for item in items {
            match item {
                Item::Fn(f) => visit::visit_item_fn(&mut shadows, f),
                _ => shadows.visit_item(item),
            }
        }
        shadows.0
    }

    pub fn collect(items: &[Item]) -> Self {
        let shadows = Self::shadowed(items);
        let functions = items.iter().filter_map(|item| match item {
            Item::Fn(f)
                if f.sig.generics.params.is_empty()
                    && f.attrs.iter().all(|attr| attr.path().is_ident("doc"))
                    && !shadows.contains(&f.sig.ident) =>
            {
                Some(f)
            }
            _ => None,
        });
        let mut symbols = Symbols::default();
        let mut pending = functions.collect::<Vec<_>>();
        let mut previous = None;
        while previous != Some(pending.len()) {
            previous = Some(pending.len());
            pending.retain(|function| {
                match Helper::summarize(&symbols, &function.sig, &function.block) {
                    Some(summary) => {
                        symbols
                            .functions
                            .0
                            .insert(function.sig.ident.clone(), summary);
                        false
                    }
                    None => true,
                }
            });
        }
        symbols.functions
    }

    pub(super) fn resolve(&self, path: &syn::Path, arity: usize) -> Option<&Helper> {
        let local = path.leading_colon.is_none()
            && (path.segments.len() == 1
                || (path.segments.len() == 2 && path.segments.first()?.ident == "self"));
        (local && path.segments.iter().all(|s| s.arguments.is_empty())).then_some(())?;
        self.get(&path.segments.last()?.ident)
            .filter(|h| h.arity == arity)
    }

    pub(super) fn get(&self, name: &Ident) -> Option<&Helper> {
        self.0.get(name)
    }
}
