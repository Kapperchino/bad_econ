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
    pub cost: usize,
    pub effect: Effect,
}

impl Helper {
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
        Some(Self {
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
    pub fn collect(items: &[Item]) -> Self {
        let mut shadows = Shadows::default();
        for item in items {
            match item {
                Item::Fn(f) => visit::visit_item_fn(&mut shadows, f),
                _ => shadows.visit_item(item),
            }
        }
        let functions = items.iter().filter_map(|item| match item {
            Item::Fn(f)
                if f.sig.generics.params.is_empty()
                    && f.attrs.iter().all(|attr| attr.path().is_ident("doc"))
                    && !shadows.0.contains(&f.sig.ident) =>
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

    pub(super) fn get(&self, name: &Ident) -> Option<&Helper> {
        self.0.get(name)
    }
}
