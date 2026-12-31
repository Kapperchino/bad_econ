use super::{Scalar, Symbols};
use crate::columns::type_name;
use crate::model::ir::{Mutation, Op, Program, Scope, Target, Value};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet},
};
use syn::{Ident, ImplItemFn, ItemStruct, parse_quote};

#[derive(Default)]
pub(in crate::model) struct Layout {
    usage: BTreeMap<Ident, Usage>,
}

#[derive(Default)]
pub(super) struct Usage {
    heat: BTreeMap<Ident, usize>,
    compact: BTreeSet<Ident>,
    wide: BTreeSet<Ident>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Path {
    Direct,
    Conditional,
}

impl Usage {
    fn store(&mut self, name: &Ident, scalar: Scalar) {
        match scalar.compact() {
            true => self.compact.insert(name.clone()),
            false => self.wide.insert(name.clone()),
        };
    }

    fn observe(
        &mut self,
        value: &Value<'_>,
        symbols: &Symbols,
        path: Path,
        sparse: &mut BTreeSet<Ident>,
    ) {
        let path = match value.op {
            Op::Branch | Op::Match => Path::Conditional,
            _ => path,
        };
        match value.op {
            Op::Load(name) => *self.heat.entry(name.clone()).or_default() += 1,
            Op::Store(write)
                if let Some(name) = write.target().and_then(|target| symbols.field(target)) =>
            {
                let scalar = match (write, &value.inputs[..]) {
                    (Mutation::Assign { .. }, [_, rhs]) => rhs.scalar,
                    _ => Scalar::Unknown,
                };
                self.store(name, scalar);
                if path == Path::Conditional {
                    sparse.insert(name.clone());
                }
            }
            _ => (),
        }
        for input in &value.inputs {
            self.observe(input, symbols, path, sparse);
        }
    }

    pub fn record(&mut self, method: &ImplItemFn, symbols: &Symbols) -> BTreeSet<Ident> {
        let scope = Scope::parameters(&method.sig);
        let program = Program::in_scope(symbols, &method.block, scope);
        let mut sparse = BTreeSet::new();
        for step in program.steps {
            if let Some(value) = step.value {
                if let Target::Column(name) = step.target {
                    *self.heat.entry(name.clone()).or_default() += 1;
                    self.store(name, value.scalar);
                }
                self.observe(&value, symbols, Path::Direct, &mut sparse);
            }
        }
        sparse
    }
}

impl Layout {
    pub(super) fn usage(&mut self, owner: &Ident) -> &mut Usage {
        self.usage.entry(owner.clone()).or_default()
    }

    pub fn place(&self, entity: &mut ItemStruct) {
        if let Some(usage) = self.usage.get(&entity.ident)
            && let syn::Fields::Named(fields) = &mut entity.fields
        {
            let mut ordered = std::mem::take(&mut fields.named)
                .into_iter()
                .collect::<Vec<_>>();
            for field in &mut ordered {
                if let Some(name) = &field.ident
                    && matches!(type_name(&field.ty).as_str(), "u64" | "Ticks")
                    && (!usage.compact.contains(name) || usage.wide.contains(name))
                {
                    field.attrs.push(parse_quote!(#[wide]));
                }
            }
            ordered.sort_by_key(|field| {
                Reverse(
                    field
                        .ident
                        .as_ref()
                        .and_then(|id| usage.heat.get(id))
                        .copied()
                        .unwrap_or_default(),
                )
            });
            fields.named.extend(ordered);
        }
    }
}
