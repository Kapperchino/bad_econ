use super::{Scalar, Symbols, field};
use crate::columns::type_name;
use crate::model::ir::Value;
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet},
};
use syn::{Expr, Ident, ItemStruct, parse_quote};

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

impl Usage {
    pub fn observe(&mut self, expr: &Expr, symbols: &Symbols, locals: &BTreeMap<Ident, Scalar>) {
        if let Some(name) = field(expr) {
            *self.heat.entry(name.clone()).or_default() += 1;
        }
        match expr {
            Expr::Assign(assign) if let Some(name) = field(&assign.left) => {
                if Value::lower(symbols, locals, &assign.right)
                    .scalar
                    .compact()
                {
                    self.compact.insert(name.clone());
                } else {
                    self.wide.insert(name.clone());
                }
            }
            Expr::Binary(binary)
                if super::super::ir::assignment(&binary.op)
                    && let Some(name) = field(&binary.left) =>
            {
                self.wide.insert(name.clone());
            }
            _ => (),
        }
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
