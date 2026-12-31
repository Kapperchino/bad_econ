use super::{field, scalar};
use crate::columns::type_name;
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet},
};
use syn::{
    Expr, Ident, ImplItem, Item, ItemStruct, parse_quote,
    visit::{self, Visit},
};

#[derive(Default)]
pub(in crate::model) struct Layout {
    usage: BTreeMap<Ident, Usage>,
}

#[derive(Default)]
struct Usage {
    heat: BTreeMap<Ident, usize>,
    counts: BTreeSet<Ident>,
    compact: BTreeSet<Ident>,
    wide: BTreeSet<Ident>,
}

impl<'ast> Visit<'ast> for Usage {
    fn visit_expr(&mut self, expr: &'ast Expr) {
        if let Some(name) = field(expr) {
            *self.heat.entry(name.clone()).or_default() += 1;
        }
        match expr {
            Expr::Assign(assign) if let Some(name) = field(&assign.left) => {
                let bounded = match &*assign.right {
                    Expr::Cast(c) if type_name(&c.ty) == "u64" => {
                        field(&c.expr).is_some_and(|f| self.counts.contains(f))
                    }
                    _ => false,
                };
                if bounded || scalar::fits(&assign.right) {
                    self.compact.insert(name.clone());
                } else {
                    self.wide.insert(name.clone());
                }
            }
            Expr::Binary(binary)
                if super::super::query::assignment(&binary.op)
                    && let Some(name) = field(&binary.left) =>
            {
                self.wide.insert(name.clone());
            }
            _ => (),
        }
        visit::visit_expr(self, expr);
    }
}

impl Layout {
    pub fn of(items: &[Item]) -> Self {
        let mut plan = Self::default();
        for item in items {
            if let Item::Struct(entity) = item {
                let usage = plan.usage.entry(entity.ident.clone()).or_default();
                usage.counts.extend(
                    entity
                        .fields
                        .iter()
                        .filter(|f| type_name(&f.ty) == "u32")
                        .filter_map(|f| f.ident.clone()),
                );
            }
        }
        for item in items {
            if let Item::Impl(block) = item
                && let syn::Type::Path(path) = &*block.self_ty
                && let Some(id) = path.path.get_ident()
                && let Some(usage) = plan.usage.get_mut(id)
            {
                for item in &block.items {
                    if let ImplItem::Fn(method) = item {
                        usage.visit_block(&method.block);
                    }
                }
            }
        }
        plan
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
