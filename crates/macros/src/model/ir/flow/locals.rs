use super::{
    graph::{Graph, Id, Kind, Label, Operation},
    memory::Place,
    types::{Data, Types},
};
use std::collections::{BTreeMap, BTreeSet};
use syn::{Ident, Pat, visit::Visit};

#[derive(Clone, Default)]
pub(super) struct State {
    pub site: Label,
    pub names: BTreeMap<Ident, Id>,
    pub versions: BTreeMap<Id, Id>,
    pub writable: BTreeSet<Id>,
}

impl State {
    pub fn value(&self, name: &Ident) -> Option<Id> {
        self.versions.get(self.names.get(name)?).copied()
    }

    pub fn leave(&mut self, outer: Self) {
        self.names = outer.names;
        self.versions
            .retain(|id, _| outer.versions.contains_key(id));
        self.writable = outer.writable;
    }

    pub fn visible(&self) -> impl Iterator<Item = Id> + '_ {
        self.names.values().map(|key| self.versions[key])
    }

    pub fn introduce(&mut self, name: Ident, id: Id, mutable: Option<syn::Token![mut]>) {
        self.names.insert(name, id);
        self.versions.insert(id, id);
        if mutable.is_some() {
            self.writable.insert(id);
        }
    }
}

pub(super) struct Binder<'a> {
    pub types: &'a Types,
    pub state: &'a mut State,
    pub graph: &'a mut Graph,
}

impl Binder<'_> {
    pub fn bind(&mut self, pat: &Pat, value: Id) {
        let ty = self.graph.ty(value).clone();
        match pat {
            Pat::Ident(id) => {
                let bound = self
                    .graph
                    .emit(self.state.site, Kind::Binding, ty, vec![value]);
                if self.graph.place(bound).is_none() && self.graph.ty(bound).contains_storage() {
                    let place = Place::root(id.ident.to_string(), self.graph.ty(bound));
                    self.graph.defs[bound.0].place = Some(place);
                }
                self.graph.names.insert(bound, id.ident.to_string());
                self.state.introduce(id.ident.clone(), bound, id.mutability);
                if let Some((_, sub)) = &id.subpat {
                    self.bind(sub, value);
                }
            }
            Pat::Type(typed) => {
                let declared = self.types.resolve(&typed.ty);
                let narrowed = match (declared.integer(), ty.integer()) {
                    (Some(dest), Some(n)) => Data::number(n.cast(dest.width())),
                    _ => declared,
                };
                let source = self
                    .graph
                    .emit(self.state.site, Kind::Binding, narrowed, vec![value]);
                self.bind(&typed.pat, source);
            }
            Pat::Paren(p) => self.bind(&p.pat, value),
            Pat::Reference(p) => self.bind(&p.pat, value),
            Pat::Or(arms) => {
                if let Some(first) = arms.cases.first() {
                    self.bind(first, value);
                }
            }
            Pat::Tuple(fields) => {
                for (i, field) in fields.elems.iter().enumerate() {
                    self.project(field, value, &syn::Member::Unnamed(i.into()));
                }
            }
            Pat::Struct(record) => {
                for field in &record.fields {
                    self.project(&field.pat, value, &field.member);
                }
            }
            _ => {
                let mut names = Names::default();
                names.visit_pat(pat);
                for name in names.0 {
                    let bound = self.graph.emit(
                        self.state.site,
                        Kind::Binding,
                        Data::Unresolved,
                        vec![value],
                    );
                    self.state
                        .introduce(name.ident.clone(), bound, name.mutability);
                }
            }
        }
    }

    fn project(&mut self, pat: &Pat, value: Id, member: &syn::Member) {
        let ty = self.types.field(self.graph.ty(value), member);
        let field = self.graph.emit(
            self.state.site,
            Kind::Operation(Operation::Project),
            ty,
            vec![value],
        );
        self.graph.defs[field.0].place = self
            .graph
            .place(value)
            .map(|p| p.field(quote::quote!(#member).to_string()));
        self.bind(pat, field);
    }
}

#[derive(Default)]
struct Names<'a>(Vec<&'a syn::PatIdent>);

impl<'a> Visit<'a> for Names<'a> {
    fn visit_pat_ident(&mut self, pat: &'a syn::PatIdent) {
        self.0.push(pat);
        syn::visit::visit_pat_ident(self, pat);
    }
}

pub(super) struct Fixed<'a> {
    state: &'a State,
    inputs: BTreeSet<Id>,
}

impl Fixed<'_> {
    pub fn inputs(state: &State, block: &syn::Block) -> Vec<Id> {
        let mut fixed = Fixed {
            state,
            inputs: BTreeSet::new(),
        };
        fixed.visit_block(block);
        fixed.inputs.into_iter().collect()
    }
}

impl<'a> Visit<'a> for Fixed<'_> {
    fn visit_expr_path(&mut self, path: &'a syn::ExprPath) {
        if let Some(value) = path
            .path
            .get_ident()
            .and_then(|name| self.state.value(name))
        {
            self.inputs.insert(value);
        }
        syn::visit::visit_expr_path(self, path);
    }

    fn visit_macro(&mut self, _: &'a syn::Macro) {
        self.inputs.extend(self.state.visible());
    }
}
