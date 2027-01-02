use crate::{
    columns::{argument, type_name},
    system,
};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::BTreeSet;
use syn::{
    Attribute, BinOp, Error, Expr, FnArg, Ident, ItemFn, Member, Pat, Result, Token, Type,
    parse::Parser,
    parse_quote,
    punctuated::Punctuated,
    visit_mut::{self, VisitMut},
};

#[derive(Default)]
pub(super) struct Domain {
    source: Option<Type>,
    partition: Option<Ident>,
    pub(super) entities: BTreeSet<Ident>,
    key: Option<Type>,
    group: Option<Ident>,
    ranks: Option<Type>,
}

impl Domain {
    fn of(options: TokenStream, item: &mut ItemFn) -> Result<Self> {
        let mut domain = Self {
            partition: system::partition_row(item)?,
            ..Self::default()
        };
        let options = Punctuated::<Type, Token![,]>::parse_terminated.parse2(options)?;
        for option in options {
            match type_name(&option).as_str() {
                "collective" => domain.group = Some(parse_quote!(Workgroup)),
                "together" => domain.group = Some(parse_quote!(Plane)),
                _ if domain.source.is_none() => domain.source = Some(option),
                _ => Err(Error::new_spanned(
                    option,
                    "a rule operates on one population",
                ))?,
            }
        }
        for arg in &mut item.sig.inputs {
            if let FnArg::Typed(input) = arg {
                domain.bind(input)?;
            }
        }
        Ok(domain)
    }

    fn bind(&mut self, input: &mut syn::PatType) -> Result<()> {
        let ty = &mut *input.ty;
        super::calculation::optional(ty);
        match ty {
            Type::Reference(reference) if matches!(*reference.elem, Type::Slice(_)) => {}
            Type::Reference(reference) => {
                let entity = &*reference.elem;
                let row = format_ident!("{}Row", super::population::name(entity)?);
                let name = match &mut *input.pat {
                    Pat::Ident(binding) => Ok(binding),
                    other => Err(Error::new_spanned(other, "name the entity being updated")),
                }?;
                name.mutability = reference.mutability;
                self.entities.insert(name.ident.clone());
                self.source.get_or_insert_with(|| entity.clone());
                *ty = parse_quote!(#row);
            }
            _ if type_name(ty) == "Group" => {
                self.group.get_or_insert_with(|| parse_quote!(Search));
            }
            _ if type_name(ty) == "Ranks" => {
                if self.ranks.replace(ty.clone()).is_some() {
                    Err(Error::new_spanned(ty, "a rule uses one ranked key"))?;
                }
                self.group.get_or_insert_with(|| parse_quote!(Search));
            }
            _ => {
                if let Some(key) = argument(ty, "At") {
                    self.key = Some(key.clone());
                }
            }
        }
        Ok(())
    }

    fn compile(mut self, mut item: ItemFn) -> Result<TokenStream> {
        let analysis = super::ir::flow::summary(&item.sig, &item.block, None, &Default::default())?;
        super::optimizer::named(&self.entities, &item.sig, &mut item.block);
        let program = match (&self.group, self.entities.first(), &self.source) {
            (None, Some(owner), Some(table)) if self.entities.len() == 1 => {
                super::ir::row::compile(&item, owner, table)
            }
            _ => None,
        };
        let table = self
            .source
            .as_ref()
            .and_then(|ty| super::population::name(ty).ok());
        let aggregate = match (&table, self.entities.first(), &self.group, &self.key) {
            (Some(table), Some(owner), None, None) => {
                super::optimizer::Group::infer(&mut item, owner, table)
            }
            _ => None,
        };
        Ports::bind(&mut item);
        let helpers = super::query::helpers(&mut item)?;
        if self.group.is_none() {
            super::query::infer_workflow(&mut item);
        }
        let mut model = super::Model::default();
        let mut checks = TokenStream::new();
        if let (Some(owner), Some(table)) = (self.entities.first(), table.as_ref())
            && item.sig.generics.params.is_empty()
        {
            let mut relations = Relations::default();
            syn::visit::Visit::visit_block(&mut relations, &item.block);
            for population in item
                .sig
                .inputs
                .iter()
                .filter_map(|a| super::population::Population::parse(a).ok().flatten())
            {
                let entity = population.entity();
                let module = crate::table::snake(entity);
                for (list, column) in &relations.0 {
                    if population.named(list) {
                        model
                            .links
                            .entry(entity.clone())
                            .or_default()
                            .insert(column.clone(), table.clone());
                        checks.extend(quote! {
                            const _: fn() = || {
                                fn required<C: ::bad_econ_core::table::ColumnMarker<Value=::bad_econ_core::table::Ref<#table>>>() {}
                                required::<#module::#column>();
                            };
                        });
                    }
                }
            }
            if !model.links.is_empty() && owner != "__entity" {
                item.block
                    .stmts
                    .insert(0, parse_quote!(let __entity = #owner.view();));
            }
        }
        let inferred = super::rule::slices(&mut item, &model, table.as_ref())?;
        let analysis = inferred.annotate(analysis);
        let requires_workgroup = inferred
            .lanes
            .as_ref()
            .is_some_and(|mode| mode == "Workgroup");
        self.group = self.group.or(inferred.lanes);
        self.visit_block_mut(&mut item.block);
        super::calculation::Calculation.visit_signature_mut(&mut item.sig);
        super::calculation::Calculation.visit_block_mut(&mut item.block);
        let source = self.source.ok_or_else(|| {
            Error::new_spanned(&item.sig, "name the population or take an entity reference")
        })?;
        if let (Some(aggregate), Some(table)) = (aggregate, table) {
            aggregate.bind(&mut item, &table, self.group.as_ref());
        }
        let per = self.key.map(|key| quote!(, per = #key));
        let filter = crate::syntax::attribute::<syn::Path>(&item.attrs, "filter")?
            .map(|filter| quote!(, filter = #filter));
        item.attrs.retain(|attr| !attr.path().is_ident("filter"));
        let tile = crate::syntax::attribute::<Expr>(&item.attrs, "tile")?;
        let tile = match (self.ranks, tile) {
            (Some(ranks), None) => Some(parse_quote!(<#ranks>::TILE)),
            (Some(_), Some(tile)) => Err(Error::new_spanned(
                tile,
                "the ranked key determines the launch size",
            ))?,
            (None, tile) => tile,
        };
        let group = match (tile, self.group) {
            (Some(tile), Some(group))
                if group == "Search"
                    && per.is_none()
                    && !requires_workgroup
                    && !crate::syntax::marked(&item.attrs, "members") =>
            {
                item.attrs.retain(|attr| !attr.path().is_ident("tile"));
                quote!(, lanes = Tile(#tile))
            }
            (Some(tile), _) => Err(Error::new_spanned(
                tile,
                "a tile needs a Group parameter or cooperative query without another launch mode",
            ))?,
            (None, Some(group)) => quote!(, lanes = #group),
            (None, None) => quote!(),
        };
        if let Some(members) = crate::syntax::attribute::<Type>(&item.attrs, "members")? {
            item.attrs.retain(|attr| !attr.path().is_ident("members"));
            item.attrs.push(
                parse_quote!(#[query_work([bad_econ_compute::system::QueryWork {
                    source: bad_econ_compute::system::QuerySource::Related {
                        table: <#members as ::bad_econ_core::table::TableName>::NAME,
                        owner: <#source as ::bad_econ_core::table::TableName>::NAME,
                    },
                    serial_through: 1,
                    workgroup_from: None,
                }])]),
            );
        } else if !inferred.hint.is_empty() {
            let hint = inferred.hint;
            item.attrs.extend(Attribute::parse_outer.parse2(hint)?);
        }
        item.attrs.push(parse_quote!(#[model_analysis(#analysis)]));
        item.attrs.push(parse_quote!(#[model_context(named)]));
        if let Some(steps) = program {
            item.attrs.push(parse_quote!(#[model_program(#steps)]));
        }
        let rule = system::expand(
            quote!(over = #source #per #group #filter),
            quote!(#item),
            system::Source::Device,
        )?;
        Ok(quote!(#checks #helpers #rule))
    }

    fn field(&self, expr: &Expr) -> Option<Field> {
        match expr {
            Expr::Field(field) => match (&*field.base, &field.member) {
                (Expr::Path(path), Member::Named(name)) => path
                    .path
                    .get_ident()
                    .filter(|id| self.entities.contains(id))
                    .map(|id| Field {
                        owner: id.clone(),
                        name: name.clone(),
                        keys: Vec::new(),
                    }),
                _ => None,
            },
            Expr::Index(index) => self.field(&index.expr).map(|mut field| {
                field.keys.push((*index.index).clone());
                field
            }),
            _ => None,
        }
    }
}

struct Field {
    owner: Ident,
    name: Ident,
    keys: Vec<Expr>,
}

impl Field {
    fn access(self, domain: &mut Domain, update: Option<Update>) -> Expr {
        let Self {
            owner,
            name,
            mut keys,
        } = self;
        for key in &mut keys {
            domain.visit_expr_mut(key);
        }
        match update {
            None if domain.partition.as_ref() == Some(&owner) => {
                parse_quote!(#owner.view().#name(#(#keys),*))
            }
            None => parse_quote!(#owner.#name(#(#keys),*)),
            Some(Update {
                operation,
                mut value,
            }) => {
                domain.visit_expr_mut(&mut value);
                let method = format_ident!("{operation}_{name}");
                parse_quote!(#owner.#method(#(#keys,)* #value))
            }
        }
    }
}

struct Update {
    operation: &'static str,
    value: Expr,
}

impl Update {
    fn new(operation: &'static str, value: &Expr) -> Self {
        Self {
            operation,
            value: value.clone(),
        }
    }
}

impl VisitMut for Domain {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        let changed = match &*expr {
            Expr::Assign(assign) => self
                .field(&assign.left)
                .map(|field| field.access(self, Some(Update::new("set", &assign.right)))),
            Expr::Binary(binary) => match binary.op {
                BinOp::AddAssign(_) => self
                    .field(&binary.left)
                    .map(|field| field.access(self, Some(Update::new("add", &binary.right)))),
                BinOp::SubAssign(_) => self
                    .field(&binary.left)
                    .map(|field| field.access(self, Some(Update::new("sub", &binary.right)))),
                _ => None,
            },
            _ => self.field(expr).map(|field| field.access(self, None)),
        };
        match changed {
            Some(value) => *expr = value,
            None => visit_mut::visit_expr_mut(self, expr),
        }
    }
}

pub(super) fn expand(options: TokenStream, mut item: ItemFn) -> Result<TokenStream> {
    Domain::of(options, &mut item)?.compile(item)
}

struct Ports {
    bindings: std::collections::BTreeMap<Ident, String>,
    controls: Option<Ident>,
}

impl Ports {
    fn bind(item: &mut ItemFn) {
        let bindings = item
            .sig
            .inputs
            .iter()
            .filter_map(|arg| match arg {
                FnArg::Typed(arg) if let Pat::Ident(id) = &*arg.pat => {
                    Some((id.ident.clone(), type_name(&arg.ty)))
                }
                _ => None,
            })
            .collect();
        let mut ports = Self {
            bindings,
            controls: None,
        };
        ports.visit_block_mut(&mut item.block);
        if let Some(name) = ports.controls {
            item.sig
                .inputs
                .push(parse_quote!(mut #name: ::bad_econ_core::fault::FaultWords));
        }
    }
}

impl VisitMut for Ports {
    fn visit_expr_method_call_mut(&mut self, call: &mut syn::ExprMethodCall) {
        visit_mut::visit_expr_method_call_mut(self, call);
        if let Expr::Path(path) = &*call.receiver
            && let Some(id) = path.path.get_ident()
            && let Some(port) = self.bindings.get(id)
            && matches!(
                (
                    port.as_str(),
                    call.method.to_string().as_str(),
                    call.args.len()
                ),
                ("Matched", "direct", 0)
                    | ("Matched", "through", 1)
                    | ("Issuer", "issue", 4)
                    | ("Invoiced", "collect", 0)
            )
        {
            let name = self
                .controls
                .get_or_insert_with(|| format_ident!("__settlement"));
            call.args.push(parse_quote!(&mut #name.words));
        }
    }
}

#[derive(Default)]
struct Relations(BTreeSet<(Ident, Ident)>);

impl<'ast> syn::visit::Visit<'ast> for Relations {
    fn visit_expr_method_call(&mut self, call: &'ast syn::ExprMethodCall) {
        if let Some(link) = super::ir::Relation::of(call) {
            self.0.insert((link.list, link.column));
        }
        syn::visit::visit_expr_method_call(self, call);
    }
}
