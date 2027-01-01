use crate::table::snake;
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::BTreeSet;
use syn::{Error, Expr, ExprField, FnArg, Ident, Member, Pat, Result, Type, parse_quote};

pub(super) fn name(ty: &Type) -> Result<Ident> {
    match ty {
        Type::Path(path) => path.path.get_ident().cloned(),
        _ => None,
    }
    .ok_or_else(|| Error::new_spanned(ty, "use an entity name from this model"))
}

pub(super) struct Population {
    name: Ident,
    entity: Ident,
    access: Access,
}

#[derive(Clone, Copy)]
enum Access {
    Read,
    Contribute,
}

impl Population {
    pub fn parse(arg: &FnArg) -> Result<Option<Self>> {
        match arg {
            FnArg::Typed(input) => match (&*input.pat, &*input.ty) {
                (Pat::Ident(binding), Type::Reference(reference)) => {
                    let entity = match &*reference.elem {
                        Type::Slice(slice) => name(&slice.elem),
                        _ => Err(Error::new_spanned(
                            reference,
                            "expected an entity slice such as &[Town]",
                        )),
                    }?;
                    let access = match reference.mutability {
                        None => Access::Read,
                        Some(_) => Access::Contribute,
                    };
                    Ok(Some(Self {
                        name: binding.ident.clone(),
                        entity,
                        access,
                    }))
                }
                _ => Ok(None),
            },
            _ => Ok(None),
        }
    }

    pub fn entity(&self) -> &Ident {
        &self.entity
    }

    pub fn named(&self, name: &Ident) -> bool {
        self.name == *name
    }

    pub fn matches(&self, receiver: &Expr) -> bool {
        matches!(receiver, Expr::Path(path) if path.path.is_ident(&self.name))
    }

    pub fn reader(&self, inputs: &mut BTreeSet<Input>) -> Ident {
        let input = Input::Population(self.entity.clone());
        let binding = input.binding();
        inputs.insert(input);
        binding
    }

    pub fn field(&self, expr: &Expr) -> Option<Target> {
        let (base, column) = match expr {
            Expr::Field(ExprField {
                base,
                member: Member::Named(column),
                ..
            }) => Some((base, column)),
            _ => None,
        }?;
        match &**base {
            Expr::Index(index) if matches!(&*index.expr, Expr::Path(path) if path.path.is_ident(&self.name)) =>
            {
                let row = match &*index.index {
                    Expr::Cast(cast) if matches!(&*cast.ty, Type::Path(ty) if ty.path.is_ident("usize")) => {
                        &cast.expr
                    }
                    _ => &index.index,
                };
                Some(Target {
                    entity: self.entity.clone(),
                    column: column.clone(),
                    row: (**row).clone(),
                    access: self.access,
                })
            }
            _ => None,
        }
    }
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Collection {
    Rows,
    Related(Ident),
    Pairs(Ident),
    Outer(Ident),
    Chain(Ident),
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Input {
    Partition {
        entity: Ident,
        column: Ident,
    },
    Sorted {
        entity: Ident,
        column: Ident,
        tie: Option<Ident>,
    },
    Ranked {
        entity: Ident,
        column: Ident,
        order: Ident,
        gate: Option<Ident>,
        limit: u32,
    },
    Vector {
        entity: Ident,
        ty: Ident,
        slot: usize,
        layout: Collection,
    },
    Selectivity,
    QueryGroup,
    QueryFaults,
    Clock,
    Random,
    Neighbors,
    Near(Ident),
    Population(Ident),
    Journal {
        column: Ident,
        watcher: Ident,
    },
    Participants(Ident),
    Claim {
        entity: Ident,
        column: Ident,
    },
    Sum {
        entity: Ident,
        column: Ident,
    },
}

impl Input {
    pub fn binding(&self) -> Ident {
        match self {
            Self::Partition { entity, column } => format_ident!("__by_{}_{column}", snake(entity)),
            Self::Sorted {
                entity,
                column,
                tie: None,
            } => format_ident!("__sorted_{}_{column}", snake(entity)),
            Self::Sorted {
                entity,
                column,
                tie: Some(tie),
            } => format_ident!("__paired_{}_{column}_{tie}", snake(entity)),
            Self::Ranked {
                entity,
                column,
                order,
                gate,
                limit,
            } => {
                let gate = gate
                    .as_ref()
                    .map(|g| format!("with_{g}"))
                    .unwrap_or_else(|| "all".into());
                format_ident!(
                    "__ranking_{}_{column}_{}_{gate}_{limit}",
                    snake(entity),
                    snake(order)
                )
            }
            Self::Vector { slot, .. } => format_ident!("__space_{slot}"),
            Self::Selectivity => format_ident!("__selectivity"),
            Self::QueryGroup => format_ident!("__query_group"),
            Self::QueryFaults => format_ident!("__query_faults"),
            Self::Clock => format_ident!("__clock"),
            Self::Random => format_ident!("__draw"),
            Self::Neighbors => format_ident!("__neighbors"),
            Self::Near(field) => format_ident!("__near_{field}"),
            Self::Journal { watcher, column } => format_ident!("__notify_{watcher}_{column}"),
            Self::Participants(entity) => format_ident!("__partners_{}", snake(entity)),
            Self::Population(entity) => format_ident!("__read_{}", snake(entity)),
            Self::Claim { entity, column } => format_ident!("__claim_{}_{column}", snake(entity)),
            Self::Sum { entity, column } => format_ident!("__sum_{}_{column}", snake(entity)),
        }
    }

    pub fn parameter(&self, owner: &Ident) -> TokenStream {
        let binding = self.binding();
        match self {
            Self::Partition { entity, column } => {
                let module = snake(entity);
                quote!(#binding: ::bad_econ_core::index::Partition<#module::#column>)
            }
            Self::Sorted {
                entity,
                column,
                tie,
            } => {
                let module = snake(entity);
                let key = match tie {
                    Some(second) => {
                        quote!(::bad_econ_core::index::Then<#module::#column, #module::#second>)
                    }
                    None => quote!(#module::#column),
                };
                quote!(#binding: ::bad_econ_core::index::SortedBy<#key>)
            }
            Self::Ranked {
                entity,
                column,
                order,
                gate,
                limit,
            } => {
                let module = snake(entity);
                let api = quote!(::bad_econ_core::index);
                let gate = match gate {
                    Some(name) => quote!(#api::Nonzero<#module::#name>),
                    None => quote!(#api::Unfiltered),
                };
                let k = *limit as usize;
                quote!(#binding: #api::SortedBy<#api::#order<#module::#column,#gate,#k>>)
            }
            Self::Vector {
                entity,
                ty,
                slot,
                layout,
            } => {
                let api = quote!(::bad_econ_core::model::vector);
                let layout = match layout {
                    Collection::Related(_) => quote!(#api::Partitioned),
                    Collection::Rows => quote!(#api::PerRow<#owner>),
                    Collection::Pairs(other) => quote!(#api::Pairs<#owner,#other>),
                    Collection::Outer(other) => quote!(#api::Outer<#owner,#other>),
                    Collection::Chain(other) => quote!(#api::Chain<#owner,#other>),
                };
                quote!(#binding: #api::Space<#entity,#layout,#ty,[();#slot]>)
            }
            Self::Selectivity => quote!(#binding: ::bad_econ_core::model::Selectivity),
            Self::QueryGroup => quote!(#binding: ::bad_econ_core::system::Group),
            Self::QueryFaults => quote!(mut #binding: ::bad_econ_core::fault::Faults),
            Self::Clock => quote!(#binding: Clock),
            Self::Random => quote!(#binding: Draw<::bad_econ_core::model::Chance>),
            Self::Neighbors => {
                let rows = format_ident!("{owner}s");
                quote!(#binding: #rows)
            }
            Self::Near(field) => {
                let module = snake(owner);
                quote!(#binding: Near<#module::#field>)
            }
            Self::Journal { column, watcher } => {
                let module = snake(owner);
                quote!(#binding: ::bad_econ_core::filter::Notify<#module::#column,#watcher>)
            }
            Self::Participants(entity) => {
                let rows = format_ident!("{entity}s");
                quote!(#binding: #rows)
            }
            Self::Population(entity) => {
                let rows = format_ident!("{entity}s");
                quote!(#binding: #rows<::bad_econ_core::table::Reading>)
            }
            Self::Claim { entity, column } => {
                let module = snake(entity);
                quote!(mut #binding: ::bad_econ_core::gift::Claim<#module::#column>)
            }
            Self::Sum { entity, column } => {
                let module = snake(entity);
                quote!(mut #binding: ::bad_econ_core::gift::Give<#module::#column>)
            }
        }
    }
}

pub(super) struct Target {
    pub entity: Ident,
    pub column: Ident,
    pub row: Expr,
    access: Access,
}

impl Target {
    pub fn participants(&self) -> Result<Input> {
        match self.access {
            Access::Read => Err(Error::new_spanned(
                &self.column,
                "use a mutable slice to debit a partner",
            )),
            Access::Contribute => Ok(Input::Participants(self.entity.clone())),
        }
    }

    pub fn read(self, inputs: &mut BTreeSet<Input>) -> Expr {
        let Self {
            entity,
            column,
            row,
            ..
        } = self;
        let input = Input::Population(entity);
        let binding = input.binding();
        inputs.insert(input);
        parse_quote!(#binding.indexed(#row).#column())
    }

    pub fn claim(self, inputs: &mut BTreeSet<Input>) -> Result<Expr> {
        let Self {
            entity,
            column,
            row,
            access,
        } = self;
        match access {
            Access::Read => Err(Error::new_spanned(
                column,
                "use a mutable slice to claim a link",
            )),
            Access::Contribute => {
                let input = Input::Claim {
                    entity: entity.clone(),
                    column,
                };
                let binding = input.binding();
                inputs.insert(input);
                Ok(parse_quote!(#binding.claim(::bad_econ_core::table::Ref::<#entity>::new(#row))))
            }
        }
    }

    pub fn contribute(self, inputs: &mut BTreeSet<Input>, amount: Expr) -> Result<Expr> {
        let Self {
            entity,
            column,
            row,
            access,
        } = self;
        match access {
            Access::Read => Err(Error::new_spanned(
                column,
                "use a mutable slice to contribute to other entities",
            )),
            Access::Contribute => {
                let input = Input::Sum {
                    entity: entity.clone(),
                    column,
                };
                let binding = input.binding();
                inputs.insert(input);
                Ok(
                    parse_quote!(#binding.give(::bad_econ_core::table::Ref::<#entity>::new(#row), #amount)),
                )
            }
        }
    }
}
