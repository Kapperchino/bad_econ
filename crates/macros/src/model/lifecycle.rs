use crate::{syntax::named_fields, table::snake};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Error, Expr, Ident, ItemStruct, LitInt, Result, parse_quote};

pub(super) enum Stage {
    Update,
    Spawn(Ident),
    Despawn,
}

impl Stage {
    pub fn spawn(&mut self, owner: &Ident, value: &Expr) -> Result<Expr> {
        let mut literal = match value {
            Expr::Struct(literal) => Ok(literal.clone()),
            _ => Err(Error::new_spanned(value, "spawn takes an entity literal")),
        }?;
        let entity = literal
            .path
            .get_ident()
            .ok_or_else(|| Error::new_spanned(&literal.path, "use the entity name"))?;
        let target = match entity == "Self" {
            true => owner.clone(),
            false => entity.clone(),
        };
        let record = format_ident!("__New{target}");
        literal.path = parse_quote!(#record);
        self.change(Self::Spawn(target), value)?;
        Ok(parse_quote!(__events.emit(#literal)))
    }

    pub fn despawn(&mut self, owner: &Ident, expr: &Expr) -> Result<Expr> {
        self.change(Self::Despawn, expr)?;
        Ok(parse_quote!(__events.emit(Despawn::<#owner>::new(__entity.id()))))
    }

    fn change(&mut self, next: Self, expr: &Expr) -> Result<()> {
        match self {
            Self::Update => {
                *self = next;
                Ok(())
            }
            _ => Err(Error::new_spanned(
                expr,
                "use one spawn or despawn per method",
            )),
        }
    }

    pub fn parameter(&self, owner: &Ident) -> TokenStream {
        match self {
            Self::Update => quote!(),
            Self::Despawn => quote!(mut __events: Emit<Despawn<#owner>>,),
            Self::Spawn(target) => {
                let record = format_ident!("__New{target}");
                quote!(mut __events: Emit<#record>,)
            }
        }
    }

    pub fn step(&self, owner: &Ident, name: &Ident, every: Option<LitInt>) -> Result<TokenStream> {
        match (self, every) {
            (Self::Update, Some(days)) if days.base10_parse::<u32>()? > 0 => {
                Ok(quote!(builder.step_every(Cadence::EveryDays(#days), #name);))
            }
            (Self::Update, Some(days)) => {
                Err(Error::new_spanned(days, "the interval must be positive"))
            }
            (Self::Update, None) => Ok(quote!(builder.step(#name);)),
            (Self::Despawn, None) => Ok(quote!(builder.despawn::<#owner>(#name);)),
            (Self::Spawn(target), None) => {
                let create = format_ident!("__spawn_{}", snake(target));
                Ok(quote!(builder.spawn::<#target, _, _>(#name, #create);))
            }
            (_, Some(days)) => Err(Error::new_spanned(
                days,
                "use self.day() inside a lifecycle method",
            )),
        }
    }
}

pub(super) fn initializer(item: &ItemStruct) -> Result<TokenStream> {
    let entity = &item.ident;
    let row = format_ident!("{entity}Row");
    let record = format_ident!("__New{entity}");
    let create = format_ident!("__spawn_{}", snake(entity));
    let fields = named_fields(item, "an entity needs named fields")?;
    let names = fields
        .iter()
        .filter_map(|field| field.ident.as_ref())
        .collect::<Vec<_>>();
    let types = fields.iter().map(|field| &field.ty);
    let setters = names.iter().map(|name| format_ident!("set_{name}"));
    Ok(quote! {
        #[::bad_econ_core::record]
        pub struct #record {
            #(#names: #types,)*
        }

        #[::bad_econ_core::system(over = Stream<#record>)]
        fn #create(value: #record, mut child: #row) {
            #(child.#setters(value.#names);)*
        }
    })
}
