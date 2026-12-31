use crate::{syntax::named_fields, table::snake};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Error, Expr, Ident, ItemStruct, Result, parse_quote};

pub(super) enum Stage {
    Update,
    Spawn(Ident),
    Despawn,
}

impl Stage {
    pub fn spawn(&mut self, model: &super::Model, owner: &Ident, value: &Expr) -> Result<Expr> {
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
        super::queue::Queue::initialize(model, &target, &mut literal)?;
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

    pub fn step(
        &self,
        owner: &Ident,
        name: &Ident,
        timing: &super::timing::Timing,
    ) -> Result<TokenStream> {
        match (self, timing.cadence()) {
            (Self::Update, Some(cadence)) => Ok(quote!(builder.step_every(#cadence, #name);)),
            (Self::Update, None) => Ok(quote!(builder.step(#name);)),
            (Self::Despawn, None) => Ok(quote!(builder.despawn::<#owner>(#name);)),
            (Self::Spawn(target), None) => {
                let create = format_ident!("__spawn_{}", snake(target));
                Ok(quote!(builder.spawn::<#target, _, _>(#name, #create);))
            }
            (_, Some(_)) => Err(Error::new_spanned(
                name,
                "use #[when(timer)] or self.day() inside a lifecycle method",
            )),
        }
    }
}

pub(super) fn initializer(item: &ItemStruct, reset: TokenStream) -> Result<TokenStream> {
    let mut item = item.clone();
    super::queue::Queue::expand(&mut item)?;
    let entity = &item.ident;
    let row = format_ident!("{entity}Row");
    let record = format_ident!("__New{entity}");
    let create = format_ident!("__spawn_{}", snake(entity));
    let fields = named_fields(&item, "an entity needs named fields")?;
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
            #reset
        }
    })
}

fn emission(stmt: &syn::Stmt) -> bool {
    matches!(stmt, syn::Stmt::Expr(Expr::MethodCall(call), _)
        if matches!(&*call.receiver, Expr::Path(path) if path.path.is_ident("self"))
            && matches!(call.method.to_string().as_str(), "spawn" | "despawn")
            && call.args.iter().all(super::query::Reads::accepts))
}

fn emissions(stmts: &[syn::Stmt]) -> Option<Vec<syn::Block>> {
    let mut output = Vec::new();
    let mut prefix = Vec::new();
    for stmt in stmts {
        match stmt {
            syn::Stmt::Local(local)
                if matches!(&local.pat, syn::Pat::Ident(binding) if binding.mutability.is_none())
                    && local.init.as_ref().is_some_and(|init| {
                        init.diverge.is_none() && super::query::Reads::accepts(&init.expr)
                    }) =>
            {
                prefix.push(stmt);
            }
            syn::Stmt::Expr(Expr::If(branch), _) if super::query::Reads::accepts(&branch.cond) => {
                let test = &branch.cond;
                for body in emissions(&branch.then_branch.stmts)? {
                    output.push(parse_quote!({ #(#prefix)* if #test #body }));
                }
                if let Some((_, other)) = &branch.else_branch {
                    let alternatives = match &**other {
                        Expr::Block(block) => emissions(&block.block.stmts),
                        _ => emissions(&[syn::Stmt::Expr((**other).clone(), None)]),
                    }?;
                    for body in alternatives {
                        output.push(parse_quote!({ #(#prefix)* if !(#test) #body }));
                    }
                }
            }
            event if emission(event) => output.push(parse_quote!({ #(#prefix)* #event })),
            _ => None?,
        }
    }
    Some(output)
}

pub(super) fn split(method: syn::ImplItemFn) -> Vec<syn::ImplItemFn> {
    let read_only = method.attrs.iter().all(|attr| attr.path().is_ident("doc"))
        && method
            .sig
            .receiver()
            .is_some_and(|receiver| receiver.mutability.is_none());
    match read_only.then(|| emissions(&method.block.stmts)).flatten() {
        Some(events) if events.len() > 1 => events
            .into_iter()
            .enumerate()
            .map(|(slot, block)| {
                let mut part = method.clone();
                part.sig.ident = format_ident!("{}_event_{slot}", method.sig.ident);
                part.block = block;
                part
            })
            .collect(),
        _ => vec![method],
    }
}
