use crate::syntax::attribute;
use proc_macro2::TokenStream;
use quote::quote;
use syn::{
    Error, Expr, Ident, ItemStruct, Result, Token,
    parse::{Parse, ParseStream},
};

struct Ranked {
    name: Ident,
    count: Expr,
}

impl Parse for Ranked {
    fn parse(input: ParseStream) -> Result<Self> {
        let name = input.parse()?;
        input.parse::<Token![,]>()?;
        let count = input.parse()?;
        Ok(Self { name, count })
    }
}

enum Layout {
    Columns(Ident),
    Ranked(Ranked),
}

pub(super) fn generate(item: &mut ItemStruct) -> Result<TokenStream> {
    let columns = attribute::<Ident>(&item.attrs, "columns")?;
    let ranked = attribute::<Ranked>(&item.attrs, "ranked")?;
    item.attrs
        .retain(|a| !a.path().is_ident("columns") && !a.path().is_ident("ranked"));
    match (columns, ranked) {
        (Some(_), Some(_)) => Err(Error::new_spanned(item, "choose columns or ranked storage")),
        (Some(name), None) => Layout::Columns(name).emit(item),
        (None, Some(ranked)) => Layout::Ranked(ranked).emit(item),
        (None, None) => Ok(TokenStream::new()),
    }
}

impl Layout {
    fn emit(self, item: &mut ItemStruct) -> Result<TokenStream> {
        let record = &item.ident;
        let vis = &item.vis;
        let mut fields = Vec::new();
        let mut create = Vec::new();
        let mut read = Vec::new();
        let mut write = Vec::new();
        let (name, size, parameter, operations) = match self {
            Self::Columns(name) => (
                name,
                quote!(size),
                quote!(#[comptime] size: usize),
                TokenStream::new(),
            ),
            Self::Ranked(Ranked { name, count }) => {
                let operations = quote! {
                    pub fn insert(&mut self, at: u32, end: u32, value: &#record) {
                        let mut slot = end;
                        while slot > at {
                            let previous = self.get(slot - 1);
                            self.set(slot, &previous);
                            slot -= 1;
                        }
                        self.set(at, value);
                    }

                    pub fn remove(&mut self, at: u32, end: u32) {
                        for slot in at..end {
                            let next = self.get(slot + 1);
                            self.set(slot, &next);
                        }
                    }
                };
                (name, quote!(#count), quote!(), operations)
            }
        };
        for field in &mut item.fields {
            let id = field
                .ident
                .as_ref()
                .ok_or_else(|| Error::new_spanned(&*field, "expected named columns"))?;
            let ty = &field.ty;
            let nested = attribute::<Ident>(&field.attrs, "nested")?;
            field.attrs.retain(|attr| !attr.path().is_ident("nested"));
            match nested {
                Some(nested) => {
                    fields.push(quote!(#id: #nested));
                    create.push(quote!(#id: #nested::empty(comptime!(#size))));
                    read.push(quote!(#id: self.#id.get(slot)));
                    write.push(quote!(self.#id.set(slot, &value.#id);));
                }
                None => {
                    fields.push(quote!(#id: Array<#ty>));
                    create.push(quote!(#id: Array::<#ty>::new(comptime!(#size))));
                    read.push(quote!(#id: self.#id[slot as usize]));
                    write.push(quote!(self.#id[slot as usize] = value.#id;));
                }
            }
        }
        Ok(quote! {
            #[derive(CubeType)]
            #vis struct #name { #(#fields,)* }

            #[cube]
            impl #name {
                pub fn empty(#parameter) -> #name {
                    #name { #(#create,)* }
                }

                pub fn get(&self, slot: u32) -> #record {
                    #record { #(#read,)* }
                }

                pub fn set(&mut self, slot: u32, value: &#record) {
                    #(#write)*
                }

                #operations
            }
        })
    }
}

struct Edit<'a> {
    record: &'a Ident,
    owner: &'a Expr,
    slot: Ident,
    error: Option<Error>,
}

impl Edit<'_> {
    fn field(&self, expr: &Expr) -> Option<Expr> {
        let mut at = expr;
        let mut members = Vec::new();
        while let Expr::Field(field) = at {
            members.push(&field.member);
            at = &field.base;
        }
        (!members.is_empty() && matches!(at, Expr::Path(p) if p.path.is_ident(self.record)))
            .then_some(())?;
        let owner = self.owner;
        let slot = &self.slot;
        members.reverse();
        Some(syn::parse_quote!(#owner #(.#members)* [#slot]))
    }
}

impl syn::visit_mut::VisitMut for Edit<'_> {
    fn visit_pat_ident_mut(&mut self, pat: &mut syn::PatIdent) {
        if pat.ident == *self.record || pat.ident == self.slot {
            self.error = Some(Error::new_spanned(
                &*pat,
                "use a distinct name inside a slot update",
            ));
        }
        syn::visit_mut::visit_pat_ident_mut(self, pat);
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match self.field(expr) {
            Some(projected) => *expr = projected,
            None if matches!(expr, Expr::Path(p) if p.path.is_ident(self.record)) => {
                self.error = Some(Error::new_spanned(
                    expr,
                    "access individual fields inside a slot update",
                ));
            }
            None => syn::visit_mut::visit_expr_mut(self, expr),
        }
    }
}

pub(super) fn edit(call: &syn::ExprMethodCall) -> Option<Expr> {
    use syn::visit_mut::VisitMut;
    (call.args.len() == 2 && matches!(*call.receiver, Expr::Path(_))).then_some(())?;
    let Expr::Closure(update) = &call.args[1] else {
        None?
    };
    let syn::Pat::Ident(binding) = update.inputs.first()? else {
        None?
    };
    (update.inputs.len() == 1 && binding.subpat.is_none()).then_some(())?;
    let slot = quote::format_ident!("__slot_of_{}", binding.ident);
    let mut edit = Edit {
        record: &binding.ident,
        owner: &call.receiver,
        slot: slot.clone(),
        error: None,
    };
    let mut body = update.body.clone();
    edit.visit_expr_mut(&mut body);
    let index = &call.args[0];
    Some(match edit.error {
        Some(error) => {
            let message = error.to_compile_error();
            syn::parse_quote!({ #message })
        }
        None => syn::parse_quote!({ let #slot = (#index) as usize; #body }),
    })
}
