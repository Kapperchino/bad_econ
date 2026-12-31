use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{
    Error, ExprClosure, Pat, Result, Token, Type,
    parse::{ParseStream, Parser},
};

pub fn expand(input: TokenStream) -> Result<TokenStream> {
    let parser = |input: ParseStream| {
        let entity: Type = input.parse()?;
        input.parse::<Token![,]>()?;
        let render: ExprClosure = input.parse()?;
        let fields = render
            .inputs
            .iter()
            .map(|pat| match pat {
                Pat::Ident(p) => Ok(&p.ident),
                _ => Err(Error::new_spanned(pat, "list the fields to read by name")),
            })
            .collect::<Result<Vec<_>>>()?;
        if fields.is_empty() {
            Err(Error::new_spanned(&render, "select at least one field"))?;
        }
        let body = &render.body;
        let decoders = fields.iter().map(|name| format_ident!("__project_{name}"));
        let slots = 0..fields.len();
        Ok(quote! {
            ::bad_econ_core::model::Projection::<#entity, _>::new(&[#(stringify!(#fields)),*], |__words, __row| {
                #(let #fields = <#entity>::#decoders(&__words[#slots], __row);)*
                #body
            })
        })
    };
    parser.parse2(input)
}
