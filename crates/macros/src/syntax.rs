use syn::{
    Attribute, Field, Fields, Ident, ItemStruct, Result, Token,
    parse::{Parse, ParseStream},
    punctuated::Punctuated,
};

pub fn named_fields<'a>(
    item: &'a ItemStruct,
    needed: &str,
) -> Result<&'a Punctuated<Field, Token![,]>> {
    match &item.fields {
        Fields::Named(fields) => Ok(&fields.named),
        fields => Err(syn::Error::new_spanned(fields, needed)),
    }
}

fn named<'a>(attributes: &'a [Attribute], name: &str) -> impl Iterator<Item = &'a Attribute> {
    attributes
        .iter()
        .filter(move |attribute| attribute.path().is_ident(name))
}

pub fn marked(attributes: &[Attribute], name: &str) -> bool {
    named(attributes, name).next().is_some()
}

pub fn attribute<T: Parse>(attributes: &[Attribute], name: &str) -> Result<Option<T>> {
    named(attributes, name)
        .next()
        .map(Attribute::parse_args)
        .transpose()
}

pub fn every_attribute<T: Parse>(attributes: &[Attribute], name: &str) -> Result<Vec<T>> {
    named(attributes, name).map(Attribute::parse_args).collect()
}

pub fn comptime(field: &Field) -> bool {
    named(&field.attrs, "cube").any(|attribute| {
        attribute
            .parse_args::<Ident>()
            .is_ok_and(|argument| argument == "comptime")
    })
}

pub fn assigned<T: Parse>(input: ParseStream) -> Result<T> {
    input.parse::<Token![=]>()?;
    input.parse()
}

pub fn setting<T: Parse>(input: ParseStream, expected: &str) -> Result<T> {
    let name: Ident = input.parse()?;
    match name == expected {
        true => assigned(input),
        false => Err(syn::Error::new(name.span(), format!("expected {expected}"))),
    }
}
