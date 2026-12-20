use crate::{
    columns::{argument, path_name, type_name},
    table::snake,
};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{
    Expr, FnArg, Ident, ItemFn, Pat, PatIdent, Path, PathArguments, Result, Token, Type,
    parenthesized,
    parse::{Parse, ParseStream},
    parse_quote, parse2,
    punctuated::Punctuated,
    spanned::Spanned,
};

enum Over {
    Table(Path),
    Stream(Type),
    Dispatched,
}

enum Form {
    Rows,
    Threads,
}

struct SystemArguments {
    form: Form,
    over: Over,
    per: Option<Type>,
    lanes: Option<Expr>,
    filter: Option<Path>,
}

fn separator(input: ParseStream) -> Result<()> {
    match input.is_empty() {
        true => Ok(()),
        false => input.parse::<Token![,]>().map(|_| ()),
    }
}

impl Parse for SystemArguments {
    fn parse(input: ParseStream) -> Result<Self> {
        let mut form = Form::Rows;
        let mut over = None;
        let mut per = None;
        let mut lanes = None;
        let mut filter = None;
        while !input.is_empty() {
            let name: Ident = input.parse()?;
            match name.to_string().as_str() {
                "threads" => {
                    form = Form::Threads;
                    Ok(())
                }
                "over" => {
                    input.parse::<Token![=]>()?;
                    let ty: Type = input.parse()?;
                    over = Some(match (argument(&ty, "Stream"), &ty) {
                        (Some(record), _) => Ok(Over::Stream(record.clone())),
                        (None, Type::Path(path)) => Ok(Over::Table(path.path.clone())),
                        _ => Err(syn::Error::new(
                            ty.span(),
                            "expected a table or Stream<Record>",
                        )),
                    }?);
                    Ok(())
                }
                "per" => {
                    input.parse::<Token![=]>()?;
                    per = Some(input.parse()?);
                    Ok(())
                }
                "lanes" => {
                    input.parse::<Token![=]>()?;
                    lanes = Some(input.parse()?);
                    Ok(())
                }
                "filter" => {
                    input.parse::<Token![=]>()?;
                    filter = Some(input.parse()?);
                    Ok(())
                }
                _ => Err(syn::Error::new(
                    name.span(),
                    "expected threads, over, per, lanes or filter",
                )),
            }?;
            separator(input)?;
        }
        let over = match (over, &form) {
            (Some(over), _) => Ok(over),
            (None, Form::Threads) => Ok(Over::Dispatched),
            (None, Form::Rows) => Err(input.error("a system needs over = ...")),
        }?;
        match (&filter, &over, &per, &lanes) {
            (None, ..) | (Some(_), Over::Table(_), None, None) => Ok(Self {
                form,
                over,
                per,
                lanes,
                filter,
            }),
            _ => Err(input.error("a filter picks whole rows of one table, without per or lanes")),
        }
    }
}

#[derive(Default)]
struct AccessList {
    reads: Vec<Path>,
    every: Vec<Path>,
    writes: Vec<Path>,
    faults: Vec<Path>,
    indexes: Vec<Type>,
}

impl Parse for AccessList {
    fn parse(input: ParseStream) -> Result<Self> {
        let mut access = Self::default();
        while !input.is_empty() {
            let name: Ident = input.parse()?;
            let body;
            parenthesized!(body in input);
            let paths = |body: ParseStream| {
                Punctuated::<Path, Token![,]>::parse_terminated(body)
                    .map(|paths| paths.into_iter().collect::<Vec<_>>())
            };
            match name.to_string().as_str() {
                "reads" => paths(&body).map(|paths| access.reads.extend(paths)),
                "every" => paths(&body).map(|paths| access.every.extend(paths)),
                "writes" => paths(&body).map(|paths| access.writes.extend(paths)),
                "faults" => paths(&body).map(|paths| access.faults.extend(paths)),
                "index" => Punctuated::<Type, Token![,]>::parse_terminated(&body)
                    .map(|types| access.indexes.extend(types)),
                _ => Err(syn::Error::new(
                    name.span(),
                    "expected reads, every, writes, faults or index",
                )),
            }?;
            separator(input)?;
        }
        Ok(access)
    }
}

struct Touched {
    owner: Path,
    marker: Path,
}

impl Touched {
    fn new(path: &Path, over: &Over) -> Result<Self> {
        match (path.segments.len(), over) {
            (1, Over::Table(table)) => {
                let mut qualified = table.clone();
                qualified.segments.push(path.segments[0].clone());
                Self::qualified(qualified)
            }
            (1, Over::Stream(_) | Over::Dispatched) => Err(syn::Error::new(
                path.span(),
                "name the table, as in Firm::price",
            )),
            _ => Self::qualified(path.clone()),
        }
    }

    fn qualified(path: Path) -> Result<Self> {
        let mut owner = path.clone();
        let column = owner
            .segments
            .pop()
            .map(|pair| pair.into_value())
            .ok_or_else(|| syn::Error::new(path.span(), "expected Table::column"))?;
        owner.segments.pop_punct();
        let mut marker = owner.clone();
        marker
            .segments
            .last_mut()
            .map(|segment| segment.ident = snake(&segment.ident))
            .ok_or_else(|| syn::Error::new(path.span(), "expected Table::column"))?;
        marker.segments.push(column);
        Ok(Self { owner, marker })
    }

    fn owner_name(&self) -> String {
        path_name(&self.owner)
    }
}

struct Parameter {
    pattern: Pat,
    inner: Type,
    outer: Type,
}

impl Parameter {
    fn grasp(&self) -> TokenStream {
        match &self.pattern {
            Pat::Ident(PatIdent {
                mutability: Some(_),
                ..
            }) => quote!(Mutable),
            _ => quote!(Shared),
        }
    }
}

pub fn expand(arguments: TokenStream, item: TokenStream) -> Result<TokenStream> {
    let SystemArguments {
        form,
        over,
        per,
        lanes,
        filter,
    } = parse2(arguments)?;
    let item: ItemFn = parse2(item)?;
    let access = item
        .attrs
        .iter()
        .find(|attribute| attribute.path().is_ident("access"))
        .map(|attribute| attribute.parse_args::<AccessList>())
        .transpose()?
        .unwrap_or_default();
    let reads = access
        .reads
        .iter()
        .map(|path| Touched::new(path, &over))
        .collect::<Result<Vec<_>>>()?;
    let writes = access
        .writes
        .iter()
        .map(|path| Touched::new(path, &over))
        .collect::<Result<Vec<_>>>()?;
    let name = &item.sig.ident;
    let visibility = &item.vis;
    let body_name = format_ident!("{name}_body");
    let block = &item.block;
    let label = name.to_string();
    let mut owners = reads
        .iter()
        .chain(&writes)
        .map(Touched::owner_name)
        .collect::<Vec<_>>();
    if let Over::Table(table) = &over {
        owners.push(path_name(table));
    }
    let viewed = |ty: &Type| {
        let name = type_name(ty);
        owners
            .iter()
            .any(|owner| name == format!("{owner}Row") || name == format!("{owner}s"))
    };
    let viewing = |ty: &Type, system: Type| {
        let mut ty = ty.clone();
        if viewed(&ty)
            && let Type::Path(path) = &mut ty
            && let Some(segment) = path.path.segments.last_mut()
        {
            segment.arguments = PathArguments::AngleBracketed(parse_quote!(<#system>));
        }
        ty
    };
    let parameters = item
        .sig
        .inputs
        .iter()
        .map(|argument| match argument {
            FnArg::Typed(argument) => Ok(Parameter {
                pattern: (*argument.pat).clone(),
                inner: viewing(&argument.ty, parse_quote!(super::#name)),
                outer: viewing(&argument.ty, parse_quote!(Self)),
            }),
            FnArg::Receiver(receiver) => Err(syn::Error::new(
                receiver.span(),
                "a system is a free function",
            )),
        })
        .collect::<Result<Vec<_>>>()?;
    let named = |suffix: &str, touched: &Touched| {
        parameters.iter().any(|parameter| {
            type_name(&parameter.inner) == format!("{}{suffix}", touched.owner_name())
        })
    };
    let reach = |touched: &Touched| match named("s", touched) || !named("Row", touched) {
        true => quote!(Any),
        false => quote!(Own),
    };
    let patterns = parameters.iter().map(|parameter| &parameter.pattern);
    let types = parameters
        .iter()
        .map(|parameter| &parameter.inner)
        .collect::<Vec<_>>();
    let fetches = types.iter().map(|ty| match ty {
        Type::Reference(_) => quote!(unit.space()),
        _ => quote!(<#ty as ::bad_econ_compute::system::SystemParam>::fetch(unit)),
    });
    let held = parameters
        .iter()
        .filter(|parameter| !matches!(parameter.outer, Type::Reference(_)))
        .collect::<Vec<_>>();
    let owned = held
        .iter()
        .map(|parameter| &parameter.outer)
        .collect::<Vec<_>>();
    let grasps = held.iter().map(|parameter| parameter.grasp());
    let read_markers = reads.iter().map(|touched| &touched.marker);
    let write_markers = writes
        .iter()
        .map(|touched| &touched.marker)
        .collect::<Vec<_>>();
    let only_reads = reads
        .iter()
        .filter(|read| writes.iter().all(|write| write.marker != read.marker))
        .map(|touched| &touched.marker);
    let read_reach = reads.iter().map(reach);
    let write_reach = writes.iter().map(reach);

    let every = &access.every;
    let faults = &access.faults;
    let indexes = &access.indexes;
    let emitted = types.iter().filter_map(|ty| argument(ty, "Emit"));
    let configs = types
        .iter()
        .filter_map(|ty| argument(ty, "Config"))
        .collect::<Vec<_>>();
    let launched = match configs.as_slice() {
        [input] => quote! {
            impl ::bad_econ_compute::system::Launched for #name {
                type Input = #input;
            }
        },
        _ => quote!(),
    };
    let key_count = per.as_ref().map_or_else(
        || quote!(1u32.into()),
        |key| quote!(<#key as ::bad_econ_core::table::Key>::COUNT),
    );
    let extent = match &over {
        Over::Table(table) => quote! {
            ::bad_econ_compute::system::Extent::Rows {
                table: <#table as ::bad_econ_core::table::TableName>::NAME,
                keys: #key_count,
            }
        },
        Over::Stream(record) => quote! {
            ::bad_econ_compute::system::Extent::Records {
                record: <#record as ::bad_econ_core::stream::Record>::NAME,
            }
        },
        Over::Dispatched => quote!(::bad_econ_compute::system::Extent::Dispatched),
    };
    let lanes = lanes.map_or_else(
        || quote!(::bad_econ_compute::system::Lanes::Single),
        |lanes| quote!(::bad_econ_compute::system::Lanes::#lanes),
    );
    let filter = filter.map_or_else(
        || quote!(None),
        |filter| quote!(Some(<#filter as ::bad_econ_core::filter::Filter>::touch())),
    );
    let form = match form {
        Form::Rows => quote!(::bad_econ_compute::system::Form::Rows),
        Form::Threads => quote!(::bad_econ_compute::system::Form::Threads),
    };
    Ok(quote! {
        #[allow(non_camel_case_types)]
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        #visibility struct #name;

        #(impl ::bad_econ_core::table::Reads<#only_reads> for #name {})*
        #(
            impl ::bad_econ_core::table::Reads<#write_markers> for #name {}
            impl ::bad_econ_core::table::Writes<#write_markers> for #name {}
        )*

        #[allow(unused_imports, unused_mut)]
        mod #body_name {
            use super::*;
            use ::cubecl::prelude::*;

            #[::cubecl::prelude::cube]
            pub fn body(#(#patterns: #types),*) #block

            pub fn expand(unit: &::bad_econ_compute::system::Unit<'_>) {
                body::expand(
                    unit.scope,
                    #(#fetches),*
                );
            }
        }

        impl ::bad_econ_compute::system::System for #name {
            const FORM: ::bad_econ_compute::system::Form = #form;

            fn spec(&self) -> ::bad_econ_compute::system::SystemSpec {
                ::bad_econ_compute::system::SystemSpec {
                    name: #label,
                    form: Self::FORM,
                    extent: #extent,
                    filter: #filter,
                    lanes: #lanes,
                    scope: [#(<#owned as ::bad_econ_compute::system::SystemParam>::VIEW
                        .scope(::bad_econ_compute::system::Grasp::#grasps)),*]
                        .into_iter()
                        .max()
                        .unwrap_or_default(),
                    reads: [
                        vec![#(::bad_econ_compute::system::Touch {
                            column: <#read_markers as ::bad_econ_core::table::ColumnMarker>::ID,
                            reach: ::bad_econ_compute::system::Reach::#read_reach,
                        }),*],
                        #(<#every as ::bad_econ_core::table::Table>::schema().touches()),*
                    ]
                    .concat(),
                    writes: vec![#(::bad_econ_compute::system::Touch {
                        column: <#write_markers as ::bad_econ_core::table::ColumnMarker>::ID,
                        reach: ::bad_econ_compute::system::Reach::#write_reach,
                    }),*],
                    faults: vec![#(::bad_econ_core::fault::FaultId::of::<#faults>()),*],
                    indexes: vec![
                        #(<#indexes as ::bad_econ_core::index::Index>::id()),*
                    ],
                    emits: vec![#(<#emitted as ::bad_econ_core::stream::Record>::NAME),*],
                    looks: [#(<#owned as ::bad_econ_compute::system::SystemParam>::looks()),*].concat(),
                    tables: [#(<#owned as ::bad_econ_compute::system::SystemParam>::TABLES),*]
                        .concat(),
                    tallies: [#(<#owned as ::bad_econ_compute::system::SystemParam>::tallies()),*]
                        .concat(),
                    configs: vec![#(::bad_econ_compute::system::ConfigId::of::<#configs>()),*],
                    resources: [#(<#owned as ::bad_econ_compute::system::SystemParam>::resources()),*]
                        .concat(),
                }
            }

            fn expand(&self, unit: &::bad_econ_compute::system::Unit<'_>) {
                #body_name::expand(unit);
            }
        }

        #launched
    })
}
