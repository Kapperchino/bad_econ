use crate::columns::{ColumnField, type_name};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{
    Fields, Ident, ItemStruct, LitInt, Result, Token, Type, Visibility,
    parse::{Parse, ParseStream},
    parse_quote, parse2,
};

fn setting(input: ParseStream, expected: &str) -> Result<u32> {
    let name: Ident = input.parse()?;
    input.parse::<Token![=]>()?;
    let value: LitInt = input.parse()?;
    match name == expected {
        true => value.base10_parse(),
        false => Err(syn::Error::new(name.span(), format!("expected {expected}"))),
    }
}

struct Growth {
    percent: u32,
}

impl Parse for Growth {
    fn parse(input: ParseStream) -> Result<Self> {
        let percent = match input.is_empty() {
            true => 0,
            false => setting(input, "spare_percent")?,
        };
        Ok(Self { percent })
    }
}

struct Relation {
    source: Type,
    target: Type,
    slots: Option<u32>,
}

impl Parse for Relation {
    fn parse(input: ParseStream) -> Result<Self> {
        let source = input.parse()?;
        input.parse::<Token![->]>()?;
        let target = input.parse()?;
        let slots = match input.is_empty() {
            true => None,
            false => {
                input.parse::<Token![,]>()?;
                Some(setting(input, "max_per_source")?)
            }
        };
        Ok(Self {
            source,
            target,
            slots,
        })
    }
}

fn columns(item: &ItemStruct) -> Result<Vec<ColumnField>> {
    match &item.fields {
        Fields::Named(fields) => fields.named.iter().map(ColumnField::parse).collect(),
        fields => Err(syn::Error::new_spanned(
            fields,
            "a table needs named columns",
        )),
    }
}

pub fn snake(name: &Ident) -> Ident {
    let text = name.to_string();
    let words = text
        .chars()
        .enumerate()
        .flat_map(|(at, letter)| {
            (letter.is_uppercase() && at > 0)
                .then_some('_')
                .into_iter()
                .chain(letter.to_lowercase())
        })
        .collect::<String>();
    format_ident!("{words}")
}

fn row_view(
    visibility: &Visibility,
    name: &Ident,
    table: &Type,
    identity: TokenStream,
    columns: &[ColumnField],
) -> TokenStream {
    let module = snake(name);
    let row = format_ident!("{name}Row");
    let getters = columns.iter().map(|column| column.getter(&module));
    let setters = columns.iter().map(|column| column.setters(&module));
    quote! {
        #[derive(::cubecl::prelude::CubeType)]
        #visibility struct #row<A: 'static = ::bad_econ_core::table::Traced> {
            cells: ::bad_econ_core::table::Cells,
            #[cube(comptime)]
            access: ::std::marker::PhantomData<A>,
        }

        const _: () = {
            #[allow(unused_imports)]
            use ::cubecl::prelude::*;

            #[::cubecl::prelude::cube]
            #[allow(dead_code)]
            impl<A: 'static> #row<A> {
                pub fn of(cells: ::bad_econ_core::table::Cells) -> #row<A> {
                    #row::<A> {
                        cells,
                        access: comptime!(::std::marker::PhantomData),
                    }
                }

                #identity

                #(#getters)*
                #(#setters)*
            }
        };

        impl<A: 'static> ::bad_econ_core::system::SystemParam for #row<A> {
            const VIEW: ::bad_econ_compute::system::View = ::bad_econ_compute::system::View::Own;

            fn tables() -> Vec<&'static str> {
                vec![<#table as ::bad_econ_core::table::TableName>::NAME]
            }

            fn stand_ins() -> ::bad_econ_compute::system::StandIns {
                ::bad_econ_core::table::TableInput::stand_ins::<#table>()
            }

            fn fetch(unit: &::bad_econ_core::system::Unit<'_>) -> Self::ExpandType {
                #row::<A>::__expand_of(unit.scope, ::bad_econ_core::table::CellsExpand::own::<#table>(unit))
            }
        }
    }
}

fn views(
    visibility: &Visibility,
    name: &Ident,
    table: &Type,
    columns: &[ColumnField],
) -> TokenStream {
    let module = snake(name);
    let row = format_ident!("{name}Row");
    let rows = format_ident!("{name}s");
    let view = format_ident!("{name}View");
    let mirror = format_ident!("{name}Mirror");
    let getters = columns.iter().map(|column| column.getter(&module));
    let finders = columns.iter().map(|column| column.finder(&module, name));
    let mirrored = columns.iter().map(|column| column.mirror(&module));
    let identity = quote! {
        pub fn id(&self) -> ::bad_econ_core::table::Ref<#name> {
            ::bad_econ_core::table::Ref::<#name>::new(self.cells.row())
        }
    };
    let owned = quote! {
        #identity

        pub fn own(&self) -> ::bad_econ_core::table::Unique<#name> {
            self.cells.own::<#name>()
        }
    };
    let row_view = row_view(visibility, name, table, owned, columns);
    quote! {
        #row_view

        #[derive(::cubecl::prelude::CubeType)]
        #visibility struct #view<A: 'static = ::bad_econ_core::table::Traced> {
            cells: ::bad_econ_core::table::Cells,
            #[cube(comptime)]
            access: ::std::marker::PhantomData<A>,
        }

        const _: () = {
            #[allow(unused_imports)]
            use ::cubecl::prelude::*;

            #[::cubecl::prelude::cube]
            #[allow(dead_code)]
            impl<A: 'static> #view<A> {
                pub fn of(cells: ::bad_econ_core::table::Cells) -> #view<A> {
                    #view::<A> {
                        cells,
                        access: comptime!(::std::marker::PhantomData),
                    }
                }

                #identity

                #(#getters)*
            }
        };

        #[derive(::cubecl::prelude::CubeType)]
        #visibility struct #rows<A: 'static = ::bad_econ_core::table::Traced> {
            cells: ::bad_econ_core::table::Cells,
            count: u32,
            lattice: ::bad_econ_core::table::Lattice,
            #[cube(comptime)]
            access: ::std::marker::PhantomData<A>,
        }

        const _: () = {
            #[allow(unused_imports)]
            use ::cubecl::prelude::*;

            #[::cubecl::prelude::cube]
            #[allow(dead_code)]
            impl<A: 'static> #rows<A> {
                pub fn of(
                    cells: ::bad_econ_core::table::Cells,
                    count: u32,
                    lattice: ::bad_econ_core::table::Lattice,
                ) -> #rows<A> {
                    #rows::<A> {
                        cells,
                        count,
                        lattice,
                        access: comptime!(::std::marker::PhantomData),
                    }
                }

                pub fn count(&self) -> u32 {
                    self.count
                }

                pub fn at(&self, id: ::bad_econ_core::table::Ref<#name>) -> #view<A> {
                    #view::<A>::of(self.cells.at_row(id.row()))
                }

                pub fn x(&self, id: ::bad_econ_core::table::Ref<#name>) -> u32 {
                    self.lattice.x(id.row())
                }

                pub fn y(&self, id: ::bad_econ_core::table::Ref<#name>) -> u32 {
                    self.lattice.y(id.row())
                }

                pub fn cell(&self, x: u32, y: u32) -> ::bad_econ_core::table::Ref<#name> {
                    ::bad_econ_core::table::Ref::<#name>::new(self.lattice.cell(x, y))
                }

                pub fn beside(
                    &self,
                    id: ::bad_econ_core::table::Ref<#name>,
                    right: i32,
                    down: i32,
                ) -> ::bad_econ_core::table::Ref<#name> {
                    ::bad_econ_core::table::Ref::<#name>::new(
                        self.lattice.beside(id.row(), right, down),
                    )
                }

                pub fn adjacent(
                    &self,
                    id: ::bad_econ_core::table::Ref<#name>,
                ) -> ::bad_econ_core::table::Surrounding<#name> {
                    self.lattice.surrounding::<#name>(
                        id.row(),
                        comptime!(::bad_econ_core::table::Reaching::Edges),
                    )
                }

                pub fn around(
                    &self,
                    id: ::bad_econ_core::table::Ref<#name>,
                ) -> ::bad_econ_core::table::Surrounding<#name> {
                    self.lattice.surrounding::<#name>(
                        id.row(),
                        comptime!(::bad_econ_core::table::Reaching::EdgesAndCorners),
                    )
                }

                pub fn claim(&self, id: ::bad_econ_core::table::Unique<#name>) -> #row<A> {
                    #row::<A>::of(self.cells.claimed(id.row()))
                }

                #(#finders)*
            }
        };

        impl<A: 'static> ::bad_econ_core::system::SystemParam for #rows<A> {
            fn tables() -> Vec<&'static str> {
                vec![<#name as ::bad_econ_core::table::TableName>::NAME]
            }

            fn stand_ins() -> ::bad_econ_compute::system::StandIns {
                ::bad_econ_core::table::TableInput::stand_ins::<#name>()
            }

            fn fetch(unit: &::bad_econ_core::system::Unit<'_>) -> Self::ExpandType {
                #rows::<A>::__expand_of(
                    unit.scope,
                    ::bad_econ_core::table::CellsExpand::every::<#name>(unit),
                    ::bad_econ_core::table::TableInputExpand::count::<#name>(unit),
                    ::bad_econ_core::table::TableInputExpand::lattice::<#name>(unit),
                )
            }
        }

        #[derive(Clone, Debug, PartialEq)]
        #visibility struct #mirror {
            pub cells: ::bad_econ_core::table::Mirror,
        }

        #[allow(dead_code)]
        impl #mirror {
            #(#mirrored)*
        }

        impl From<::bad_econ_core::table::Mirror> for #mirror {
            fn from(cells: ::bad_econ_core::table::Mirror) -> Self {
                Self { cells }
            }
        }

        impl From<#mirror> for ::bad_econ_core::table::Mirror {
            fn from(mirror: #mirror) -> Self {
                mirror.cells
            }
        }
    }
}

fn markers(
    visibility: &Visibility,
    module: &Ident,
    table: &Type,
    label: &str,
    columns: &[ColumnField],
) -> TokenStream {
    let markers = columns.iter().map(|column| column.marker(table, label));
    quote! {
        #[allow(non_camel_case_types, unused_imports)]
        #visibility mod #module {
            use super::*;
            #(#markers)*
        }
    }
}

fn expand_table(item: &ItemStruct, growth: Growth, relation: TokenStream) -> Result<TokenStream> {
    let columns = columns(item)?;
    let visibility = &item.vis;
    let name = &item.ident;
    let label = name.to_string();
    let module = snake(name);
    let percent = growth.percent;
    let table: Type = parse_quote!(#name);
    let mirror = format_ident!("{name}Mirror");
    let markers = markers(visibility, &module, &table, &label, &columns);
    let schemas = columns.iter().map(|column| column.schema(&module));
    let views = views(visibility, name, &table, &columns);
    Ok(quote! {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #visibility struct #name;

        #markers

        impl ::bad_econ_core::table::TableName for #name {
            const NAME: &'static str = #label;
        }

        impl ::bad_econ_core::table::Table for #name {
            type Mirror = #mirror;

            fn schema() -> ::bad_econ_core::table::TableSchema {
                ::bad_econ_core::table::TableSchema {
                    name: #label,
                    spare_percent: #percent,
                    relation: #relation,
                    columns: vec![#(#schemas),*],
                }
            }
        }

        #views
    })
}

pub fn expand(arguments: TokenStream, item: TokenStream) -> Result<TokenStream> {
    expand_table(&parse2(item)?, parse2(arguments)?, quote!(None))
}

pub fn expand_relation(arguments: TokenStream, item: TokenStream) -> Result<TokenStream> {
    let Relation {
        source,
        target,
        slots,
    } = parse2(arguments)?;
    let mut item: ItemStruct = parse2(item)?;
    match &mut item.fields {
        Fields::Named(fields) => {
            fields.named.insert(
                0,
                parse_quote!(#[removed(Drop)] source: Option<Ref<#source>>),
            );
            fields.named.insert(
                1,
                parse_quote!(#[removed(Drop)] target: Option<Ref<#target>>),
            );
            Ok(())
        }
        fields => Err(syn::Error::new_spanned(
            fields,
            "a relation needs named columns",
        )),
    }?;
    let slots = slots.map_or_else(|| quote!(None), |slots| quote!(Some(#slots)));
    expand_table(
        &item,
        Growth { percent: 0 },
        quote! {
            Some(::bad_econ_core::table::RelationSchema {
                source: <#source as ::bad_econ_core::table::TableName>::NAME,
                target: <#target as ::bad_econ_core::table::TableName>::NAME,
                slots: #slots,
            })
        },
    )
}

pub fn expand_extension(arguments: TokenStream, item: TokenStream) -> Result<TokenStream> {
    let table: Type = parse2(arguments)?;
    let item: ItemStruct = parse2(item)?;
    let columns = columns(&item)?;
    let visibility = &item.vis;
    let name = &item.ident;
    let module = snake(name);
    let label = type_name(&table);
    let markers = markers(visibility, &module, &table, &label, &columns);
    let schemas = columns.iter().map(|column| column.schema(&module));
    let row_view = row_view(visibility, name, &table, quote!(), &columns);
    Ok(quote! {
        #visibility struct #name;

        #markers

        impl ::bad_econ_core::table::Extension for #name {
            type Table = #table;

            fn columns() -> Vec<::bad_econ_core::table::ColumnSchema> {
                vec![#(#schemas),*]
            }
        }

        #row_view
    })
}
