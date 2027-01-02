use crate::{
    columns::{ColumnField, PartMark, RunField, Settlement, Width, type_name},
    syntax::{assigned, named_fields, setting},
};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{
    Fields, Ident, ItemStruct, LitInt, Path, Result, Token, Type, Visibility, parenthesized,
    parse::{Parse, ParseStream},
    parse_quote, parse2,
    punctuated::Punctuated,
};

struct PartSetting {
    name: Ident,
    standing: Option<Path>,
}

impl PartSetting {
    fn label(&self, table: &str) -> String {
        format!("{table}::{}", self.name)
    }

    fn schema(&self, table: &str) -> TokenStream {
        let name = self.label(table);
        let seats = format!("{name} seats");
        let taken = format!("{name} taken");
        let store = format!("{table} seats");
        let standing = self.standing.as_ref().map_or_else(
            || quote!(None),
            |standing| quote!(Some(<#standing as ::bad_econ_core::table::TableName>::NAME)),
        );
        quote! {
            ::bad_econ_core::table::PartSchema {
                name: #name,
                store: #store,
                seats: #seats,
                taken: #taken,
                standing: #standing,
            }
        }
    }
}

impl Parse for PartSetting {
    fn parse(input: ParseStream) -> Result<Self> {
        let name = input.parse()?;
        let standing = match input.is_empty() {
            true => None,
            false => {
                input.parse::<Token![,]>()?;
                Some(setting(input, "standing")?)
            }
        };
        Ok(Self { name, standing })
    }
}

enum Setting {
    Ledger,
    Narrow,
    SparePercent(u32),
    Within(Path),
    Part(PartSetting),
}

impl Parse for Setting {
    fn parse(input: ParseStream) -> Result<Self> {
        let name: Ident = input.parse()?;
        match name.to_string().as_str() {
            "ledger" => Ok(Self::Ledger),
            "narrow" => Ok(Self::Narrow),
            "within" => assigned(input).map(Self::Within),
            "part" => {
                let content;
                parenthesized!(content in input);
                content.parse().map(Self::Part)
            }
            "spare_percent" => assigned::<LitInt>(input)?
                .base10_parse()
                .map(Self::SparePercent),
            _ => Err(syn::Error::new(
                name.span(),
                "expected ledger, narrow, within, part or spare_percent",
            )),
        }
    }
}

#[derive(Default)]
struct TableArguments {
    ledger: bool,
    amounts: Width,
    percent: u32,
    within: Option<Path>,
    parts: Vec<PartSetting>,
}

impl TableArguments {
    fn part(&self, column: &ColumnField, table: &str) -> Result<Option<String>> {
        column
            .part
            .as_ref()
            .map(|PartMark { name, .. }| {
                self.parts
                    .iter()
                    .find(|part| part.name == *name)
                    .map(|part| part.label(table))
                    .ok_or_else(|| {
                        syn::Error::new(name.span(), format!("declare it with part({name})"))
                    })
            })
            .transpose()
    }
}

impl Parse for TableArguments {
    fn parse(input: ParseStream) -> Result<Self> {
        let settings = Punctuated::<Setting, Token![,]>::parse_terminated(input)?;
        Ok(settings
            .into_iter()
            .fold(Self::default(), |mut arguments, setting| {
                match setting {
                    Setting::Ledger => arguments.ledger = true,
                    Setting::Narrow => arguments.amounts = Width::Narrow,
                    Setting::SparePercent(percent) => arguments.percent = percent,
                    Setting::Within(base) => arguments.within = Some(base),
                    Setting::Part(part) => arguments.parts.push(part),
                }
                arguments
            }))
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
                Some(setting::<LitInt>(input, "max_per_source")?.base10_parse()?)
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
    named_fields(item, "a table needs named columns")?
        .iter()
        .map(ColumnField::parse)
        .collect()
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

fn by_id(table: &Type, visibility: Visibility) -> TokenStream {
    quote! {
        pub fn column<C: ::bad_econ_core::table::Column>(
            &self,
            #[comptime] id: ::bad_econ_core::table::ColumnId,
            key: u32,
        ) -> C {
            self.cells
                .get::<C>(comptime!(::bad_econ_core::table::column_of::<#table>(id)), key)
        }

        #visibility fn pick(
            &self,
            #[comptime] id: ::bad_econ_core::table::ColumnId,
            key: u32,
        ) -> ::bad_econ_core::table::Pick {
            self.cells.pick(comptime!(::bad_econ_core::table::column_of::<#table>(id)), key)
        }

        pub fn by_index(&self, index: u32) -> ::bad_econ_core::Ticks {
            self.cells.by_index::<#table>(index)
        }
    }
}

fn set_by_id(table: &Type, visibility: Visibility) -> TokenStream {
    quote! {
        #visibility fn set_column<C: ::bad_econ_core::table::Column>(
            &mut self,
            #[comptime] id: ::bad_econ_core::table::ColumnId,
            key: u32,
            value: C,
        ) {
            self.cells.set::<C>(
                comptime!(::bad_econ_core::table::column_of::<#table>(id)),
                key,
                value,
            );
        }
    }
}

struct Declared<'a> {
    columns: &'a [ColumnField],
    runs: &'a [RunField],
}

impl Declared<'_> {
    fn raw_access(&self) -> Visibility {
        self.columns
            .iter()
            .find_map(|column| match &column.mutations {
                Visibility::Public(_) => None,
                restricted => Some(restricted.clone()),
            })
            .unwrap_or_else(|| parse_quote!(pub))
    }

    fn commitments(&self, module: &Ident) -> TokenStream {
        let fields = self
            .columns
            .iter()
            .filter(|field| matches!(field.settlement, Settlement::Outstanding))
            .map(|field| &field.name)
            .collect::<Vec<_>>();
        match fields.is_empty() {
            true => quote!(),
            false => quote! {
                pub fn unsettled(&self) -> bool
                where #(A: ::bad_econ_core::table::Reads<#module::#fields>,)*
                {
                    false #(|| !bad_econ_compute::storage::words::equal(
                        self.#fields(), bad_econ_compute::storage::words::zero()
                    ))*
                }
            },
        }
    }

    fn getters(&self, module: &Ident, table: &Type) -> TokenStream {
        let columns = self.columns.iter().map(|column| column.getter(module));
        let runs = self.runs.iter().map(|run| run.getter(module));
        let by_id = by_id(table, self.raw_access());
        quote! {
            #(#columns)*
            #(#runs)*
            #by_id
        }
    }

    fn setters(&self, module: &Ident, table: &Type) -> TokenStream {
        let columns = self.columns.iter().map(|column| column.setters(module));
        let runs = self.runs.iter().map(|run| run.setters(module));
        let by_id = set_by_id(table, self.raw_access());
        quote! {
            #(#columns)*
            #(#runs)*
            #by_id
        }
    }
}

fn row_view(
    visibility: &Visibility,
    name: &Ident,
    table: &Type,
    identity: TokenStream,
    declared: &Declared<'_>,
) -> TokenStream {
    let module = snake(name);
    let row = format_ident!("{name}Row");
    let getters = declared.getters(&module, table);
    let setters = declared.setters(&module, table);
    let raw = declared.raw_access();
    quote! {
        #[derive(bad_econ_compute::kernel::prelude::KernelType)]
        #visibility struct #row<A: 'static = ::bad_econ_core::table::Traced> {
            cells: ::bad_econ_core::table::Cells,
            #[fixed]
            access: ::std::marker::PhantomData<A>,
        }

        const _: () = {
            #[allow(unused_imports)]
            use bad_econ_compute::kernel::prelude::*;

            #[bad_econ_compute::kernel::prelude::device_fn]
            #[allow(dead_code)]
            impl<A: 'static> #row<A> {
                pub fn of(cells: ::bad_econ_core::table::Cells) -> #row<A> {
                    #row::<A> {
                        cells,
                        access: comptime!(::std::marker::PhantomData),
                    }
                }

                #raw fn cells(&self) -> ::bad_econ_core::table::Cells {
                    self.cells.clone()
                }

                #identity

                #getters
                #setters
            }
        };

        impl<A: 'static> ::bad_econ_core::system::SystemParam for #row<A> {
            const VIEW: bad_econ_compute::system::View = bad_econ_compute::system::View::Own;

            fn tables() -> Vec<&'static str> {
                vec![<#table as ::bad_econ_core::table::TableName>::NAME]
            }

            fn stand_ins() -> bad_econ_compute::system::StandIns {
                ::bad_econ_core::table::TableInput::stand_ins::<#table>()
            }

            fn fetch(unit: &::bad_econ_core::system::Unit<'_>) -> Self::ExpandType {
                #row::<A>::__expand_of(unit.scope, ::bad_econ_core::table::CellsExpand::own::<#table>(unit))
            }
        }
    }
}

fn row_type(path: &Path) -> Path {
    let mut row = path.clone();
    row.segments
        .last_mut()
        .iter_mut()
        .for_each(|segment| segment.ident = format_ident!("{}Row", segment.ident));
    row
}

fn placement(name: &Ident, within: Option<&Path>) -> TokenStream {
    let row = format_ident!("{name}Row");
    let view = format_ident!("{name}View");
    match within {
        None => quote! {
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
        },
        Some(base) => {
            let base_row = row_type(base);
            quote! {
                pub fn of(&self, base: ::bad_econ_core::table::Ref<#base>) -> #view<A> {
                    #view::<A>::of(self.cells.overlaid(
                        base.row(),
                        comptime!(::bad_econ_core::table::Holding::Viewed),
                    ))
                }

                pub fn live_of(&self, base: ::bad_econ_core::table::Ref<#base>) -> #view<A> {
                    #view::<A>::of(self.cells.overlaid(
                        base.row(),
                        comptime!(::bad_econ_core::table::Holding::Live),
                    ))
                }

                pub fn beside<B: 'static>(&self, base: &#base_row<B>) -> #row<A> {
                    #row::<A>::of(self.cells.beside(&base.cells()))
                }

                pub fn claim_of(&self, base: ::bad_econ_core::table::Unique<#base>) -> #row<A> {
                    #row::<A>::of(self.cells.overlaid(
                        base.row(),
                        comptime!(::bad_econ_core::table::Holding::Claimed),
                    ))
                }

                pub fn base(
                    &self,
                    id: ::bad_econ_core::table::Ref<#name>,
                ) -> ::bad_econ_core::table::Ref<#base> {
                    ::bad_econ_core::table::Ref::<#base>::new(id.row() + self.cells.origin())
                }
            }
        }
    }
}

fn views(
    visibility: &Visibility,
    name: &Ident,
    table: &Type,
    declared: &Declared<'_>,
    within: Option<&Path>,
) -> TokenStream {
    let module = snake(name);
    let row = format_ident!("{name}Row");
    let rows = format_ident!("{name}s");
    let view = format_ident!("{name}View");
    let mirror = format_ident!("{name}Mirror");
    let getters = declared.getters(&module, table);
    let finders = declared
        .columns
        .iter()
        .map(|column| column.finder(&module, name));
    let mirrored = declared.columns.iter().map(|column| column.mirror(&module));
    let placement = placement(name, within);
    let commitments = declared.commitments(&module);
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

        pub fn view(&self) -> #view<A> {
            #view::<A>::of(self.cells.clone())
        }
    };
    let row_view = row_view(visibility, name, table, owned, declared);
    quote! {
        #row_view

        #[derive(bad_econ_compute::kernel::prelude::KernelType)]
        #visibility struct #view<A: 'static = ::bad_econ_core::table::Traced> {
            cells: ::bad_econ_core::table::Cells,
            #[fixed]
            access: ::std::marker::PhantomData<A>,
        }

        const _: () = {
            #[allow(unused_imports)]
            use bad_econ_compute::kernel::prelude::*;

            #[bad_econ_compute::kernel::prelude::device_fn]
            #[allow(dead_code)]
            impl<A: 'static> #view<A> {
                pub fn of(cells: ::bad_econ_core::table::Cells) -> #view<A> {
                    #view::<A> {
                        cells,
                        access: comptime!(::std::marker::PhantomData),
                    }
                }

                #identity

                #commitments
                #getters
            }
        };

        #[derive(bad_econ_compute::kernel::prelude::KernelType, Clone)]
        #[expand(derive(Clone))]
        #visibility struct #rows<A: 'static = ::bad_econ_core::table::Traced> {
            cells: ::bad_econ_core::table::Cells,
            count: u32,
            lattice: ::bad_econ_core::table::Lattice,
            #[fixed]
            access: ::std::marker::PhantomData<A>,
        }

        const _: () = {
            #[allow(unused_imports)]
            use bad_econ_compute::kernel::prelude::*;

            #[bad_econ_compute::kernel::prelude::device_fn]
            #[allow(dead_code)]
            impl<A: 'static> #rows<A> {
                pub fn held(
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

                pub fn joined(&self, id: ::bad_econ_core::table::Ref<#name>) -> #view<A> {
                    self.indexed(id.row())
                }

                pub fn indexed(&self, index: u32) -> #view<A> {
                    #view::<A>::of(self.cells.indexed(index))
                }

                pub fn live(&self, id: ::bad_econ_core::table::Ref<#name>) -> #view<A> {
                    #view::<A>::of(self.cells.live(id.row()))
                }

                #placement

                pub fn strand(&self, index: u32) -> ::bad_econ_core::table::Strand {
                    self.cells.strand::<#name>(index)
                }

                pub fn claim(&self, id: ::bad_econ_core::table::Unique<#name>) -> #row<A> {
                    #row::<A>::of(self.cells.claimed(id.row()))
                }

                pub fn edit(&self, id: ::bad_econ_core::table::Ref<#name>) -> #row<A> {
                    #row::<A>::of(self.cells.edited::<#name>(id.row()))
                }

                pub fn claim_row(&self, id: ::bad_econ_core::table::Ref<#name>) -> #row<A> {
                    #row::<A>::of(self.cells.edited::<#name>(id.row()))
                }

                pub fn claim_at(&self, id: ::bad_econ_core::table::Ref<#name>) -> #row<A> {
                    #row::<A>::of(self.cells.claimed(id.row()))
                }

                #(#finders)*
            }
        };

        impl<A: 'static> ::bad_econ_core::system::SystemParam for #rows<A> {
            fn row_source()->Option<bad_econ_compute::system::row::Source> {
                Some(bad_econ_compute::system::row::Source {
                    table: <#name as ::bad_econ_core::table::TableName>::NAME,
                    kind: |cell| <#name as ::bad_econ_core::table::Table>::schema().row_kind(cell),
                })
            }

            fn tables() -> Vec<&'static str> {
                vec![<#name as ::bad_econ_core::table::TableName>::NAME]
            }

            fn stand_ins() -> bad_econ_compute::system::StandIns {
                ::bad_econ_core::table::TableInput::stand_ins::<#name>()
            }

            fn fetch(unit: &::bad_econ_core::system::Unit<'_>) -> Self::ExpandType {
                #rows::<A>::__expand_held(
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

fn expand_table(
    item: &ItemStruct,
    arguments: TableArguments,
    relation: TokenStream,
) -> Result<TokenStream> {
    let visibility = &item.vis;
    let name = &item.ident;
    let declaration = quote! {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #visibility struct #name;
    };
    declared_table(item, arguments, relation, declaration)
}

fn declared_table(
    item: &ItemStruct,
    arguments: TableArguments,
    relation: TokenStream,
    declaration: TokenStream,
) -> Result<TokenStream> {
    let columns = columns(item)?;
    let runs = RunField::all(&columns)?;
    let ledger_checks = columns
        .iter()
        .filter(|column| {
            !column.policies.is_empty()
                && (arguments.ledger || matches!(column.settlement, Settlement::Outstanding))
        })
        .map(ColumnField::ledger_check);
    let visibility = &item.vis;
    let name = &item.ident;
    let label = name.to_string();
    let module = snake(name);
    let percent = arguments.percent;
    let table: Type = parse_quote!(#name);
    let mirror = format_ident!("{name}Mirror");
    let markers = markers(visibility, &module, &table, &label, &columns);
    let schemas = columns
        .iter()
        .map(|column| {
            let part = arguments.part(column, &label)?;
            Ok(column.schema(&module, part.as_deref(), arguments.amounts))
        })
        .collect::<Result<Vec<_>>>()?;
    let parts = arguments.parts.iter().map(|part| part.schema(&label));
    let keys = runs.iter().map(|run| run.declaration(visibility, &module));
    let laid = runs.iter().map(RunField::schema);
    let declared = Declared {
        columns: &columns,
        runs: &runs,
    };
    let views = views(
        visibility,
        name,
        &table,
        &declared,
        arguments.within.as_ref(),
    );
    Ok(quote! {
        #declaration

        #(#ledger_checks)*
        #markers

        #(#keys)*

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
                    runs: vec![#(#laid),*],
                    parts: vec![#(#parts),*],
                }
            }
        }

        #views
    })
}

pub fn entity(item: &ItemStruct, declaration: TokenStream, percent: u32) -> Result<TokenStream> {
    let arguments = TableArguments {
        percent,
        amounts: Width::Narrow,
        ..TableArguments::default()
    };
    declared_table(item, arguments, quote!(None), declaration)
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
        TableArguments::default(),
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
    columns
        .iter()
        .flat_map(|column| &column.runs)
        .next()
        .map_or(Ok(()), |run| {
            Err(syn::Error::new(
                run.name.span(),
                "runs are declared on tables, not on extensions",
            ))
        })?;
    let visibility = &item.vis;
    let name = &item.ident;
    let module = snake(name);
    let label = type_name(&table);
    let markers = markers(visibility, &module, &table, &label, &columns);
    let arguments = TableArguments::default();
    let schemas = columns
        .iter()
        .map(|column| {
            arguments.part(column, &label)?;
            Ok(column.schema(&module, None, arguments.amounts))
        })
        .collect::<Result<Vec<_>>>()?;
    let declared = Declared {
        columns: &columns,
        runs: &[],
    };
    let row_view = row_view(visibility, name, &table, quote!(), &declared);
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
