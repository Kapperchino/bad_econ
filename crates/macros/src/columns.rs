use crate::{
    syntax::{attribute, every_attribute, marked, setting},
    table::snake,
};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{
    Expr, Field, GenericArgument, Ident, LitInt, Path, PathArguments, Result, Token, Type,
    TypePath, Visibility,
    parse::{Parse, ParseStream},
    parse_quote,
    spanned::Spanned,
};

pub enum Keys {
    Single,
    One(Type),
    Two(Type, Type),
}

#[derive(Clone, Copy)]
pub enum Arithmetic {
    Checked,
    Wide,
    Plain,
    None,
}

impl Arithmetic {
    fn of(value: &Type) -> Self {
        match type_name(value).as_str() {
            "Ticks" => Self::Checked,
            "u64" => Self::Wide,
            "u32" | "i32" | "f32" | "Vec2" | "Vec3" => Self::Plain,
            _ => Self::None,
        }
    }
}

pub enum Settlement {
    Ordinary,
    Outstanding,
}

pub struct ColumnField {
    pub settlement: Settlement,
    pub name: Ident,
    pub mutations: Visibility,
    pub value: Type,
    pub keys: Keys,
    pub policies: Vec<Type>,
    pub underflow: Type,
    pub removal: Option<Expr>,
    pub arithmetic: Arithmetic,
    pub opening: Opening,
    pub identity: Identity,
    pub sight: Option<Expr>,
    pub runs: Vec<RunMark>,
    pub part: Option<PartMark>,
    pub width: Width,
}

pub struct PartMark {
    pub name: Ident,
    keys: Option<Type>,
}

impl Parse for PartMark {
    fn parse(input: ParseStream) -> Result<Self> {
        let name = input.parse()?;
        let keys = match input.is_empty() {
            true => None,
            false => {
                input.parse::<Token![,]>()?;
                Some(setting(input, "keys")?)
            }
        };
        Ok(Self { name, keys })
    }
}

pub struct RunMark {
    pub name: Ident,
    count: usize,
}

impl Parse for RunMark {
    fn parse(input: ParseStream) -> Result<Self> {
        let name = input.parse()?;
        input.parse::<Token![,]>()?;
        let count = input.parse::<LitInt>()?.base10_parse()?;
        Ok(Self { name, count })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Identity {
    None,
    Assigned,
}

pub enum Opening {
    Supplied,
    Derived,
}

#[derive(Clone, Copy, Default)]
pub enum Width {
    Narrow,
    #[default]
    Whole,
}

fn generic<'a>(ty: &'a Type, name: &str) -> Option<Vec<&'a Type>> {
    match ty {
        Type::Path(TypePath { path, .. }) => path
            .segments
            .last()
            .filter(|segment| segment.ident == name)
            .and_then(|segment| match &segment.arguments {
                PathArguments::AngleBracketed(arguments) => Some(
                    arguments
                        .args
                        .iter()
                        .filter_map(|argument| match argument {
                            GenericArgument::Type(ty) => Some(ty),
                            _ => None,
                        })
                        .collect(),
                ),
                _ => None,
            }),
        _ => None,
    }
}

pub fn argument<'a>(ty: &'a Type, name: &str) -> Option<&'a Type> {
    generic(ty, name).and_then(|arguments| arguments.first().copied())
}

pub fn value_type(ty: &Type) -> Type {
    argument(ty, "Option")
        .and_then(|inner| argument(inner, "Ref"))
        .map_or_else(
            || ty.clone(),
            |target| parse_quote!(::bad_econ_core::table::Link<#target>),
        )
}

pub fn path_name(path: &Path) -> String {
    path.segments
        .last()
        .map(|segment| segment.ident.to_string())
        .unwrap_or_default()
}

pub fn type_name(ty: &Type) -> String {
    match ty {
        Type::Path(TypePath { path, .. }) => path_name(path),
        _ => String::new(),
    }
}

pub fn link_target(ty: &Type) -> Option<&Type> {
    ["Link", "Ref", "Unique"]
        .into_iter()
        .find_map(|name| argument(ty, name))
}

impl ColumnField {
    pub fn parse(field: &Field) -> Result<Self> {
        let name = field
            .ident
            .clone()
            .ok_or_else(|| syn::Error::new(field.span(), "columns need names"))?;
        let (keys, value) = match generic(&field.ty, "Indexed").as_deref() {
            Some([Type::Tuple(pair), value]) if pair.elems.len() == 2 => Ok((
                Keys::Two(pair.elems[0].clone(), pair.elems[1].clone()),
                value_type(value),
            )),
            Some([key, value]) => Ok((Keys::One((*key).clone()), value_type(value))),
            Some(_) => Err(syn::Error::new(
                field.ty.span(),
                "expected Indexed<Key, Value>",
            )),
            None => Ok((Keys::Single, value_type(&field.ty))),
        }?;
        let policies = every_attribute(&field.attrs, "policy")?;
        let mutations = match marked(&field.attrs, "ledger") {
            true => parse_quote!(pub(crate)),
            false => parse_quote!(pub),
        };
        let underflow = attribute::<Type>(&field.attrs, "underflow")?
            .unwrap_or_else(|| parse_quote!(::bad_econ_core::fault::ArithmeticUnderflow));
        let removal = attribute::<Expr>(&field.attrs, "removed")?;
        let refused = removal.as_ref().and_then(|removal| {
            let name = quote!(#removal).to_string();
            match (type_name(&value).as_str(), name.as_str()) {
                ("Unique" | "Ref", "Clear") => {
                    Some("only an Option<Ref<T>> can be cleared when its target is removed")
                }
                ("Unique", "Heir") => Some("an heir could receive a Unique row twice"),
                _ => None,
            }
        });
        refused.map_or(Ok(()), |reason| {
            Err(syn::Error::new(field.ty.span(), reason))
        })?;
        let arithmetic = Arithmetic::of(&value);
        let opening = match marked(&field.attrs, "opening") {
            true => Opening::Supplied,
            false => Opening::Derived,
        };
        let identity = match (marked(&field.attrs, "identity"), &arithmetic, &keys) {
            (false, ..) => Ok(Identity::None),
            (true, Arithmetic::Checked, Keys::Single) => Ok(Identity::Assigned),
            (true, ..) => Err(syn::Error::new(
                field.ty.span(),
                "an identity is one Ticks per row",
            )),
        }?;
        let settlement = match (marked(&field.attrs, "commitment"), &arithmetic, &keys) {
            (false, ..) => Ok(Settlement::Ordinary),
            (true, Arithmetic::Checked, Keys::Single) => Ok(Settlement::Outstanding),
            _ => Err(syn::Error::new_spanned(
                field,
                "a commitment must be a scalar Ticks column",
            )),
        }?;
        let sight = attribute::<Expr>(&field.attrs, "sight")?;
        let runs = every_attribute(&field.attrs, "run")?;
        let part = attribute::<PartMark>(&field.attrs, "part")?;
        match (part.as_ref().and_then(|part| part.keys.as_ref()), &keys) {
            (None, _) | (Some(_), Keys::One(_)) => Ok(()),
            (Some(subset), _) => Err(syn::Error::new(
                subset.span(),
                "only a column with one key can keep some of its keys in a part",
            )),
        }?;
        let width = match (marked(&field.attrs, "wide"), &arithmetic, identity) {
            (false, Arithmetic::Checked | Arithmetic::Wide, Identity::None) => Width::Narrow,
            _ => Width::Whole,
        };
        Ok(Self {
            settlement,
            runs,
            mutations,
            part,
            width,
            sight,
            identity,
            name,
            value,
            keys,
            policies,
            underflow,
            removal,
            arithmetic,
            opening,
        })
    }

    pub fn ledger_check(&self) -> TokenStream {
        let name = &self.name;
        let policies = &self.policies;
        let outstanding = matches!(self.settlement, Settlement::Outstanding);
        let protected = !matches!(self.mutations, Visibility::Public(_));
        quote! {
            const _: () = {
                let held = false #(|| <#policies as ::bad_econ_core::policy::Policy>::CONSERVED)*;
                let reset = false #(|| <#policies as ::bad_econ_core::policy::Policy>::RESETS)*;
                assert!(!#outstanding || !reset, concat!("cannot reset outstanding commitment: ", stringify!(#name)));
                assert!(!held || #protected, concat!("conserved column needs #[ledger]: ", stringify!(#name)));
                assert!(!held || !reset, concat!("cannot reset conserved column: ", stringify!(#name)));
            };
        }
    }

    fn runs_along(&self, first: &Self) -> bool {
        let value = &self.value;
        let leading = &first.value;
        matches!(self.keys, Keys::Single)
            && self.identity == Identity::None
            && self.part.as_ref().map(|part| &part.name)
                == first.part.as_ref().map(|part| &part.name)
            && quote!(#value).to_string() == quote!(#leading).to_string()
    }

    fn key_parameters(&self) -> TokenStream {
        match &self.keys {
            Keys::Single => quote!(),
            Keys::One(key) => quote!(key: ::bad_econ_core::table::At<#key>,),
            Keys::Two(outer, inner) => quote! {
                outer: ::bad_econ_core::table::At<#outer>,
                inner: ::bad_econ_core::table::At<#inner>,
            },
        }
    }

    fn key_index(&self, marker: &TokenStream) -> TokenStream {
        match &self.keys {
            Keys::Single => quote!(0u32),
            Keys::One(_) => quote!(key.index()),
            Keys::Two(..) => quote! {
                self.cells.pair_key(
                    comptime!(<#marker as ::bad_econ_core::table::ColumnMarker>::ID),
                    outer.index(),
                    inner.index(),
                )
            },
        }
    }

    fn extents(&self) -> TokenStream {
        match &self.keys {
            Keys::Single => quote!([1u32.into(), 1u32.into()]),
            Keys::One(key) => quote! {
                [<#key as ::bad_econ_core::table::Key>::COUNT, 1u32.into()]
            },
            Keys::Two(outer, inner) => quote! {
                [
                    <#outer as ::bad_econ_core::table::Key>::COUNT,
                    <#inner as ::bad_econ_core::table::Key>::COUNT,
                ]
            },
        }
    }

    pub fn marker(&self, table: &Type, table_name: &str) -> TokenStream {
        let name = &self.name;
        let value = &self.value;
        let label = name.to_string();
        let sighted = self.sight.as_ref().map_or_else(
            || quote!(),
            |reach| {
                quote! {
                    impl ::bad_econ_core::near::Sighted for #name {
                        const SIGHT: ::bad_econ_core::near::Sight =
                            ::bad_econ_core::near::Sight::new(#reach);
                    }
                }
            },
        );
        quote! {
            #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
            pub struct #name;

            #sighted

            impl ::bad_econ_core::table::ColumnMarker for #name {
                type Table = #table;
                type Value = #value;
                const ID: ::bad_econ_core::table::ColumnId = ::bad_econ_core::table::ColumnId {
                    table: #table_name,
                    name: #label,
                };
            }
        }
    }

    pub fn schema(&self, module: &Ident, part: Option<&str>, amounts: Width) -> TokenStream {
        let name = &self.name;
        let value = &self.value;
        let policies = &self.policies;
        let extents = self.extents();
        let opening = match self.opening {
            Opening::Supplied => quote!(.opening()),
            Opening::Derived => quote!(),
        };
        let identity = match self.identity {
            Identity::Assigned => quote!(.identity()),
            Identity::None => quote!(),
        };
        let sight = self.sight.as_ref().map_or_else(
            || quote!(),
            |_| {
                quote! {
                    .sight(<#module::#name as ::bad_econ_core::near::Sighted>::SIGHT)
                }
            },
        );
        let subset = self.part.as_ref().and_then(|part| part.keys.as_ref());
        let part = match (part, subset, &self.keys) {
            (None, ..) => quote!(),
            (Some(part), Some(subset), Keys::One(key)) => {
                quote!(.shared::<#key, #subset>(#part))
            }
            (Some(part), ..) => quote!(.part(#part)),
        };
        let width = match (amounts, self.width) {
            (Width::Narrow, Width::Narrow) => quote!(.narrow()),
            _ => quote!(),
        };
        let link = match (link_target(&self.value), &self.removal) {
            (None, _) => quote!(None),
            (Some(target), removal) => {
                let removal = removal.as_ref().map_or_else(
                    || match generic(&self.value, "Link") {
                        Some(_) => quote!(Clear),
                        None => quote!(Fault),
                    },
                    |removal| quote!(#removal),
                );
                quote! {
                    Some(::bad_econ_core::table::LinkSchema {
                        target: <#target as ::bad_econ_core::table::TableName>::NAME,
                        removal: ::bad_econ_core::table::Removal::#removal,
                        bias: <#value as ::bad_econ_core::table::Column>::LINK_BIAS,
                    })
                }
            }
        };
        quote! {
            ::bad_econ_core::table::ColumnSchema::new::<#value>(
                <#module::#name as ::bad_econ_core::table::ColumnMarker>::ID,
                #extents,
                #link,
            )
            #(.policy::<#policies>())*
            #opening
            #identity
            #sight
            #part
            #width
        }
    }

    pub fn finder(&self, module: &Ident, table: &Ident) -> TokenStream {
        let marker = {
            let name = &self.name;
            quote!(#module::#name)
        };
        match self.identity {
            Identity::None => quote!(),
            Identity::Assigned => quote! {
                pub fn find(&self, identity: ::bad_econ_core::Ticks) -> ::bad_econ_core::table::Link<#table>
                where
                    A: ::bad_econ_core::table::Reads<#marker>,
                {
                    self.cells.find::<#table>(
                        comptime!(<#marker as ::bad_econ_core::table::ColumnMarker>::ID),
                        identity,
                        self.count,
                    )
                }
            },
        }
    }

    pub fn getter(&self, module: &Ident) -> TokenStream {
        let name = &self.name;
        let value = &self.value;
        let marker = quote!(#module::#name);
        let parameters = self.key_parameters();
        let index = self.key_index(&marker);
        let id = quote!(comptime!(<#marker as ::bad_econ_core::table::ColumnMarker>::ID));
        let get = match (&self.keys, argument(value, "Ref")) {
            (Keys::Single, Some(target)) => quote!(self.cells.reference::<#target>(#id)),
            _ => quote! {
                let key = #index;
                self.cells.get::<#value>(#id, key)
            },
        };
        quote! {
            pub fn #name(&self, #parameters) -> #value
            where
                A: ::bad_econ_core::table::Reads<#marker>,
            {
                #get
            }
        }
    }

    pub fn setters(&self, module: &Ident) -> TokenStream {
        match self.identity {
            Identity::Assigned => quote!(),
            Identity::None => self.changes(module),
        }
    }

    fn changes(&self, module: &Ident) -> TokenStream {
        let visibility = &self.mutations;
        let name = &self.name;
        let value = &self.value;
        let marker = quote!(#module::#name);
        let parameters = self.key_parameters();
        let index = self.key_index(&marker);
        let id = quote!(comptime!(<#marker as ::bad_econ_core::table::ColumnMarker>::ID));
        let setter = format_ident!("set_{name}");
        let prefix = match visibility {
            Visibility::Public(_) => "",
            _ => "post_",
        };
        let adder = format_ident!("{prefix}add_{name}");
        let subtracter = format_ident!("{prefix}sub_{name}");
        let taker = format_ident!("take_{name}");
        let writable = |method: TokenStream| match visibility {
            Visibility::Public(_) => method,
            _ => TokenStream::new(),
        };
        let ticks = |narrow: TokenStream, native: TokenStream| {
            let underflow = &self.underflow;
            let take = writable(quote! {
                #visibility fn #taker(&mut self, #parameters) -> #value
                where
                    A: ::bad_econ_core::table::Writes<#marker>,
                {
                    let key = #index;
                    #native
                }
            });
            quote! {
                #visibility fn #adder(&mut self, #parameters amount: #value)
                where
                    A: ::bad_econ_core::table::Writes<#marker>,
                {
                    let key = #index;
                    self.cells.add(#id, key, #narrow);
                }

                #visibility fn #subtracter(&mut self, #parameters amount: #value)
                where
                    A: ::bad_econ_core::table::Writes<#marker>,
                {
                    let key = #index;
                    self.cells.subtract(
                        #id,
                        key,
                        #narrow,
                        comptime!(::bad_econ_core::fault::FaultId::of::<#underflow>()),
                    );
                }

                #take
            }
        };
        let checked = match self.arithmetic {
            Arithmetic::None => quote!(),
            Arithmetic::Checked => ticks(quote!(amount), quote!(self.cells.take(#id, key))),
            Arithmetic::Wide => ticks(
                quote!(::bad_econ_core::table::narrowed(amount)),
                quote!(::bad_econ_core::table::native(self.cells.take(#id, key))),
            ),
            Arithmetic::Plain => quote! {
                #visibility fn #adder(&mut self, #parameters amount: #value)
                where
                    A: ::bad_econ_core::table::Writes<#marker>,
                {
                    let key = #index;
                    let held = self.cells.get::<#value>(#id, key);
                    self.cells.set::<#value>(#id, key, held + amount);
                }

                #visibility fn #subtracter(&mut self, #parameters amount: #value)
                where
                    A: ::bad_econ_core::table::Writes<#marker>,
                {
                    let key = #index;
                    let held = self.cells.get::<#value>(#id, key);
                    self.cells.set::<#value>(#id, key, held - amount);
                }
            },
        };
        let set = writable(quote! {
            #visibility fn #setter(&mut self, #parameters value: #value)
            where
                A: ::bad_econ_core::table::Writes<#marker>,
            {
                let key = #index;
                self.cells.set::<#value>(#id, key, value);
            }
        });
        quote! {
            #set
            #checked
        }
    }

    pub fn mirror(&self, module: &Ident) -> TokenStream {
        let name = &self.name;
        let value = &self.value;
        let marker = quote!(#module::#name);
        let setter = format_ident!("set_{name}");
        let (parameters, keys) = match &self.keys {
            Keys::Single => (quote!(), quote!([0, 0])),
            Keys::One(_) => (quote!(key: usize,), quote!([key, 0])),
            Keys::Two(..) => (quote!(outer: usize, inner: usize,), quote!([outer, inner])),
        };
        let filler = format_ident!("fill_{name}");
        let filled = match &self.keys {
            Keys::Single => quote! {
                pub fn #filler(
                    &mut self,
                    values: impl IntoIterator<Item = <#value as ::bad_econ_core::table::Column>::Host>,
                ) {
                    self.cells.fill::<#marker>(values);
                }
            },
            Keys::One(_) | Keys::Two(..) => quote!(),
        };
        quote! {
            #filled

            pub fn #name(&self, row: usize, #parameters) -> <#value as ::bad_econ_core::table::Column>::Host {
                self.cells.get::<#marker>(row, #keys)
            }

            pub fn #setter(
                &mut self,
                row: usize,
                #parameters
                value: <#value as ::bad_econ_core::table::Column>::Host,
            ) {
                self.cells.set::<#marker>(row, #keys, value);
            }
        }
    }
}

pub struct RunField {
    key: Ident,
    value: Type,
    arithmetic: Arithmetic,
    columns: Vec<Ident>,
}

impl RunField {
    pub fn all(columns: &[ColumnField]) -> Result<Vec<Self>> {
        columns
            .iter()
            .enumerate()
            .flat_map(|(at, column)| {
                column
                    .runs
                    .iter()
                    .map(move |mark| Self::new(&columns[at..], mark))
            })
            .collect()
    }

    fn new(columns: &[ColumnField], mark: &RunMark) -> Result<Self> {
        let first = &columns[0];
        let block = columns
            .get(..mark.count)
            .filter(|block| !block.is_empty())
            .filter(|block| block.iter().all(|column| column.runs_along(first)))
            .filter(|block| block.iter().all(|column| matches!(column.mutations, Visibility::Public(_))))
            .ok_or_else(|| {
                syn::Error::new(
                    mark.name.span(),
                    format!(
                        "a run of {} needs that many writable single columns of one type side by side in one part",
                        mark.count
                    ),
                )
            })?;
        Ok(Self {
            key: mark.name.clone(),
            value: first.value.clone(),
            arithmetic: first.arithmetic,
            columns: block.iter().map(|column| column.name.clone()).collect(),
        })
    }

    fn markers(&self, module: &Ident) -> Vec<TokenStream> {
        self.columns
            .iter()
            .map(|column| quote!(#module::#column))
            .collect()
    }

    pub fn declaration(&self, visibility: &Visibility, module: &Ident) -> TokenStream {
        let key = &self.key;
        let label = key.to_string();
        let count = self.columns.len() as u32;
        let markers = self.markers(module);
        quote! {
            #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
            #visibility struct #key;

            impl ::bad_econ_core::table::Key for #key {
                const COUNT: ::bad_econ_core::table::KeyCount =
                    ::bad_econ_core::table::KeyCount::Fixed(#count);
            }

            impl #key {
                pub const RUN: ::bad_econ_core::table::Run = ::bad_econ_core::table::Run {
                    name: #label,
                    columns: &[#(<#markers as ::bad_econ_core::table::ColumnMarker>::ID),*],
                };
            }
        }
    }

    pub fn schema(&self) -> TokenStream {
        let key = &self.key;
        quote!(#key::RUN)
    }

    pub fn getter(&self, module: &Ident) -> TokenStream {
        let key = &self.key;
        let value = &self.value;
        let name = snake(key);
        let markers = self.markers(module);
        quote! {
            pub fn #name(&self, key: ::bad_econ_core::table::At<#key>) -> #value
            where
                #(A: ::bad_econ_core::table::Reads<#markers>,)*
            {
                self.cells.run_get::<#value>(comptime!(#key::RUN), key.index())
            }
        }
    }

    pub fn setters(&self, module: &Ident) -> TokenStream {
        let key = &self.key;
        let value = &self.value;
        let name = snake(key);
        let setter = format_ident!("set_{name}");
        let adder = format_ident!("add_{name}");
        let subtracter = format_ident!("sub_{name}");
        let markers = self.markers(module);
        let bounds = quote!(#(A: ::bad_econ_core::table::Writes<#markers>,)*);
        let added = |amount: TokenStream| {
            quote! {
                pub fn #adder(&mut self, key: ::bad_econ_core::table::At<#key>, amount: #value)
                where
                    #bounds
                {
                    self.cells.run_add(comptime!(#key::RUN), key.index(), #amount);
                }

                pub fn #subtracter(&mut self, key: ::bad_econ_core::table::At<#key>, amount: #value)
                where
                    #bounds
                {
                    self.cells.run_subtract(comptime!(#key::RUN), key.index(), #amount);
                }
            }
        };
        let adds = match self.arithmetic {
            Arithmetic::None => quote!(),
            Arithmetic::Checked => added(quote!(amount)),
            Arithmetic::Wide => added(quote!(::bad_econ_core::table::narrowed(amount))),
            Arithmetic::Plain => quote! {
                pub fn #adder(&mut self, key: ::bad_econ_core::table::At<#key>, amount: #value)
                where
                    #bounds
                {
                    let held = self.cells.run_get::<#value>(comptime!(#key::RUN), key.index());
                    self.cells
                        .run_set::<#value>(comptime!(#key::RUN), key.index(), held + amount);
                }
            },
        };
        quote! {
            pub fn #setter(&mut self, key: ::bad_econ_core::table::At<#key>, value: #value)
            where
                #bounds
            {
                self.cells.run_set::<#value>(comptime!(#key::RUN), key.index(), value);
            }

            #adds
        }
    }
}
