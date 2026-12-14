use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{
    Attribute, Expr, Field, GenericArgument, Ident, Path, PathArguments, Result, Type, TypePath,
    parse_quote, spanned::Spanned,
};

pub enum Keys {
    Single,
    One(Type),
    Two(Type, Type),
}

pub enum Arithmetic {
    Checked,
    Plain,
}

pub struct ColumnField {
    pub name: Ident,
    pub value: Type,
    pub keys: Keys,
    pub policies: Vec<Type>,
    pub underflow: Type,
    pub removal: Option<Expr>,
    pub arithmetic: Arithmetic,
    pub opening: Opening,
    pub identity: Identity,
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

fn attribute<T: syn::parse::Parse>(attributes: &[Attribute], name: &str) -> Result<Option<T>> {
    attributes
        .iter()
        .find(|attribute| attribute.path().is_ident(name))
        .map(|attribute| attribute.parse_args::<T>())
        .transpose()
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
        let policies = field
            .attrs
            .iter()
            .filter(|attribute| attribute.path().is_ident("policy"))
            .map(|attribute| attribute.parse_args::<Type>())
            .collect::<Result<Vec<_>>>()?;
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
        let arithmetic = match type_name(&value).as_str() {
            "Ticks" => Arithmetic::Checked,
            _ => Arithmetic::Plain,
        };
        let opening = match field
            .attrs
            .iter()
            .any(|attribute| attribute.path().is_ident("opening"))
        {
            true => Opening::Supplied,
            false => Opening::Derived,
        };
        let identity = match (
            field
                .attrs
                .iter()
                .any(|attribute| attribute.path().is_ident("identity")),
            &arithmetic,
            &keys,
        ) {
            (false, ..) => Ok(Identity::None),
            (true, Arithmetic::Checked, Keys::Single) => Ok(Identity::Assigned),
            (true, ..) => Err(syn::Error::new(
                field.ty.span(),
                "an identity is one Ticks per row",
            )),
        }?;
        Ok(Self {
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
        quote! {
            #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
            pub struct #name;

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

    pub fn schema(&self, module: &Ident) -> TokenStream {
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
        quote! {
            pub fn #name(&self, #parameters) -> #value
            where
                A: ::bad_econ_core::table::Reads<#marker>,
            {
                let key = #index;
                self.cells.get::<#value>(#id, key)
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
        let name = &self.name;
        let value = &self.value;
        let marker = quote!(#module::#name);
        let parameters = self.key_parameters();
        let index = self.key_index(&marker);
        let id = quote!(comptime!(<#marker as ::bad_econ_core::table::ColumnMarker>::ID));
        let setter = format_ident!("set_{name}");
        let taker = format_ident!("take_{name}");
        let checked = match self.arithmetic {
            Arithmetic::Plain => quote!(),
            Arithmetic::Checked => {
                let adder = format_ident!("add_{name}");
                let subtracter = format_ident!("sub_{name}");
                let underflow = &self.underflow;
                quote! {
                    pub fn #adder(&mut self, #parameters amount: #value)
                    where
                        A: ::bad_econ_core::table::Writes<#marker>,
                    {
                        let key = #index;
                        self.cells.add(#id, key, amount);
                    }

                    pub fn #subtracter(&mut self, #parameters amount: #value)
                    where
                        A: ::bad_econ_core::table::Writes<#marker>,
                    {
                        let key = #index;
                        self.cells.subtract(
                            #id,
                            key,
                            amount,
                            comptime!(::bad_econ_core::fault::FaultId::of::<#underflow>()),
                        );
                    }

                    pub fn #taker(&mut self, #parameters) -> #value
                    where
                        A: ::bad_econ_core::table::Writes<#marker>,
                    {
                        let key = #index;
                        self.cells.take(#id, key)
                    }
                }
            }
        };
        quote! {
            pub fn #setter(&mut self, #parameters value: #value)
            where
                A: ::bad_econ_core::table::Writes<#marker>,
            {
                let key = #index;
                self.cells.set::<#value>(#id, key, value);
            }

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
        quote! {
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
