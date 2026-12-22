use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Field, Fields, Ident, ItemStruct, Result, parse2};

fn fixed(field: &Field) -> bool {
    field.attrs.iter().any(|attribute| {
        attribute.path().is_ident("cube")
            && attribute
                .parse_args::<Ident>()
                .is_ok_and(|setting| setting == "comptime")
    })
}

pub fn expand(item: TokenStream) -> Result<TokenStream> {
    let item: ItemStruct = parse2(item)?;
    let fields = match &item.fields {
        Fields::Named(fields) => Ok(fields.named.iter().collect::<Vec<_>>()),
        fields => Err(syn::Error::new_spanned(
            fields,
            "parameters need named fields",
        )),
    }?;
    let attributes = &item.attrs;
    let visibility = &item.vis;
    let name = &item.ident;
    let launch = format_ident!("{name}Launch");
    let standing = format_ident!("{name}CompilationArg");
    let names = fields.iter().map(|field| &field.ident).collect::<Vec<_>>();
    let values = fields.iter().map(|field| &field.ty);
    let settings = fields.iter().map(|field| &field.attrs);
    let traced = match fields.iter().any(|field| fixed(field)) {
        true => quote! {
            fn stand_ins() -> ::bad_econ_compute::system::StandIns {
                ::bad_econ_compute::system::StandIns::supplied(
                    ::bad_econ_compute::system::ConfigId::of::<Self>(),
                )
            }
        },
        false => quote! {
            fn stand_ins() -> ::bad_econ_compute::system::StandIns {
                ::bad_econ_core::parameters::stand_ins::<Self>(#standing {
                    #(#names: Default::default(),)*
                })
            }
        },
    };
    Ok(quote! {
        #[derive(
            ::cubecl::prelude::CubeType,
            ::cubecl::prelude::CubeLaunch,
            ::bad_econ_compute::system::FrameArg,
            Clone,
            Copy,
            Debug,
            PartialEq,
        )]
        #[expand(derive(Clone, Copy))]
        #(#attributes)*
        #visibility struct #name {
            #(#(#settings)* pub #names: #values,)*
        }

        impl ::bad_econ_core::parameters::Parameters for #name {
            fn launch(self) -> <Self as ::cubecl::prelude::LaunchArg>::RuntimeArg {
                #launch {
                    #(#names: self.#names,)*
                }
            }
        }

        impl ::bad_econ_compute::system::SystemParam for #name {
            fn configs() -> Vec<::bad_econ_compute::system::ConfigId> {
                vec![::bad_econ_compute::system::ConfigId::of::<Self>()]
            }

            #traced

            fn fetch(unit: &::bad_econ_compute::system::Unit<'_>) -> Self::ExpandType {
                ::bad_econ_core::parameters::fetch::<Self>(unit)
            }
        }
    })
}
