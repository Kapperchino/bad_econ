use crate::syntax::{comptime, named_fields};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{ItemStruct, Result, parse2};

pub fn expand(item: TokenStream) -> Result<TokenStream> {
    let mut item: ItemStruct = parse2(item)?;
    crate::model::calculation::fields(&mut item);
    let fields = named_fields(&item, "parameters need named fields")?;
    let attributes = &item.attrs;
    let visibility = &item.vis;
    let name = &item.ident;
    let launch = format_ident!("{name}Launch");
    let standing = format_ident!("{name}CompilationArg");
    let names = fields.iter().map(|field| &field.ident).collect::<Vec<_>>();
    let values = fields.iter().map(|field| &field.ty);
    let settings = fields.iter().map(|field| &field.attrs);
    let traced = match fields.iter().any(comptime) {
        true => quote! {
            fn stand_ins() -> bad_econ_compute::system::StandIns {
                bad_econ_compute::system::StandIns::supplied(
                    bad_econ_compute::system::ConfigId::of::<Self>(),
                )
            }
        },
        false => quote! {
            fn stand_ins() -> bad_econ_compute::system::StandIns {
                ::bad_econ_core::parameters::stand_ins::<Self>(#standing {
                    #(#names: Default::default(),)*
                })
            }
        },
    };
    Ok(quote! {
        #[derive(
            bad_econ_compute::kernel::prelude::KernelType,
            bad_econ_compute::kernel::prelude::KernelArgs,
            bad_econ_compute::system::FrameArg,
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
            fn launch(self) -> <Self as bad_econ_compute::kernel::prelude::LaunchArg>::RuntimeArg {
                #launch {
                    #(#names: self.#names,)*
                }
            }
        }

        impl bad_econ_compute::system::SystemParam for #name {
            fn configs() -> Vec<bad_econ_compute::system::ConfigId> {
                vec![bad_econ_compute::system::ConfigId::of::<Self>()]
            }

            #traced

            fn fetch(unit: &bad_econ_compute::system::Unit<'_>) -> Self::ExpandType {
                ::bad_econ_core::parameters::fetch::<Self>(unit)
            }
        }
    })
}
