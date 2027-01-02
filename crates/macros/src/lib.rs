mod bitwise;
mod bundle;
mod columns;
mod filter;
mod frame;
mod model;
mod parameters;
mod projection;
mod proof;
mod record;
#[cfg(feature = "economy-ledger")]
mod settlement;
mod shader;
mod states;
mod syntax;
mod system;
mod table;

use proc_macro::TokenStream;

fn expanded(result: syn::Result<proc_macro2::TokenStream>) -> TokenStream {
    result
        .unwrap_or_else(|error| error.to_compile_error())
        .into()
}

#[proc_macro_attribute]
pub fn bitwise(arguments: TokenStream, item: TokenStream) -> TokenStream {
    expanded(bitwise::expand(arguments.into(), item.into()))
}

#[proc_macro_attribute]
pub fn proven(arguments: TokenStream, item: TokenStream) -> TokenStream {
    expanded(proof::expand(arguments.into(), item.into()))
}

#[cfg(feature = "economy-ledger")]
#[proc_macro_attribute]
pub fn balanced(arguments: TokenStream, item: TokenStream) -> TokenStream {
    expanded(settlement::expand(arguments.into(), item.into()))
}

#[proc_macro_attribute]
pub fn calculation(_arguments: TokenStream, item: TokenStream) -> TokenStream {
    expanded(model::calculation::expand(item.into()))
}

#[proc_macro_attribute]
pub fn value(arguments: TokenStream, item: TokenStream) -> TokenStream {
    expanded(model::calculation::value(arguments.into(), item.into()))
}

#[proc_macro_attribute]
pub fn model(arguments: TokenStream, item: TokenStream) -> TokenStream {
    expanded(model::expand(arguments.into(), item.into()))
}

#[proc_macro_attribute]
pub fn table(arguments: TokenStream, item: TokenStream) -> TokenStream {
    expanded(table::expand(arguments.into(), item.into()))
}

#[proc_macro_attribute]
pub fn relation(arguments: TokenStream, item: TokenStream) -> TokenStream {
    expanded(table::expand_relation(arguments.into(), item.into()))
}

#[proc_macro_attribute]
pub fn extension(arguments: TokenStream, item: TokenStream) -> TokenStream {
    expanded(table::expand_extension(arguments.into(), item.into()))
}

#[proc_macro_attribute]
pub fn record(_arguments: TokenStream, item: TokenStream) -> TokenStream {
    expanded(record::expand(item.into()))
}

#[proc_macro_attribute]
pub fn parameters(_arguments: TokenStream, item: TokenStream) -> TokenStream {
    expanded(parameters::expand(item.into()))
}

#[proc_macro_attribute]
pub fn bundle(arguments: TokenStream, item: TokenStream) -> TokenStream {
    expanded(bundle::expand(arguments.into(), item.into()))
}

#[proc_macro_attribute]
pub fn states(_arguments: TokenStream, item: TokenStream) -> TokenStream {
    expanded(states::expand(item.into()))
}

#[proc_macro_attribute]
pub fn filter(arguments: TokenStream, item: TokenStream) -> TokenStream {
    expanded(filter::expand(arguments.into(), item.into()))
}

#[proc_macro_attribute]
pub fn system(arguments: TokenStream, item: TokenStream) -> TokenStream {
    expanded(system::expand(
        arguments.into(),
        item.into(),
        system::Source::Rule,
    ))
}

#[proc_macro_attribute]
pub fn device_system(arguments: TokenStream, item: TokenStream) -> TokenStream {
    expanded(system::expand(
        arguments.into(),
        item.into(),
        system::Source::Device,
    ))
}

#[proc_macro_attribute]
pub fn device_calculation(_arguments: TokenStream, item: TokenStream) -> TokenStream {
    expanded(shader::calculation(item.into()))
}

#[proc_macro_derive(ShaderRecord)]
pub fn shader_record(item: TokenStream) -> TokenStream {
    expanded(shader::record(item.into()))
}

#[proc_macro_derive(ShaderInput, attributes(fixed))]
pub fn shader_input(item: TokenStream) -> TokenStream {
    expanded(shader::input(item.into()))
}

#[proc_macro_derive(FrameArg, attributes(fixed))]
pub fn frame_arg(item: TokenStream) -> TokenStream {
    expanded(frame::expand(item.into()))
}

#[proc_macro]
pub fn projection(input: TokenStream) -> TokenStream {
    expanded(projection::expand(input.into()))
}

mod kernel;

#[proc_macro_derive(KernelType, attributes(fixed, expand))]
pub fn kernel_type(item: TokenStream) -> TokenStream {
    expanded(kernel::structure(item.into()))
}

#[proc_macro_derive(KernelArgs, attributes(fixed))]
pub fn kernel_args(item: TokenStream) -> TokenStream {
    expanded(kernel::arguments(item.into()))
}

#[proc_macro_derive(MutableValue)]
pub fn mutable_value(item: TokenStream) -> TokenStream {
    expanded(kernel::mutable(item.into()))
}

#[proc_macro_attribute]
pub fn device_fn(_: TokenStream, item: TokenStream) -> TokenStream {
    expanded(kernel::function(item.into()))
}
