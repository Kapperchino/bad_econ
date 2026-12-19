mod columns;
mod filter;
mod frame;
mod record;
mod system;
mod table;

use proc_macro::TokenStream;

fn expanded(result: syn::Result<proc_macro2::TokenStream>) -> TokenStream {
    result
        .unwrap_or_else(|error| error.to_compile_error())
        .into()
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
pub fn filter(arguments: TokenStream, item: TokenStream) -> TokenStream {
    expanded(filter::expand(arguments.into(), item.into()))
}

#[proc_macro_attribute]
pub fn system(arguments: TokenStream, item: TokenStream) -> TokenStream {
    expanded(system::expand(arguments.into(), item.into()))
}

#[proc_macro_derive(FrameArg, attributes(cube))]
pub fn frame_arg(item: TokenStream) -> TokenStream {
    expanded(frame::expand(item.into()))
}
