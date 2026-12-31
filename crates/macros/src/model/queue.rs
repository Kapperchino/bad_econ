use super::{Model, population::Input};
use crate::{
    columns::{argument, type_name},
    syntax::marked,
};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::{BTreeMap, BTreeSet};
use syn::{
    Block, Error, Expr, ExprMethodCall, Fields, Ident, ItemStruct, Member, Result, Type,
    parse_quote, parse2,
};

struct Payload {
    binding: Ident,
    values: Vec<Ident>,
    empty: Expr,
}

pub(super) struct Queue {
    payload: Option<Payload>,
    columns: Vec<Ident>,
}

impl Queue {
    pub fn expand(item: &mut ItemStruct) -> Result<BTreeMap<Ident, Self>> {
        let mut queues = BTreeMap::new();
        if let Fields::Named(fields) = &mut item.fields {
            for field in std::mem::take(&mut fields.named) {
                match &field.ty {
                    Type::Array(array) if marked(&field.attrs, "queue") => {
                        let payload = argument(&array.elem, "Scheduled");
                        let count = match (&*array.elem, &array.len) {
                            (Type::Path(path), Expr::Lit(lit))
                                if (path.path.is_ident("u32") || payload.is_some())
                                    && let syn::Lit::Int(n) = &lit.lit =>
                            {
                                n.base10_parse::<usize>()?
                            }
                            _ => Err(Error::new_spanned(
                                array,
                                "use [u32; N] or [Scheduled<T>; N] with a positive literal queue size",
                            ))?,
                        };
                        if count == 0 || field.attrs.iter().any(|a| !matches!(a.path().get_ident(), Some(id) if id == "queue" || id == "doc")) {
                            Err(Error::new_spanned(&field,"use #[queue] alone on a nonempty deadline array"))?;
                        }
                        let name = field.ident.as_ref().expect("named field");
                        let columns = (0..count)
                            .map(|i| format_ident!("__deadline_{name}_{i}"))
                            .collect::<Vec<_>>();
                        for column in &columns {
                            fields.named.push(parse_quote!(pub #column: u32));
                        }
                        let payload = payload
                            .map(|ty| {
                                let empty = match type_name(ty).as_str() {
                                    "u32" => parse_quote!(0u32),
                                    "i32" => parse_quote!(0i32),
                                    "u64" => parse_quote!(0u64),
                                    _ => Err(Error::new_spanned(
                                        ty,
                                        "scheduled payloads support u32, i32 and u64",
                                    ))?,
                                };
                                let values = (0..count)
                                    .map(|i| format_ident!("__value_{name}_{i}"))
                                    .collect::<Vec<_>>();
                                for value in &values {
                                    fields.named.push(parse_quote!(pub #value: #ty));
                                }
                                Ok::<_, Error>(Payload {
                                    values,
                                    empty,
                                    binding: format_ident!("__event_{name}"),
                                })
                            })
                            .transpose()?;
                        queues.insert(name.clone(), Self { columns, payload });
                    }
                    _ => fields.named.push(field),
                }
            }
        }
        Ok(queues)
    }

    pub fn store(&self, name: &Ident) -> TokenStream {
        let setters = self
            .columns
            .iter()
            .map(|column| format_ident!("set_{column}"));
        let slots = 0..self.columns.len();
        match &self.payload {
            None => quote!(#(rows.#setters(index, self.#name[#slots]);)*),
            Some(payload) => {
                let values = payload.values.iter().map(|v| format_ident!("set_{v}"));
                quote!(#(
                    rows.#setters(index, self.#name[#slots].due);
                    rows.#values(index, self.#name[#slots].payload);
                )*)
            }
        }
    }

    pub fn load(&self) -> TokenStream {
        let columns = &self.columns;
        match &self.payload {
            None => quote!([#(rows.#columns(index)),*]),
            Some(payload) => {
                let values = &payload.values;
                quote!([#(Scheduled { due: rows.#columns(index), payload: rows.#values(index) }),*])
            }
        }
    }

    pub fn initialize(model: &Model, target: &Ident, record: &mut syn::ExprStruct) -> Result<()> {
        for field in std::mem::take(&mut record.fields) {
            match &field.member {
                Member::Named(name) if let Some(queue) = model.queue(target, name) => {
                    if let Some(payload) = &queue.payload {
                        let empty = &payload.empty;
                        let initial: Expr = parse_quote!(Scheduled::default());
                        match &field.expr {
                            Expr::Repeat(repeat)
                                if *repeat.expr == initial
                                    && let Expr::Lit(lit) = &*repeat.len
                                    && let syn::Lit::Int(n) = &lit.lit
                                    && n.base10_parse::<usize>()? == queue.columns.len() =>
                            {
                                for (column, value) in queue.columns.iter().zip(&payload.values) {
                                    record.fields.push(parse_quote!(#column: 0u32));
                                    record.fields.push(parse_quote!(#value: #empty));
                                }
                            }
                            _ => Err(Error::new_spanned(
                                &field,
                                "initialize a spawned event queue with [Scheduled::default(); N]",
                            ))?,
                        }
                        continue;
                    }
                    let values = match &field.expr {
                        Expr::Array(array) if array.elems.len() == queue.columns.len() => {
                            array.elems.iter().collect::<Vec<_>>()
                        }
                        Expr::Repeat(repeat)
                            if let Expr::Lit(lit) = &*repeat.len
                                && let syn::Lit::Int(n) = &lit.lit
                                && n.base10_parse::<usize>()? == queue.columns.len()
                                && matches!(*repeat.expr, Expr::Lit(_)) =>
                        {
                            vec![&*repeat.expr; queue.columns.len()]
                        }
                        _ => Err(Error::new_spanned(
                            &field,
                            "supply the queue's deadlines or [0; N]",
                        ))?,
                    };
                    for (column, value) in queue.columns.iter().zip(values) {
                        record.fields.push(parse_quote!(#column: #value));
                    }
                }
                _ => record.fields.push(field),
            }
        }
        Ok(())
    }

    pub fn consume(&self, body: &Block) -> Block {
        let columns = &self.columns;
        match &self.payload {
            Some(Payload {
                binding,
                values,
                empty,
            }) => {
                let due = columns
                    .iter()
                    .map(|c| format_ident!("{c}_due"))
                    .collect::<Vec<_>>();
                let saved = values
                    .iter()
                    .map(|v| format_ident!("{v}_saved"))
                    .collect::<Vec<_>>();
                let slots = 0..columns.len() as u32;
                let count = columns.len() as u32;
                parse_quote!({
                    #(
                        let #due = self.#columns != 0 && self.#columns <= self.day() + 1;
                        let #saved = self.#values;
                        if #due {
                            self.#columns = 0u32;
                            self.#values = #empty;
                        }
                    )*
                    for __slot in 0u32..#count {
                        let mut #binding = #empty;
                        let mut __dispatch = false;
                        #(if __slot == #slots && #due {
                            #binding = #saved;
                            __dispatch = true;
                        })*
                        if __dispatch #body
                    }
                })
            }
            None => parse_quote!({
                let mut __due = 0u32;
                #(if self.#columns != 0 && self.#columns <= self.day() + 1 {
                    self.#columns = 0u32;
                    __due += 1;
                })*
                for _ in 0u32..__due #body
            }),
        }
    }

    pub fn operation(&self, call: &ExprMethodCall, inputs: &mut BTreeSet<Input>) -> Result<Expr> {
        let columns = &self.columns;
        match (call.method.to_string().as_str(), call.args.len()) {
            ("payload", 0) if let Some(payload) = &self.payload => {
                let binding = &payload.binding;
                Ok(parse_quote!(#binding))
            }
            ("schedule", size) if size == 1 + usize::from(self.payload.is_some()) => {
                let prepared = call.args.get(1).map(|value| quote!(let __value = #value;));
                let store = (0..columns.len()).map(|i| {
                    self.payload.as_ref().map(|payload| {
                        let field = &payload.values[i];
                        quote!(self.#field = __value;)
                    })
                });
                inputs.insert(Input::Clock);
                inputs.insert(Input::QueryFaults);
                let delay = &call.args[0];
                parse2(quote!({
                    let __deadline = ::bad_econ_core::model::deadline(__clock.day(), #delay, &mut __query_faults);
                    #prepared
                    let mut __queued = false;
                    #(if !__queued && self.#columns == 0 {
                        self.#columns = __deadline;
                        #store
                        __queued = true;
                    })*
                    __query_faults.raise(comptime!(::bad_econ_core::fault::FaultId::of::<::bad_econ_core::table::SeatsExhausted>()), !__queued);
                }))
            }
            ("cancel", 0 | 1) if let Some(Payload { values, empty, .. }) = &self.payload => {
                match call.args.first() {
                    Some(value) => Ok(parse_quote!({
                        let __cancel = #value;
                        #(if self.#values == __cancel {
                            self.#columns = 0u32;
                            self.#values = #empty;
                        })*
                    })),
                    None => Ok(parse_quote!({ #(self.#columns = 0u32; self.#values = #empty;)* })),
                }
            }
            ("cancel", 0) => Ok(parse_quote!({ #(self.#columns = 0u32;)* })),
            ("pending", 0) => Ok(parse_quote!(0u32 #(+ ((self.#columns != 0) as u32))*)),
            _ => Err(Error::new_spanned(
                call,
                "use schedule(delay[, payload]), pending(), payload() or cancel() on a queue",
            )),
        }
    }
}
