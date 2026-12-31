use super::{Model, population::Input};
use crate::syntax::marked;
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::{BTreeMap, BTreeSet};
use syn::{
    Block, Error, Expr, ExprMethodCall, Fields, Ident, ItemStruct, Member, Result, Type,
    parse_quote, parse2,
};

pub(super) struct Queue {
    columns: Vec<Ident>,
}

impl Queue {
    pub fn expand(item: &mut ItemStruct) -> Result<BTreeMap<Ident, Self>> {
        let mut queues = BTreeMap::new();
        if let Fields::Named(fields) = &mut item.fields {
            for field in std::mem::take(&mut fields.named) {
                match &field.ty {
                    Type::Array(array) if marked(&field.attrs, "queue") => {
                        let count = match (&*array.elem, &array.len) {
                            (Type::Path(path), Expr::Lit(lit))
                                if path.path.is_ident("u32")
                                    && let syn::Lit::Int(n) = &lit.lit =>
                            {
                                n.base10_parse::<usize>()?
                            }
                            _ => Err(Error::new_spanned(
                                array,
                                "use [u32; N] with a positive literal queue size",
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
                        queues.insert(name.clone(), Self { columns });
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
        quote!(#(rows.#setters(index, self.#name[#slots]);)*)
    }

    pub fn load(&self) -> TokenStream {
        let columns = &self.columns;
        quote!([#(rows.#columns(index)),*])
    }

    pub fn initialize(model: &Model, target: &Ident, record: &mut syn::ExprStruct) -> Result<()> {
        for field in std::mem::take(&mut record.fields) {
            match &field.member {
                Member::Named(name) if let Some(queue) = model.queue(target, name) => {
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
        parse_quote!({
            let mut __due = 0u32;
            #(if self.#columns != 0 && self.#columns <= self.day() + 1 {
                self.#columns = 0u32;
                __due += 1;
            })*
            for _ in 0u32..__due #body
        })
    }

    pub fn operation(&self, call: &ExprMethodCall, inputs: &mut BTreeSet<Input>) -> Result<Expr> {
        let columns = &self.columns;
        match (call.method.to_string().as_str(), call.args.len()) {
            ("schedule", 1) => {
                inputs.insert(Input::Clock);
                inputs.insert(Input::QueryFaults);
                let delay = &call.args[0];
                parse2(quote!({
                    let __deadline = ::bad_econ_core::model::deadline(__clock.day(), #delay, &mut __query_faults);
                    let mut __queued = false;
                    #(if !__queued && self.#columns == 0 {
                        self.#columns = __deadline;
                        __queued = true;
                    })*
                    __query_faults.raise(comptime!(::bad_econ_core::fault::FaultId::of::<::bad_econ_core::table::SeatsExhausted>()), !__queued);
                }))
            }
            ("cancel", 0) => Ok(parse_quote!({ #(self.#columns = 0u32;)* })),
            ("pending", 0) => Ok(parse_quote!(0u32 #(+ ((self.#columns != 0) as u32))*)),
            _ => Err(Error::new_spanned(
                call,
                "use schedule(delay), pending() or cancel() on a queue",
            )),
        }
    }
}
