use super::{
    Input,
    chain::{Storage, closure},
    scan::Reads,
};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::BTreeSet;
use syn::{Error, Expr, ExprMethodCall, Result};

pub(super) enum Step {
    Allocate {
        amount: Box<Expr>,
        total: Box<Expr>,
        weight: Expr,
    },
    Scan(Expr),
}

#[derive(Default)]
pub(super) struct Ordered {
    steps: Vec<Step>,
}

impl Ordered {
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    pub fn expression(&self, arg: &Expr, storage: Storage) -> Result<Expr> {
        self.bind(arg, storage, &["__query_entry"])
    }

    pub fn bind(&self, arg: &Expr, storage: Storage, initial: &[&str]) -> Result<Expr> {
        let names = (0..self.steps.len())
            .map(|i| format!("__share_{i}"))
            .collect::<Vec<_>>();
        let bindings = initial
            .iter()
            .copied()
            .chain(names.iter().map(String::as_str))
            .collect::<Vec<_>>();
        closure(arg, storage, &bindings)
    }

    pub fn push(&mut self, call: &ExprMethodCall, storage: Storage) -> Result<()> {
        let input = match (call.method.to_string().as_str(), call.args.len()) {
            ("allocate", 3) => {
                let amount = Box::new(call.args[0].clone());
                let total = Box::new(call.args[1].clone());
                let weight = self.expression(&call.args[2], storage)?;
                Ok(Step::Allocate {
                    amount,
                    total,
                    weight,
                })
            }
            ("scan", 1) => self.expression(&call.args[0], storage).map(Step::Scan),
            _ => Err(Error::new_spanned(
                call,
                "use allocate(amount, total, weight) or scan(weight)",
            )),
        }?;
        let weight = match &input {
            Step::Allocate { weight, .. } | Step::Scan(weight) => weight,
        };
        if !Reads::accepts(weight) {
            Err(Error::new_spanned(
                weight,
                "a weight cannot modify the collection",
            ))?;
        }
        self.steps.push(input);
        Ok(())
    }

    pub fn expand(
        &self,
        inputs: &mut BTreeSet<Input>,
        element: &Expr,
        update: &TokenStream,
    ) -> TokenStream {
        let mut begin = TokenStream::new();
        let mut advance = TokenStream::new();
        for (i, step) in self.steps.iter().enumerate() {
            let state = format_ident!("__allocator_{i}");
            let share = format_ident!("__share_{i}");
            let engine = quote!(::bad_econ_core::model::query);
            let (weight, next) = match step {
                Step::Allocate {
                    amount,
                    total,
                    weight,
                } => {
                    begin.extend(
                        quote!(let mut #state = #engine::Allocation::new(#amount, #total);),
                    );
                    (weight, quote!(#state.next(&__query_group, __weight)))
                }
                Step::Scan(weight) => {
                    inputs.insert(Input::QueryFaults);
                    begin.extend(quote!(let mut #state = #engine::Prefix::empty();));
                    (
                        weight,
                        quote!(#state.next(&__query_group, __weight, &mut __query_faults)),
                    )
                }
            };
            advance.extend(quote! {
                let mut __weight = 0u64;
                if __round.active {
                    let __query_entry = #element;
                    __weight = #weight;
                }
                let #share = #next;
            });
        }
        quote! {
            #begin
            for __round in __query_group.rounds(0u32, __query_count) {
                let __query_index = __round.index;
                #advance
                if __round.active {
                    let __query_entry = #element;
                    #update
                }
            }
        }
    }
}
