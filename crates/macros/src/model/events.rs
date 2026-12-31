use super::population;
use crate::syntax::{attribute, marked};
use std::collections::BTreeSet;
use syn::{
    Error, Expr, Fields, FnArg, Ident, ImplItem, Item, Pat, Result, Type, parse_quote,
    visit_mut::{self, VisitMut},
};

struct Send<'a> {
    events: &'a BTreeSet<Ident>,
    error: Option<Error>,
}

impl VisitMut for Send<'_> {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        visit_mut::visit_expr_mut(self, expr);
        if let Expr::MethodCall(call) = expr
            && matches!(&*call.receiver,Expr::Path(path) if path.path.is_ident("self"))
            && call.method == "send"
        {
            match call.args.len() {
                2 if let Expr::Struct(mut event) = call.args[1].clone()
                    && event
                        .path
                        .get_ident()
                        .is_some_and(|name| self.events.contains(name)) =>
                {
                    let delay = &call.args[0];
                    event
                        .fields
                        .push(parse_quote!(deliver_on: self.event_deadline(#delay)));
                    event.fields.push(parse_quote!(cancelled: false));
                    *expr = parse_quote!(self.spawn(#event));
                }
                _ => {
                    self.error = Some(Error::new_spanned(
                        call,
                        "send a delay and an #[event] literal",
                    ))
                }
            }
        }
    }
}

pub(super) fn expand(items: &mut Vec<Item>) -> Result<()> {
    let mut events = BTreeSet::new();
    for item in items.iter_mut() {
        if let Item::Struct(entity) = item
            && marked(&entity.attrs, "event")
        {
            entity.attrs.retain(|attr| !attr.path().is_ident("event"));
            let Fields::Named(fields) = &mut entity.fields else {
                Err(Error::new_spanned(entity, "events have named fields"))?
            };
            fields.named.push(parse_quote!(pub deliver_on:u32));
            fields.named.push(parse_quote!(pub cancelled:bool));
            events.insert(entity.ident.clone());
        }
    }
    for item in items.iter_mut() {
        if let Item::Impl(implementation) = item {
            let owner = population::name(&implementation.self_ty)?;
            for member in &mut implementation.items {
                if let ImplItem::Fn(method) = member {
                    let mut send = Send {
                        events: &events,
                        error: None,
                    };
                    send.visit_block_mut(&mut method.block);
                    if let Some(error) = send.error {
                        Err(error)?;
                    }
                    if let Some(link) = attribute::<Ident>(&method.attrs, "on")? {
                        method.attrs.retain(|attr| !attr.path().is_ident("on"));
                        let Some(FnArg::Typed(input)) = method.sig.inputs.iter_mut().nth(1) else {
                            Err(Error::new_spanned(&method.sig, "take an event after self"))?
                        };
                        let Pat::Ident(binding) = &*input.pat else {
                            Err(Error::new_spanned(&input.pat, "name the event"))?
                        };
                        let event = &binding.ident;
                        let source = population::name(&input.ty)?;
                        if !events.contains(&source) || owner == source {
                            Err(Error::new_spanned(
                                &input.ty,
                                "subscribe to a separate #[event] population",
                            ))?;
                        }
                        let ty: Type = parse_quote!(&[#source]);
                        let body = &method.block;
                        method.block = parse_quote!({
                            for #event in __messages.related(|mail| mail.#link)
                                .filter(|mail| !mail.cancelled && mail.deliver_on <= self.day()) #body
                        });
                        input.pat = parse_quote!(__messages);
                        *input.ty = ty;
                    }
                }
            }
        }
    }
    for event in events {
        items.push(parse_quote!(impl #event {
            fn expire_event(&self) {
                if self.cancelled || self.deliver_on <= self.day() {
                    self.despawn();
                }
            }
        }));
    }
    Ok(())
}
