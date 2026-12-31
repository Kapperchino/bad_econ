use crate::{syntax::named_fields, table::snake};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{Error, Expr, Ident, ItemStruct, Result, parse_quote};

pub(super) enum Stage {
    Update,
    Spawn(Ident),
    Despawn,
}

impl Stage {
    pub fn spawn(&mut self, model: &super::Model, owner: &Ident, value: &Expr) -> Result<Expr> {
        let mut literal = match value {
            Expr::Struct(literal) => Ok(literal.clone()),
            _ => Err(Error::new_spanned(value, "spawn takes an entity literal")),
        }?;
        let entity = literal
            .path
            .get_ident()
            .ok_or_else(|| Error::new_spanned(&literal.path, "use the entity name"))?;
        let target = match entity == "Self" {
            true => owner.clone(),
            false => entity.clone(),
        };
        let record = format_ident!("__New{target}");
        super::queue::Queue::initialize(model, &target, &mut literal)?;
        literal.path = parse_quote!(#record);
        self.change(Self::Spawn(target), value)?;
        Ok(parse_quote!(__events.emit(#literal)))
    }

    pub fn despawn(&mut self, owner: &Ident, expr: &Expr) -> Result<Expr> {
        self.change(Self::Despawn, expr)?;
        Ok(parse_quote!(__events.emit(Despawn::<#owner>::new(__entity.id()))))
    }

    fn change(&mut self, next: Self, expr: &Expr) -> Result<()> {
        match self {
            Self::Update => {
                *self = next;
                Ok(())
            }
            _ => Err(Error::new_spanned(
                expr,
                "use one spawn or despawn per method",
            )),
        }
    }

    pub fn parameter(&self, owner: &Ident) -> TokenStream {
        match self {
            Self::Update => quote!(),
            Self::Despawn => quote!(mut __events: Emit<Despawn<#owner>>,),
            Self::Spawn(target) => {
                let record = format_ident!("__New{target}");
                quote!(mut __events: Emit<#record>,)
            }
        }
    }

    pub fn step(
        &self,
        owner: &Ident,
        name: &Ident,
        timing: &super::timing::Timing,
    ) -> Result<TokenStream> {
        match (self, timing.cadence()) {
            (Self::Update, Some(cadence)) => Ok(quote!(builder.step_every(#cadence, #name);)),
            (Self::Update, None) => Ok(quote!(builder.step(#name);)),
            (Self::Despawn, None) => Ok(quote!(builder.despawn::<#owner>(#name);)),
            (Self::Spawn(target), None) => {
                let create = format_ident!("__spawn_{}", snake(target));
                Ok(quote!(builder.spawn::<#target, _, _>(#name, #create);))
            }
            (_, Some(_)) => Err(Error::new_spanned(
                name,
                "use #[when(timer)] or self.day() inside a lifecycle method",
            )),
        }
    }
}

pub(super) fn initializer(item: &ItemStruct, reset: TokenStream) -> Result<TokenStream> {
    let mut item = item.clone();
    super::queue::Queue::expand(&mut item)?;
    let entity = &item.ident;
    let row = format_ident!("{entity}Row");
    let record = format_ident!("__New{entity}");
    let create = format_ident!("__spawn_{}", snake(entity));
    let fields = named_fields(&item, "an entity needs named fields")?;
    let names = fields
        .iter()
        .filter_map(|field| field.ident.as_ref())
        .collect::<Vec<_>>();
    let types = fields.iter().map(|field| &field.ty);
    let setters = names.iter().map(|name| format_ident!("set_{name}"));
    Ok(quote! {
        #[::bad_econ_core::record]
        pub struct #record {
            #(#names: #types,)*
        }

        #[::bad_econ_core::system(over = Stream<#record>)]
        fn #create(value: #record, mut child: #row) {
            #(child.#setters(value.#names);)*
            #reset
        }
    })
}

fn emission(stmt: &syn::Stmt) -> bool {
    matches!(stmt, syn::Stmt::Expr(Expr::MethodCall(call), _)
        if matches!(&*call.receiver, Expr::Path(path) if path.path.is_ident("self"))
            && matches!(call.method.to_string().as_str(), "spawn" | "despawn")
            && call.args.iter().all(super::query::Reads::accepts))
}

fn bound(expr: &Expr) -> Option<u32> {
    match expr {
        Expr::Lit(number) if let syn::Lit::Int(value) = &number.lit => value.base10_parse().ok(),
        _ => None,
    }
}

fn mutation(stmt: &syn::Stmt) -> bool {
    match stmt {
        syn::Stmt::Expr(Expr::Assign(set), _) => {
            super::rule::own(&set.left).is_some() && super::query::Reads::accepts(&set.right)
        }
        syn::Stmt::Expr(Expr::Binary(set), _) => {
            super::query::assignment(&set.op)
                && super::rule::own(&set.left).is_some()
                && super::query::Reads::accepts(&set.right)
        }
        _ => false,
    }
}

#[derive(Clone, Copy)]
enum Position {
    Opening,
    Final,
}

#[derive(Default)]
struct Events {
    emissions: usize,
    loops: usize,
}

impl<'ast> syn::visit::Visit<'ast> for Events {
    fn visit_stmt(&mut self, stmt: &'ast syn::Stmt) {
        self.emissions += usize::from(emission(stmt));
        self.loops += usize::from(matches!(stmt, syn::Stmt::Expr(Expr::ForLoop(_), _)));
        syn::visit::visit_stmt(self, stmt);
    }
}

fn emissions(stmts: &[syn::Stmt], position: Position) -> Option<Vec<syn::Block>> {
    let mut output = Vec::<syn::Block>::new();
    let mut prefix = Vec::new();
    let end = stmts
        .iter()
        .rposition(|stmt| !mutation(stmt))
        .map_or(0, |index| index + 1);
    let (events, writes) = stmts.split_at(end);
    (writes.is_empty() || matches!(position, Position::Final)).then_some(())?;
    for (at, stmt) in events.iter().enumerate() {
        match stmt {
            syn::Stmt::Local(local)
                if matches!(&local.pat, syn::Pat::Ident(binding) if binding.mutability.is_none())
                    && local.init.as_ref().is_some_and(|init| {
                        init.diverge.is_none() && super::query::Reads::accepts(&init.expr)
                    }) =>
            {
                prefix.push(stmt);
            }
            syn::Stmt::Expr(Expr::If(branch), _) if super::query::Reads::accepts(&branch.cond) => {
                let test = &branch.cond;
                let next = match (position, &branch.else_branch, at + 1 == events.len()) {
                    (Position::Final, None, true) => Position::Final,
                    _ => Position::Opening,
                };
                for body in emissions(&branch.then_branch.stmts, next)? {
                    output.push(parse_quote!({ #(#prefix)* if #test #body }));
                }
                if let Some((_, other)) = &branch.else_branch {
                    let alternatives = match &**other {
                        Expr::Block(block) => emissions(&block.block.stmts, Position::Opening),
                        _ => emissions(
                            &[syn::Stmt::Expr((**other).clone(), None)],
                            Position::Opening,
                        ),
                    }?;
                    for body in alternatives {
                        output.push(parse_quote!({ #(#prefix)* if !(#test) #body }));
                    }
                }
            }
            syn::Stmt::Expr(Expr::ForLoop(walk), _)
                if let Expr::Range(range) = &*walk.expr
                    && matches!(range.limits, syn::RangeLimits::HalfOpen(_))
                    && let syn::Pat::Ident(binding) = &*walk.pat =>
            {
                let first = bound(range.start.as_ref()?)?;
                let end = bound(range.end.as_ref()?)?;
                let count = end.checked_sub(first)? as usize;
                let body = emissions(&walk.body.stmts, Position::Opening)?;
                (count > 0 && !body.is_empty() && count.checked_mul(body.len())? <= 64)
                    .then_some(())?;
                let name = &binding.ident;
                for value in first..end {
                    for event in &body {
                        let statements = &event.stmts;
                        output.push(
                            parse_quote!({ #(#prefix)* let #name = #value; #(#statements)* }),
                        );
                    }
                }
            }
            event if emission(event) => output.push(parse_quote!({ #(#prefix)* #event })),
            _ => None?,
        }
    }
    if !writes.is_empty() {
        output.last_mut()?.stmts.extend_from_slice(writes);
    }
    Some(output)
}

pub(super) fn split(method: syn::ImplItemFn) -> Vec<syn::ImplItemFn> {
    let eligible = method.attrs.iter().all(|attr| attr.path().is_ident("doc"))
        && method.sig.receiver().is_some()
        && matches!(method.sig.output, syn::ReturnType::Default);
    let mut usage = Events::default();
    syn::visit::Visit::visit_block(&mut usage, &method.block);
    match (eligible && usage.emissions > 0)
        .then(|| emissions(&method.block.stmts, Position::Final))
        .flatten()
    {
        Some(events) if events.len() > 1 || usage.loops > 0 => events
            .into_iter()
            .enumerate()
            .map(|(slot, block)| {
                let mut part = method.clone();
                part.sig.ident = format_ident!("{}_event_{slot}", method.sig.ident);
                part.block = block;
                part
            })
            .collect(),
        _ => vec![method],
    }
}
