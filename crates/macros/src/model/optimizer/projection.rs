use super::{Effect, Scalar, Symbols};
use crate::model::ir::{Functions, Helper, flow, references};
use crate::syntax::marked;
use quote::{format_ident, quote};
use std::collections::{BTreeMap, BTreeSet};
use syn::{
    Block, Expr, FnArg, Ident, ImplItem, Item, Member, Pat, ReturnType, Signature, Stmt, Token,
    Type, parse_quote,
    punctuated::Punctuated,
    visit_mut::{self, VisitMut},
};

struct Field {
    name: Ident,
    ty: Type,
    body: Block,
}

fn fields(
    sig: &Signature,
    block: &Block,
    symbols: &Symbols,
    records: &BTreeMap<Ident, syn::Fields>,
) -> Option<Vec<Field>> {
    let ReturnType::Type(_, ty) = &sig.output else {
        None?
    };
    let Type::Path(path) = &**ty else { None? };
    let record = records.get(path.path.get_ident()?)?;
    let (Stmt::Expr(Expr::Struct(result), None), prefix) = block.stmts.split_last()? else {
        None?
    };
    (result.path == path.path
        && result.rest.is_none()
        && result.fields.len() == record.len()
        && sig.generics.params.is_empty()
        && sig
            .receiver()
            .is_none_or(|r| r.reference.is_some() && r.mutability.is_none()))
    .then_some(())?;
    result
        .fields
        .iter()
        .map(|field| {
            let Member::Named(name) = &field.member else {
                None?
            };
            let ty = &record.iter().find(|f| f.ident.as_ref() == Some(name))?.ty;
            (Scalar::declared(ty) != Scalar::Unknown && field.attrs.is_empty()).then_some(())?;
            let value = &field.expr;
            let mut body: Block = parse_quote!({ #(#prefix)* #value });
            let helper = Helper::summarize(symbols, sig, &body)?;
            (helper.effect == Effect::Pure).then_some(())?;
            helper
                .columns
                .iter()
                .all(|column| {
                    symbols
                        .fields
                        .get(column)
                        .is_some_and(|ty| *ty != Scalar::Unknown)
                })
                .then_some(())?;
            let dead = flow::unused(&body, &(0..prefix.len()).collect());
            body.stmts = body
                .stmts
                .into_iter()
                .enumerate()
                .filter_map(|(i, stmt)| (!dead.contains(&i)).then_some(stmt))
                .collect();
            Some(Field {
                name: name.clone(),
                ty: ty.clone(),
                body,
            })
        })
        .collect()
}

struct Specialization {
    name: Ident,
    unused: BTreeSet<usize>,
}

impl Specialization {
    fn new(name: Ident, sig: &mut Signature, body: &Block) -> Self {
        let mut used = BTreeSet::new();
        references(quote!(#body), &mut used);
        let mut unused = BTreeSet::new();
        let receiver = usize::from(sig.receiver().is_some());
        sig.inputs = std::mem::take(&mut sig.inputs)
            .into_iter()
            .enumerate()
            .filter_map(|(i, input)| match &input {
                FnArg::Typed(arg)
                    if let Pat::Ident(param) = &*arg.pat
                        && !used.contains(&param.ident) =>
                {
                    unused.insert(i - receiver);
                    None
                }
                _ => Some(input),
            })
            .collect();
        Self { name, unused }
    }

    fn apply(&self, args: &mut Punctuated<Expr, Token![,]>, symbols: &Symbols) -> Option<Ident> {
        for &i in &self.unused {
            let arg = args.iter().nth(i)?;
            let column = symbols.field(arg).and_then(|name| symbols.fields.get(name));
            (matches!(arg, Expr::Lit(_) | Expr::Path(_))
                || column.is_some_and(|ty| *ty != Scalar::Unknown))
            .then_some(())?;
        }
        *args = std::mem::take(args)
            .into_iter()
            .enumerate()
            .filter_map(|(i, arg)| (!self.unused.contains(&i)).then_some(arg))
            .collect();
        Some(self.name.clone())
    }
}

#[derive(Default)]
struct Projections {
    names: BTreeMap<Ident, BTreeMap<Ident, Specialization>>,
    used: BTreeSet<Ident>,
}

impl Projections {
    fn select(
        &mut self,
        function: &Ident,
        field: &Ident,
        args: &mut Punctuated<Expr, Token![,]>,
        symbols: &Symbols,
    ) -> Option<Ident> {
        let name = self.names.get(function)?.get(field)?.apply(args, symbols)?;
        self.used.insert(name.clone());
        Some(name)
    }

    fn specialize(
        &mut self,
        sig: &mut Signature,
        field: Field,
        reserved: &mut BTreeSet<Ident>,
    ) -> Block {
        let name = format_ident!("project_{}_{}", sig.ident, field.name);
        let unique = std::iter::once(name.clone())
            .chain((1..).map(|i| format_ident!("{name}_{i}")))
            .find(|id| reserved.insert(id.clone()))
            .expect("distinct projection");
        self.names.entry(sig.ident.clone()).or_default().insert(
            field.name,
            Specialization::new(unique.clone(), sig, &field.body),
        );
        sig.ident = unique;
        let ty = field.ty;
        sig.output = parse_quote!(-> #ty);
        field.body
    }
}

struct Rewrite<'a> {
    symbols: &'a Symbols,
    functions: &'a mut Projections,
    methods: &'a mut Projections,
}

impl Rewrite<'_> {
    fn specialize(&mut self, base: &mut Expr, field: &Ident) -> Option<()> {
        match base {
            Expr::Call(call) => {
                let Expr::Path(path) = &*call.func else { None? };
                path.qself.is_none().then_some(())?;
                let name = path.path.get_ident()?;
                let scalar = self
                    .functions
                    .select(name, field, &mut call.args, self.symbols)?;
                *call.func = parse_quote!(#scalar);
            }
            Expr::MethodCall(call)
                if matches!(&*call.receiver, Expr::Path(p) if p.path.is_ident("self"))
                    && call.turbofish.is_none() =>
            {
                call.method =
                    self.methods
                        .select(&call.method, field, &mut call.args, self.symbols)?;
            }
            _ => None?,
        }
        Some(())
    }

    fn local(&mut self, binding: &mut Stmt, tail: &mut [Stmt]) -> Option<()> {
        super::local(binding)?;
        let Stmt::Local(local) = binding else { None? };
        let Pat::Ident(name) = &local.pat else { None? };
        (local.attrs.is_empty() && name.attrs.is_empty()).then_some(())?;
        let (next, rest) = tail.split_first_mut()?;
        let value = match next {
            Stmt::Expr(Expr::Assign(assign), _) if super::field(&assign.left).is_some() => {
                &mut *assign.right
            }
            Stmt::Expr(expr, None) => expr,
            _ => None?,
        };
        let Expr::Field(read) = value else { None? };
        let Member::Named(field) = &read.member else {
            None?
        };
        (read.attrs.is_empty()
            && matches!(&*read.base, Expr::Path(path) if path.path.is_ident(&name.ident)))
        .then_some(())?;
        let mut later = BTreeSet::new();
        references(quote!(#(#rest)*), &mut later);
        (!later.contains(&name.ident)).then_some(())?;
        self.specialize(&mut local.init.as_mut()?.expr, field)?;
        *value = (*read.base).clone();
        Some(())
    }
}

impl VisitMut for Rewrite<'_> {
    fn visit_block_mut(&mut self, block: &mut Block) {
        visit_mut::visit_block_mut(self, block);
        for index in 1..block.stmts.len() {
            let (head, tail) = block.stmts.split_at_mut(index);
            self.local(&mut head[index - 1], tail);
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        visit_mut::visit_expr_mut(self, expr);
        if let Expr::Field(projection) = expr
            && let Member::Named(field) = &projection.member
            && projection.attrs.is_empty()
            && self.specialize(&mut projection.base, field).is_some()
        {
            *expr = (*projection.base).clone();
        }
    }
}

pub(in crate::model) fn project(items: &mut Vec<Item>) {
    let records = items
        .iter()
        .filter_map(|item| match item {
            Item::Struct(record) if marked(&record.attrs, "value") => {
                Some((record.ident.clone(), record.fields.clone()))
            }
            _ => None,
        })
        .collect::<BTreeMap<_, _>>();
    if !records.is_empty() {
        let mut reserved = BTreeSet::new();
        references(quote!(#(#items)*), &mut reserved);
        let mut functions = Projections::default();
        let mut specialized = Vec::new();
        let shadowed = Functions::shadowed(items);
        let scalar = Symbols {
            functions: Functions::collect(items),
            ..Symbols::default()
        };
        let mut entities = BTreeMap::new();
        for item in items.iter() {
            match item {
                Item::Struct(entity) => {
                    let types: BTreeMap<_, _> = entity
                        .fields
                        .iter()
                        .filter_map(|field| {
                            Some((field.ident.clone()?, Scalar::declared(&field.ty)))
                        })
                        .collect();
                    entities.insert(entity.ident.clone(), types);
                }
                Item::Fn(f)
                    if f.attrs.iter().all(|a| a.path().is_ident("doc"))
                        && !shadowed.contains(&f.sig.ident)
                        && let Some(parts) = fields(&f.sig, &f.block, &scalar, &records) =>
                {
                    for part in parts {
                        let mut helper = f.clone();
                        *helper.block = functions.specialize(&mut helper.sig, part, &mut reserved);
                        specialized.push(helper);
                    }
                }
                _ => (),
            }
        }
        for item in items.iter_mut() {
            let mut symbols = Symbols::default();
            let mut methods = Projections::default();
            let mut extra = Vec::new();
            if let Item::Impl(block) = item
                && let Type::Path(owner) = &*block.self_ty
                && let Some(types) = owner.path.get_ident().and_then(|name| entities.get(name))
            {
                symbols = Symbols::inline(types.clone());
                symbols.functions = scalar.functions.clone();
                for item in &block.items {
                    if let ImplItem::Fn(f) = item
                        && f.attrs.iter().all(|a| a.path().is_ident("doc"))
                        && let Some(parts) = fields(&f.sig, &f.block, &symbols, &records)
                    {
                        for part in parts {
                            let mut helper = f.clone();
                            helper.block = methods.specialize(&mut helper.sig, part, &mut reserved);
                            extra.push(helper);
                        }
                    }
                }
            }
            Rewrite {
                symbols: &symbols,
                functions: &mut functions,
                methods: &mut methods,
            }
            .visit_item_mut(item);
            if let Item::Impl(block) = item {
                block.items.extend(
                    extra
                        .into_iter()
                        .filter(|f| methods.used.contains(&f.sig.ident))
                        .map(ImplItem::Fn),
                );
            }
        }
        items.extend(
            specialized
                .into_iter()
                .filter(|f| functions.used.contains(&f.sig.ident))
                .map(Item::Fn),
        );
    }
}
