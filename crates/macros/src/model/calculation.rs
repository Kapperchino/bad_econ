use super::external::Domain;
use crate::columns::type_name;
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{
    Attribute, Error, Expr, FnArg, Ident, Item, ItemStruct, Pat, Result, Token, Type,
    parse::Parser,
    parse_quote, parse2,
    punctuated::Punctuated,
    visit_mut::{self, VisitMut},
};

pub(crate) fn deref(item: &mut ItemStruct) -> Result<TokenStream> {
    let name = &item.ident;
    let expanded = format_ident!("{name}Expand");
    let (parameters, arguments, bounds) = item.generics.split_for_impl();
    let mut members = item
        .fields
        .iter_mut()
        .filter(|field| crate::syntax::marked(&field.attrs, "deref"));
    match (members.next(), members.next()) {
        (None, _) => Ok(TokenStream::new()),
        (_, Some(second)) => Err(Error::new_spanned(
            second,
            "choose one field to dereference",
        )),
        (Some(field), None) => {
            field.attrs.retain(|attr| !attr.path().is_ident("deref"));
            let member = &field.ident;
            let target = crate::columns::argument(&field.ty, "Res").unwrap_or(&field.ty);
            Ok(quote! {
                impl #parameters ::std::ops::Deref for #name #arguments #bounds {
                    type Target = #target;

                    fn deref(&self) -> &Self::Target {
                        &self.#member
                    }
                }

                impl #parameters ::std::ops::Deref for #expanded #arguments #bounds {
                    type Target = <#target as bad_econ_compute::kernel::prelude::KernelType>::ExpandType;

                    fn deref(&self) -> &Self::Target {
                        &self.#member
                    }
                }
            })
        }
    }
}

pub(crate) fn fields(item: &mut ItemStruct) {
    for field in &mut item.fields {
        optional(&mut field.ty);
    }
}

pub(crate) fn optional(ty: &mut Type) {
    if let Type::Path(path) = ty
        && path.path.segments.len() == 1
        && let Some(segment) = path.path.segments.first_mut()
        && segment.ident == "Option"
    {
        segment.ident = parse_quote!(ComptimeOption);
    }
}

pub(crate) fn value(arguments: TokenStream, item: TokenStream) -> Result<TokenStream> {
    match parse2::<syn::ItemType>(item.clone()) {
        Ok(mut alias) if arguments.is_empty() => {
            optional(&mut alias.ty);
            Ok(quote!(#alias))
        }
        _ => definition(arguments, item),
    }
}

fn definition(arguments: TokenStream, item: TokenStream) -> Result<TokenStream> {
    let mut item: ItemStruct = parse2(item)?;
    fields(&mut item);
    for field in &mut item.fields {
        if let Type::Array(array) = &field.ty
            && !crate::syntax::marked(&field.attrs, "fixed")
            && matches!(
                type_name(&array.elem).as_str(),
                "u32" | "u64" | "i32" | "f32"
            )
        {
            let ty = &array.elem;
            field.ty = parse_quote!(bad_econ_compute::kernel::prelude::Array<#ty>);
        }
    }
    let deref = deref(&mut item)?;
    let aggregate = super::aggregate::generate(&mut item)?;
    let storage = super::storage::generate(&mut item)?;
    let mut expanded = Vec::<Ident>::new();
    for derive in item
        .attrs
        .iter()
        .filter(|attr| attr.path().is_ident("derive"))
    {
        expanded.extend(
            derive
                .parse_args_with(Punctuated::<syn::Path, Token![,]>::parse_terminated)?
                .into_iter()
                .filter_map(|path| path.get_ident().cloned())
                .filter(|ident| ident == "Clone" || ident == "Copy"),
        );
    }
    if !expanded.is_empty() {
        item.attrs
            .push(parse_quote!(#[expand(derive(#(#expanded),*))]));
    }
    let options = Punctuated::<Ident, Token![,]>::parse_terminated.parse2(arguments)?;
    let exchange = options
        .iter()
        .any(|option| option == "exchange")
        .then(|| exchange(&item))
        .transpose()?;
    let derives = options
        .iter()
        .filter(|option| *option != "exchange")
        .map(|option| match option.to_string().as_str() {
            "mutable" => Ok(quote!(MutableValue)),
            "settings" => Ok(quote!(KernelArgs)),
            _ => Err(Error::new_spanned(
                option,
                "expected mutable, settings or exchange",
            )),
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(quote! {
        #[derive(KernelType, #(#derives),*)]
        #item
        #exchange
        #deref
        #storage
        #aggregate
    })
}

fn exchange(item: &ItemStruct) -> Result<TokenStream> {
    let name = &item.ident;
    let (parameters, arguments, bounds) = item.generics.split_for_impl();
    let mut fields = Vec::new();
    for field in &item.fields {
        let id = field
            .ident
            .as_ref()
            .ok_or_else(|| Error::new_spanned(field, "name exchanged fields"))?;
        let ty = &field.ty;
        let read = match type_name(ty).as_str() {
            "u32" | "i32" | "f32" => quote!(reader.read::<#ty>(self.#id)),
            "u64" => quote!(reader.wide(self.#id)),
            _ => quote!(self.#id.read_from(reader)),
        };
        fields.push(quote!(#id: #read));
    }
    Ok(quote! {
        #[device_fn]
        impl #parameters ::bad_econ_core::groups::Exchangeable for #name #arguments #bounds {
            fn exchange(value: &#name #arguments, group: &::bad_econ_core::system::Group, lane: u32) -> #name #arguments {
                value.read_lane(group, lane)
            }
        }

        #[device_fn]
        impl #parameters #name #arguments #bounds {
            pub fn read_from(&self, reader: &::bad_econ_core::system::LaneReader) -> Self {
                #name { #(#fields,)* }
            }

            pub fn read_lane(&self, group: &::bad_econ_core::system::Group, lane: u32) -> Self {
                let reader = group.reader(lane);
                self.read_from(&reader)
            }
        }
    })
}

#[derive(Default)]
pub(crate) struct Calculation;

impl Calculation {
    fn method(&mut self, sig: &mut syn::Signature, block: &mut syn::Block) {
        self.visit_signature_mut(sig);
        let mut domain = Domain::default();
        for arg in &sig.inputs {
            if let FnArg::Typed(arg) = arg {
                let ty = match &*arg.ty {
                    Type::Reference(reference) => &*reference.elem,
                    ty => ty,
                };
                let name = type_name(ty);
                if let Pat::Ident(binding) = &*arg.pat
                    && (name.ends_with("Row") || name.ends_with("View"))
                {
                    domain.entities.insert(binding.ident.clone());
                }
            }
        }
        super::optimizer::named(&domain.entities, sig, block);
        domain.visit_block_mut(block);
        self.visit_block_mut(block);
    }
}

fn constant_result(expr: &Expr) -> bool {
    match expr {
        Expr::Lit(value) => match &value.lit {
            syn::Lit::Int(number) => !number.suffix().is_empty(),
            syn::Lit::Float(number) => !number.suffix().is_empty(),
            syn::Lit::Bool(_) => true,
            _ => false,
        },
        Expr::Const(_) => true,
        _ => false,
    }
}

fn optional_pattern(pat: &Pat) -> bool {
    match pat {
        Pat::TupleStruct(some) => some.path.is_ident("Some"),
        Pat::Ident(binding) => binding.ident == "None",
        _ => false,
    }
}

impl VisitMut for Calculation {
    fn visit_attribute_mut(&mut self, attr: &mut Attribute) {
        if attr.path().is_ident("fixed") {
            *attr = parse_quote!(#[comptime]);
        }
    }

    fn visit_pat_mut(&mut self, pat: &mut Pat) {
        match pat {
            Pat::TupleStruct(some) if some.path.is_ident("Some") => {
                some.path = parse_quote!(ComptimeOption::Some);
            }
            Pat::Ident(binding) if binding.ident == "None" => {
                *pat = parse_quote!(ComptimeOption::None)
            }
            _ => visit_mut::visit_pat_mut(self, pat),
        }
    }

    fn visit_local_mut(&mut self, local: &mut syn::Local) {
        let scalar = match &local.pat {
            Pat::Ident(binding) => binding.mutability.is_some(),
            Pat::Type(binding) => matches!(
                type_name(&binding.ty).as_str(),
                "u32" | "u64" | "i32" | "f32" | "bool"
            ),
            _ => false,
        };
        if scalar
            && let Some(init) = &mut local.init
            && matches!(*init.expr, Expr::Const(_))
        {
            let initial = &init.expr;
            init.expr = parse_quote!(#initial.runtime());
        }
        visit_mut::visit_local_mut(self, local);
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        match expr {
            Expr::MethodCall(call)
                if call.method == "edit_at"
                    && let Some(edit) = super::storage::edit(call) =>
            {
                *expr = edit;
                self.visit_expr_mut(expr);
            }
            Expr::Repeat(repeat)
                if let Expr::Lit(lit) = &*repeat.expr
                    && let syn::Lit::Int(value) = &lit.lit
                    && matches!(value.suffix(), "u32" | "u64" | "i32") =>
            {
                let ty = format_ident!("{}", value.suffix());
                let size = &repeat.len;
                *expr = parse_quote!(::bad_econ_core::model::filled::<#ty>(#value,comptime!(const {#size})));
            }
            Expr::ForLoop(walk) => {
                if let Expr::Const(iteration) = &*walk.expr
                    && let [syn::Stmt::Expr(items @ (Expr::Range(_) | Expr::Array(_)), None)] =
                        iteration.block.stmts.as_slice()
                {
                    *walk.expr = items.clone();
                    walk.attrs.push(parse_quote!(#[unroll]));
                }
                visit_mut::visit_expr_for_loop_mut(self, walk);
            }
            Expr::Match(branch) => {
                if branch.arms.iter().any(|arm| optional_pattern(&arm.pat)) {
                    branch.attrs.push(parse_quote!(#[comptime]));
                }
                if matches!(*branch.expr, Expr::Const(_))
                    || branch
                        .attrs
                        .iter()
                        .any(|a| a.path().is_ident("comptime") || a.path().is_ident("fixed"))
                {
                    for arm in &mut branch.arms {
                        if constant_result(&arm.body) {
                            let result = &arm.body;
                            arm.body = parse_quote!(#result.runtime());
                        }
                    }
                }
                visit_mut::visit_expr_match_mut(self, branch);
            }
            Expr::If(branch) => {
                if let Expr::Let(test) = &*branch.cond
                    && optional_pattern(&test.pat)
                {
                    branch.attrs.push(parse_quote!(#[comptime]));
                }
                visit_mut::visit_expr_if_mut(self, branch);
            }
            Expr::Call(call) if matches!(&*call.func, Expr::Path(path) if path.path.is_ident("Some")) =>
            {
                call.func = parse_quote!(ComptimeOption::new_Some);
                visit_mut::visit_expr_call_mut(self, call);
            }
            Expr::Path(path) if path.path.is_ident("None") => {
                *expr = parse_quote!(ComptimeOption::new_None());
            }
            Expr::Cast(cast)
                if matches!(&*cast.ty, Type::Path(path) if !path.path.is_ident("usize"))
                    && !matches!(&*cast.expr, Expr::Path(path) if path.path.segments.len() > 1) =>
            {
                self.visit_expr_mut(&mut cast.expr);
                let ty = &cast.ty;
                let value = match &*cast.expr {
                    Expr::Paren(paren) => &paren.expr,
                    operand => operand,
                };
                *expr = parse_quote!(#ty::cast_from(#value));
            }
            Expr::Const(value) => {
                let statements = &value.block.stmts;
                *expr = parse_quote!(comptime!(#(#statements)*));
            }
            _ => visit_mut::visit_expr_mut(self, expr),
        }
    }

    fn visit_item_fn_mut(&mut self, item: &mut syn::ItemFn) {
        self.method(&mut item.sig, &mut item.block);
    }

    fn visit_impl_item_fn_mut(&mut self, item: &mut syn::ImplItemFn) {
        self.method(&mut item.sig, &mut item.block);
    }
}

pub(crate) fn lower(item: &mut Item) {
    Calculation.visit_item_mut(item);
}

struct Receiver<'a>(&'a Type);

impl VisitMut for Receiver<'_> {
    fn visit_path_mut(&mut self, path: &mut syn::Path) {
        if path.is_ident("self") {
            *path = parse_quote!(__model_state);
        } else if let Type::Path(ty) = self.0
            && path.segments.first().is_some_and(|s| s.ident == "Self")
        {
            let tail = path.segments.iter().skip(1).cloned().collect::<Vec<_>>();
            *path = ty.path.clone();
            path.segments.extend(tail);
        }
        visit_mut::visit_path_mut(self, path);
    }
}

fn rules(implementation: &mut syn::ItemImpl) -> Result<TokenStream> {
    super::query::methods(implementation)?;
    let mut output = TokenStream::new();
    let ty = &implementation.self_ty;
    for item in std::mem::take(&mut implementation.items) {
        match item {
            syn::ImplItem::Fn(mut method) if crate::syntax::marked(&method.attrs, "model") => {
                if !implementation.generics.params.is_empty() || implementation.trait_.is_some() {
                    Err(Error::new_spanned(
                        &method.sig,
                        "model rules belong on a concrete type",
                    ))?;
                }
                if let Some(first) = method.sig.inputs.first_mut()
                    && let FnArg::Receiver(receiver) = first
                {
                    let mutable = receiver.mutability;
                    *first = parse_quote!(#mutable __model_state: #ty);
                }
                Receiver(ty).visit_impl_item_fn_mut(&mut method);
                output.extend(quote!(#method));
            }
            item => implementation.items.push(item),
        }
    }
    Ok(output)
}

fn summaries(item: &Item) -> Result<std::collections::BTreeMap<String, syn::Expr>> {
    let types = super::ir::flow::Types::of(std::slice::from_ref(item));
    let mut summaries = std::collections::BTreeMap::new();
    let mut add = |sig: &syn::Signature, block: &syn::Block, owner: Option<&Type>| -> Result<()> {
        let report = super::ir::flow::summary(sig, block, owner, &types)?;
        summaries.insert(sig.ident.to_string(), report);
        Ok(())
    };
    match item {
        Item::Fn(f) => add(&f.sig, &f.block, None)?,
        Item::Impl(imp) => {
            for part in &imp.items {
                if let syn::ImplItem::Fn(f) = part {
                    add(&f.sig, &f.block, Some(&imp.self_ty))?;
                }
            }
        }
        _ => (),
    }
    Ok(summaries)
}

pub(crate) fn expand(input: TokenStream) -> Result<TokenStream> {
    let mut item = parse2(input)?;
    let shader = crate::shader::methods(&mut item)?;
    let rules = match &mut item {
        Item::Impl(implementation) => rules(implementation)?,
        _ => TokenStream::new(),
    };
    let host = match &mut item {
        Item::Impl(implementation) => {
            let mut host = implementation.clone();
            host.items = implementation
                .items
                .iter_mut()
                .filter_map(|part| match part {
                    syn::ImplItem::Fn(method) if crate::syntax::marked(&method.attrs, "host") => {
                        method.attrs.retain(|attr| !attr.path().is_ident("host"));
                        Some(syn::ImplItem::Fn(method.clone()))
                    }
                    _ => None,
                })
                .collect();
            (!host.items.is_empty()).then(|| quote!(#host))
        }
        _ => None,
    };
    let facts = summaries(&item)?;
    let insert = |sig: &syn::Signature, block: &mut syn::Block| {
        let name = sig.ident.to_string();
        if let Some(report) = facts
            .get(&name)
            .or_else(|| facts.get(name.strip_prefix("query_with_")?))
        {
            block.stmts.insert(0, super::ir::flow::marker(report));
        }
    };
    let expand = |item: &mut Item| {
        lower(item);
        match item {
            Item::Fn(f) => insert(&f.sig, &mut f.block),
            Item::Impl(imp) => {
                for part in &mut imp.items {
                    if let syn::ImplItem::Fn(f) = part {
                        insert(&f.sig, &mut f.block);
                    }
                }
            }
            _ => (),
        }
    };
    let wrapper = super::query::calculations(&mut item)?.map(|mut wrapper| {
        expand(&mut wrapper);
        quote!(#[device_fn] #wrapper)
    });
    expand(&mut item);
    Ok(quote!(#[device_fn] #item #host #wrapper #rules #shader))
}
