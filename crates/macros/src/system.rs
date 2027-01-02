mod amount;
mod guard;
mod partition;
mod split;

use crate::{
    columns::{argument, path_name, type_name},
    syntax::{assigned, attribute},
    table::snake,
};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{
    Expr, FnArg, Generics, Ident, ItemFn, Pat, PatIdent, Path, PathArguments, Result, Token, Type,
    Visibility,
    ext::IdentExt,
    parenthesized,
    parse::{Parse, ParseStream},
    parse_quote, parse2,
    punctuated::Punctuated,
    spanned::Spanned,
    visit_mut::VisitMut,
};

struct DrawAlias {
    table: Type,
    name: Ident,
}

impl Parse for DrawAlias {
    fn parse(input: ParseStream) -> Result<Self> {
        let table = input.parse()?;
        input.parse::<Token![,]>()?;
        Ok(Self {
            table,
            name: input.parse()?,
        })
    }
}

enum Over {
    Table(Path),
    Stream(Type),
    Listed(Type),
    Dispatched,
}

enum Form {
    Rows,
    Threads,
}

struct SystemArguments {
    form: Form,
    over: Over,
    per: Option<Type>,
    lanes: Option<Expr>,
    filter: Option<Path>,
}

fn tiled(lanes: &Option<Expr>) -> bool {
    matches!(lanes, Some(Expr::Call(call))
        if matches!(call.func.as_ref(), Expr::Path(path) if path.path.is_ident("Tile")))
}

impl Parse for Over {
    fn parse(input: ParseStream) -> Result<Self> {
        let ty: Type = input.parse()?;
        match (argument(&ty, "Stream"), argument(&ty, "Listed"), &ty) {
            (Some(record), ..) => Ok(Self::Stream(record.clone())),
            (None, Some(list), _) => Ok(Self::Listed(list.clone())),
            (None, None, Type::Path(path)) => Ok(Self::Table(path.path.clone())),
            _ => Err(syn::Error::new(
                ty.span(),
                "expected a table, Stream<Record> or Listed<List>",
            )),
        }
    }
}

fn separator(input: ParseStream) -> Result<()> {
    match input.is_empty() {
        true => Ok(()),
        false => input.parse::<Token![,]>().map(|_| ()),
    }
}

impl Parse for SystemArguments {
    fn parse(input: ParseStream) -> Result<Self> {
        let mut form = Form::Rows;
        let mut over = None;
        let mut per = None;
        let mut lanes = None;
        let mut filter = None;
        while !input.is_empty() {
            let name: Ident = input.parse()?;
            match name.to_string().as_str() {
                "threads" => form = Form::Threads,
                "over" => over = Some(assigned(input)?),
                "per" => per = Some(assigned(input)?),
                "lanes" => lanes = Some(assigned(input)?),
                "filter" => filter = Some(assigned(input)?),
                _ => Err(syn::Error::new(
                    name.span(),
                    "expected threads, over, per, lanes or filter",
                ))?,
            }
            separator(input)?;
        }
        let over = match (over, &form) {
            (Some(over), _) => Ok(over),
            (None, Form::Threads) => Ok(Over::Dispatched),
            (None, Form::Rows) => Err(input.error("a system needs over = ...")),
        }?;
        let whole = lanes.is_none() || (matches!(form, Form::Rows) && tiled(&lanes));
        match (&filter, &over, &per, whole) {
            (None, ..) | (Some(_), Over::Table(_), None, true) => Ok(Self {
                form,
                over,
                per,
                lanes,
                filter,
            }),
            _ => {
                Err(input
                    .error("a filter requires whole table rows with one thread or tile per row"))
            }
        }
    }
}

#[derive(Default)]
struct AccessList {
    reads: Vec<Path>,
    every: Vec<Path>,
    writes: Vec<Path>,
    faults: Vec<Path>,
    indexes: Vec<Type>,
}

impl Parse for AccessList {
    fn parse(input: ParseStream) -> Result<Self> {
        let mut access = Self::default();
        while !input.is_empty() {
            let name: Ident = input.parse()?;
            let body;
            parenthesized!(body in input);
            let paths = |body: ParseStream| {
                Punctuated::<Path, Token![,]>::parse_terminated(body)
                    .map(|paths| paths.into_iter().collect::<Vec<_>>())
            };
            match name.to_string().as_str() {
                "reads" => paths(&body).map(|paths| access.reads.extend(paths)),
                "every" => paths(&body).map(|paths| access.every.extend(paths)),
                "writes" => paths(&body).map(|paths| access.writes.extend(paths)),
                "faults" => paths(&body).map(|paths| access.faults.extend(paths)),
                "index" => Punctuated::<Type, Token![,]>::parse_terminated(&body)
                    .map(|types| access.indexes.extend(types)),
                _ => Err(syn::Error::new(
                    name.span(),
                    "expected reads, every, writes, faults or index",
                )),
            }?;
            separator(input)?;
        }
        Ok(access)
    }
}

struct Touched {
    owner: Path,
    marker: Path,
}

impl Touched {
    fn new(path: &Path, over: &Over) -> Result<Self> {
        match (path.segments.len(), over) {
            (1, Over::Table(table)) => {
                let mut qualified = table.clone();
                qualified.segments.push(path.segments[0].clone());
                Self::qualified(qualified)
            }
            (1, Over::Stream(_) | Over::Listed(_) | Over::Dispatched) => Err(syn::Error::new(
                path.span(),
                "name the table, as in Firm::price",
            )),
            _ => Self::qualified(path.clone()),
        }
    }

    fn qualified(path: Path) -> Result<Self> {
        let mut owner = path.clone();
        let column = owner
            .segments
            .pop()
            .map(|pair| pair.into_value())
            .ok_or_else(|| syn::Error::new(path.span(), "expected Table::column"))?;
        owner.segments.pop_punct();
        let mut marker = owner.clone();
        marker
            .segments
            .last_mut()
            .map(|segment| segment.ident = snake(&segment.ident))
            .ok_or_else(|| syn::Error::new(path.span(), "expected Table::column"))?;
        marker.segments.push(column);
        Ok(Self { owner, marker })
    }

    fn owner_name(&self) -> String {
        path_name(&self.owner)
    }
}

struct Kinds<'a> {
    generics: &'a Generics,
}

impl Kinds<'_> {
    fn declared(&self, visibility: &Visibility, name: &Ident) -> TokenStream {
        match self.generics.params.is_empty() {
            true => quote! {
                #[allow(non_camel_case_types)]
                #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
                #visibility struct #name;
            },
            false => self.marked(visibility, name),
        }
    }

    fn marked(&self, visibility: &Visibility, name: &Ident) -> TokenStream {
        let (parameters, arguments, bounds) = self.generics.split_for_impl();
        let kinds = self.generics.type_params().map(|kind| &kind.ident);
        quote! {
            #[allow(non_camel_case_types)]
            #visibility struct #name #parameters (
                ::std::marker::PhantomData<fn() -> (#(#kinds,)*)>
            ) #bounds;

            impl #parameters Default for #name #arguments #bounds {
                fn default() -> Self {
                    Self(::std::marker::PhantomData)
                }
            }

            impl #parameters Clone for #name #arguments #bounds {
                fn clone(&self) -> Self {
                    *self
                }
            }

            impl #parameters Copy for #name #arguments #bounds {}

            impl #parameters PartialEq for #name #arguments #bounds {
                fn eq(&self, _other: &Self) -> bool {
                    true
                }
            }

            impl #parameters Eq for #name #arguments #bounds {}

            impl #parameters ::std::hash::Hash for #name #arguments #bounds {
                fn hash<H: ::std::hash::Hasher>(&self, state: &mut H) {
                    ::std::any::type_name::<Self>().hash(state);
                }
            }

            impl #parameters ::std::fmt::Debug for #name #arguments #bounds {
                fn fmt(&self, formatter: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                    formatter.write_str(::std::any::type_name::<Self>())
                }
            }
        }
    }

    fn label(&self, name: &Ident) -> TokenStream {
        let plain = name.to_string();
        match self.generics.params.is_empty() {
            true => quote!(#plain),
            false => quote!(::std::any::type_name::<Self>()),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Learning {
    Listed,
    Traced,
}

struct Parameter {
    pattern: Pat,
    inner: Type,
    outer: Type,
}

impl Parameter {
    fn binding(ty: &Type) -> Type {
        match ["Outgoing", "Incoming", "Issuer", "Receipts", "Invoiced"]
            .into_iter()
            .find_map(|kind| argument(ty, kind))
        {
            Some(_) => parse_quote!(<#ty as ::bad_econ_core::settlement::Port>::Binding),
            None => ty.clone(),
        }
    }

    fn grasp(&self) -> TokenStream {
        match &self.pattern {
            Pat::Ident(PatIdent {
                mutability: Some(_),
                ..
            }) => quote!(Mutable),
            _ => quote!(Shared),
        }
    }
}

struct Collection<'a> {
    name: &'a Ident,
}

impl Collection<'_> {
    fn uses(&self, tokens: TokenStream) -> Result<usize> {
        tokens
            .into_iter()
            .map(|token| match token {
                proc_macro2::TokenTree::Ident(name) if name == "return" || name == "terminate" => {
                    Err(syn::Error::new(
                        name.span(),
                        "an incoming payment pass must run to completion",
                    ))
                }
                proc_macro2::TokenTree::Ident(name) if name.unraw() == self.name.unraw() => Ok(1),
                proc_macro2::TokenTree::Group(group) => self.uses(group.stream()),
                _ => Ok(0),
            })
            .sum()
    }

    fn purchase(
        item: &ItemFn,
        arguments: &SystemArguments,
        transition: Option<&Transition>,
    ) -> Result<()> {
        let requested = transition.and_then(|step| argument(&step.from, "Issued"));
        let inputs = item
            .sig
            .inputs
            .iter()
            .filter_map(|input| match input {
                FnArg::Typed(param) => argument(&param.ty, "Invoiced").map(|book| (param, book)),
                _ => None,
            })
            .collect::<Vec<_>>();
        match (requested, inputs.as_slice(), arguments) {
            (None, [], _) => Ok(()),
            (
                Some(book),
                [(param, input)],
                SystemArguments {
                    form: Form::Rows,
                    over: Over::Listed(rows),
                    filter: None,
                    per: None,
                    lanes: None,
                },
            ) if *input == book && rows == book => {
                let port = match &*param.pat {
                    Pat::Ident(name) if name.subpat.is_none() => {
                        Ok(Collection { name: &name.ident })
                    }
                    _ => Err(syn::Error::new_spanned(param, "name the buyer invoices")),
                }?;
                let block = &item.block;
                let guarded = match block.stmts.as_slice() {
                    [
                        syn::Stmt::Local(local),
                        syn::Stmt::Expr(Expr::If(branch), _),
                    ] if local.attrs.is_empty()
                        && branch.attrs.is_empty()
                        && branch.else_branch.is_none() =>
                    {
                        let collected = local.init.as_ref().is_some_and(|init| {
                            init.diverge.is_none() && matches!(&*init.expr, Expr::MethodCall(call)
                                if call.attrs.is_empty() && call.method == "collect" &&
                                matches!(&*call.receiver, Expr::Path(path) if path.path.is_ident(port.name)))
                        });
                        collected
                            && matches!((&local.pat, &*branch.cond),
                            (Pat::Ident(binding), Expr::MethodCall(call))
                                if binding.mutability.is_none() && binding.subpat.is_none() &&
                                    call.method == "leads" && call.args.is_empty() && call.attrs.is_empty() &&
                                    matches!(&*call.receiver, Expr::Path(path) if path.path.is_ident(&binding.ident)))
                    }
                    _ => false,
                };
                match (guarded, port.uses(quote!(#block))?, block.stmts.as_slice()) {
                    (
                        true,
                        1,
                        [
                            syn::Stmt::Local(local),
                            syn::Stmt::Expr(Expr::If(branch), _),
                        ],
                    ) => amount::check(&local.pat, &branch.then_branch, &branch.then_branch.stmts),
                    _ => Err(syn::Error::new_spanned(
                        block,
                        "collect invoices once and process the run only on its leading row",
                    )),
                }
            }
            _ => Err(syn::Error::new_spanned(
                &item.sig,
                "an issued market requires one unfiltered buyer pass over its invoices",
            )),
        }
    }

    fn exchange<'a>(
        input: &'a syn::PatType,
        item: &ItemFn,
        endpoint: Endpoint<'a>,
    ) -> Result<Endpoint<'a>> {
        let collection = match &*input.pat {
            Pat::Ident(binding) if binding.subpat.is_none() => Ok(Collection {
                name: &binding.ident,
            }),
            _ => Err(syn::Error::new_spanned(input, "name the exchange port")),
        }?;
        let block = &item.block;
        let direct = block.stmts.iter().any(|statement| {
            let call = match (&endpoint, statement) {
                (Endpoint::Issue(_), syn::Stmt::Expr(Expr::MethodCall(call), Some(_)))
                    if call.method == "issue" => Some(call),
                (Endpoint::Sale(_), syn::Stmt::Local(local)) if local.attrs.is_empty() => {
                    local.init.as_ref().and_then(|init| match &*init.expr {
                        Expr::MethodCall(call) if call.method == "collect" && init.diverge.is_none() => Some(call),
                        _ => None,
                    })
                }
                _ => None,
            };
            call.is_some_and(|call| call.attrs.is_empty()
                && matches!(&*call.receiver, Expr::Path(path) if path.path.is_ident(collection.name)))
        });
        match (direct, collection.uses(quote!(#block))?, &endpoint, block.stmts.as_slice()) {
            (true, 1, Endpoint::Issue(_), _) => Ok(endpoint),
            (true, 1, Endpoint::Sale(_), [syn::Stmt::Local(local), rest @ ..])
                if local.init.as_ref().is_some_and(|init| matches!(&*init.expr,
                    Expr::MethodCall(call) if call.method == "collect" &&
                    matches!(&*call.receiver, Expr::Path(path) if path.path.is_ident(collection.name)))) =>
            {
                amount::check(&local.pat, block, rest)?;
                Ok(endpoint)
            }
            _ => Err(syn::Error::new_spanned(
                block,
                "issue or collect each invoice exactly once in an unconditional statement",
            )),
        }
    }

    fn checked<'a>(
        input: &'a syn::PatType,
        item: &ItemFn,
        route: &'a Type,
    ) -> Result<Endpoint<'a>> {
        let collection = match &*input.pat {
            Pat::Ident(binding) if binding.subpat.is_none() => Ok(Collection {
                name: &binding.ident,
            }),
            _ => Err(syn::Error::new_spanned(input, "name the incoming route")),
        }?;
        let block = &item.block;
        let collects = block.stmts.iter().any(|statement| matches!(statement,
            syn::Stmt::Expr(Expr::MethodCall(call), Some(_)) if call.attrs.is_empty()
                && call.method == "collect"
                && matches!(&*call.receiver, Expr::Path(path) if path.path.is_ident(collection.name))
        ));
        match (collects, collection.uses(quote!(#block))?) {
            (true, 1) => Ok(Endpoint::Credit(route)),
            _ => Err(syn::Error::new_spanned(
                block,
                "collect the incoming payment exactly once in an unconditional statement",
            )),
        }
    }
}

enum Dispatch {
    Single,
    Collective,
}

struct Transition {
    dispatch: Dispatch,
    mode: Generics,
    from: Type,
    to: Type,
}

impl Parse for Transition {
    fn parse(input: ParseStream) -> Result<Self> {
        syn::custom_keyword!(batch);
        let dispatch = match input.peek(batch) {
            true => {
                input.parse::<batch>()?;
                Dispatch::Collective
            }
            false => Dispatch::Single,
        };
        let mode = match input.peek(Token![for]) {
            true => {
                input.parse::<Token![for]>()?;
                input.parse()?
            }
            false => Generics::default(),
        };
        let from = input.parse()?;
        input.parse::<Token![->]>()?;
        let to = input.parse()?;
        Ok(Self {
            dispatch,
            mode,
            from,
            to,
        })
    }
}

impl Transition {
    fn wrap(&self, item: &ItemFn, kernel: TokenStream) -> TokenStream {
        let Self {
            dispatch,
            mode,
            from,
            to,
        } = self;
        let visibility = &item.vis;
        let name = &item.sig.ident;
        let start = match dispatch {
            Dispatch::Single => quote!(#from),
            Dispatch::Collective => quote!(::bad_econ_core::settlement::Collective<'p, 'w, #from>),
        };
        let mut signature = mode.clone();
        let arguments = match dispatch {
            Dispatch::Single => quote!(),
            Dispatch::Collective => {
                signature.params.insert(0, syn::parse_quote!('w));
                signature.params.insert(0, syn::parse_quote!('p));
                quote!(days: #start)
            }
        };
        let build = match dispatch {
            Dispatch::Single => {
                quote!(::bad_econ_core::settlement::step::<#from, #to>(kernel::#name))
            }
            Dispatch::Collective => {
                quote!(::bad_econ_core::settlement::collectively::<#from, #to>(days, kernel::#name))
            }
        };
        quote! {
            #visibility fn #name #signature (#arguments) -> ::bad_econ_core::settlement::Plan<
                #start, #to, impl FnOnce(&::bad_econ_core::play::Play<'_>)
            > {
                mod kernel {
                    use super::*;
                    #kernel

                    impl #mode ::bad_econ_core::settlement::Transition<#from, #to> for #name {}
                }
                #build
            }
        }
    }
}

enum Endpoint<'a> {
    Debit(&'a Type),
    Credit(&'a Type),
    Issue(&'a Type),
    Sale(&'a Type),
}

impl<'a> Endpoint<'a> {
    fn of(item: &'a ItemFn, arguments: &SystemArguments) -> Result<Option<Self>> {
        let endpoints = item
            .sig
            .inputs
            .iter()
            .filter_map(|input| match input {
                FnArg::Typed(input) => argument(&input.ty, "Outgoing")
                    .map(|route| Ok(Self::Debit(route)))
                    .or_else(|| {
                        argument(&input.ty, "Incoming")
                            .map(|route| Collection::checked(input, item, route))
                    })
                    .or_else(|| {
                        argument(&input.ty, "Issuer")
                            .map(|book| Collection::exchange(input, item, Self::Issue(book)))
                    })
                    .or_else(|| {
                        argument(&input.ty, "Receipts")
                            .map(|book| Collection::exchange(input, item, Self::Sale(book)))
                    }),
                FnArg::Receiver(_) => None,
            })
            .collect::<Result<Vec<_>>>()?;
        let mut endpoints = endpoints.into_iter();
        match (endpoints.next(), endpoints.next()) {
            (None, _) => Ok(None),
            (Some(endpoint), None)
                if matches!(
                    arguments,
                    SystemArguments {
                        form: Form::Rows,
                        over: Over::Table(_) | Over::Listed(_),
                        per: None,
                        lanes: None,
                        filter: None,
                    }
                ) && item.sig.generics.params.is_empty() =>
            {
                Ok(Some(endpoint))
            }
            _ => Err(syn::Error::new_spanned(
                &item.sig,
                "a payment system needs one route and one unfiltered pass over a table or list",
            )),
        }
    }

    fn wrap(self, item: &ItemFn, over: &Over, kernel: TokenStream) -> Result<TokenStream> {
        let visibility = &item.vis;
        let name = &item.sig.ident;
        let (route, side, role) = match self {
            Self::Debit(route) => (route, quote!(Debit), quote!(Sends)),
            Self::Credit(route) => (route, quote!(Credit), quote!(Receives)),
            Self::Issue(book) => (book, quote!(Issue), quote!(Issues)),
            Self::Sale(book) => (book, quote!(Sales), quote!(ReceivesSales)),
        };
        let rows = match over {
            Over::Table(table) => quote!(#table),
            Over::Listed(list) => quote!(::bad_econ_core::list::Listed<#list>),
            _ => Err(syn::Error::new_spanned(name, "expected payment rows"))?,
        };
        Ok(quote! {
            #visibility fn #name() -> ::bad_econ_core::settlement::#side<#route, impl bad_econ_compute::system::System> {
                mod kernel {
                    use super::*;
                    #kernel

                    impl ::bad_econ_core::settlement::#role<#route> for #name {
                        type Rows = #rows;
                    }
                }
                ::bad_econ_core::settlement::#side::<#route, _>::new(kernel::#name)
            }
        })
    }
}

fn dataflow(item: &ItemFn) -> Result<TokenStream> {
    let name = &item.sig.ident;
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    for input in &item.sig.inputs {
        if let FnArg::Typed(param) = input {
            let ty = &*param.ty;
            let resource = type_name(ty);
            let port = |producer: &str| {
                let kind = argument(ty, &resource)
                    .ok_or_else(|| syn::Error::new_spanned(ty, "expected a tally parameter"))?;
                let tag = format_ident!("{producer}");
                Ok::<_, syn::Error>(
                    quote!(::std::marker::PhantomData<::bad_econ_core::tally::#tag<#kind>>),
                )
            };
            match resource.as_str() {
                "Columns" => reads.push(port("Fill")?),
                "Shares" => reads.push(port("Enter")?),
                "Sums" => reads.push(port("Post")?),
                "Enter" | "Fill" | "Post" => writes.push(port(&resource)?),
                _ => {}
            }
        }
    }
    Ok(quote! {
        impl ::bad_econ_core::schedule::Dataflow for #name {
            type Inputs = (#(#reads,)*);
            type Outputs = (#(#writes,)*);
        }
    })
}

pub(crate) fn partition_row(item: &ItemFn) -> Result<Option<Ident>> {
    Ok(
        attribute::<partition::Partition>(&item.attrs, "partitioned")?
            .map(|partition| partition.row),
    )
}

pub enum Source {
    Rule,
    Device,
}

pub fn expand(arguments: TokenStream, item: TokenStream, source: Source) -> Result<TokenStream> {
    let arguments: SystemArguments = parse2(arguments)?;
    let mut item: ItemFn = parse2(item)?;
    let shader = match crate::syntax::marked(&item.attrs, "shader") {
        _ if matches!(arguments.over, Over::Dispatched) && arguments.lanes.is_none() => {
            crate::shader::kernel(&item)?
        }
        true => Err(syn::Error::new_spanned(
            &item.sig,
            "shaders require standalone thread dispatch",
        ))?,
        false => TokenStream::new(),
    };
    let context = crate::syntax::marked(&item.attrs, "model_context");
    let analysis = match attribute::<Expr>(&item.attrs, "model_analysis")? {
        Some(info) => {
            item.attrs
                .retain(|attr| !attr.path().is_ident("model_analysis"));
            info
        }
        None => crate::model::system_summary(&item)?,
    };
    if matches!(source, Source::Rule) && !context {
        for parameter in &mut item.sig.inputs {
            if let FnArg::Typed(arg) = parameter {
                crate::model::calculation::optional(&mut arg.ty);
            }
        }
        crate::model::calculation::Calculation.visit_block_mut(&mut item.block);
    }
    let program = attribute::<Expr>(&item.attrs, "model_program")?;
    item.attrs
        .retain(|attr| !attr.path().is_ident("model_program"));
    let row_program = match (context, program, &arguments.over) {
        (true, Some(steps), Over::Table(table))
            if arguments.lanes.is_none()
                && arguments.filter.is_none()
                && (item.sig.inputs.len() == 1
                    || (matches!(source, Source::Device) && item.sig.inputs.len() == 2))
                && item.attrs.iter().all(|attr| {
                    matches!(
                        attr.path().get_ident().map(Ident::to_string).as_deref(),
                        Some("doc" | "model_context" | "partitioned")
                    )
                }) =>
        {
            let rule = &item.sig.ident;
            quote! {
                fn row_program() -> Option<bad_econ_compute::system::row::Program> {
                    use bad_econ_compute::system::row as __ir;
                    let __name=stringify!(#rule);
                    let __schema = <#table as ::bad_econ_core::table::Table>::schema();
                    #steps
                }
            }
        }
        _ => TokenStream::new(),
    };
    let targets = item
        .attrs
        .iter()
        .find(|a| a.path().is_ident("model_delegate"))
        .map(|a| {
            a.parse_args_with(
                syn::punctuated::Punctuated::<syn::Path, syn::Token![,]>::parse_terminated,
            )
        })
        .transpose()?
        .unwrap_or_default();
    let targets = targets.iter();
    let ownership = match () {
        _ if crate::syntax::marked(&item.attrs, "model_batch") => quote! {
            let unit = &unit.batch_owner();
        },
        _ if crate::syntax::marked(&item.attrs, "model_delegate") => quote! {
            let unit = &unit.delegated();
        },
        _ => quote!(),
    };
    let binding = context.then(|| {
        quote! {
            let _context = ::bad_econ_core::model::query::Binding::new(unit, &[#(::std::any::Any::type_id(&#targets)),*]);
        }
    });
    let expose = context.then(|| {
        quote! {
            bad_econ_compute::system::Exposure::of::<::bad_econ_core::fault::Faults>(
                bad_econ_compute::system::Grasp::Shared,
            ),
        }
    });
    let endpoint = Endpoint::of(&item, &arguments)?;
    let draws_with = match attribute::<DrawAlias>(&item.attrs, "draws_with")? {
        Some(DrawAlias { table, name }) => quote!(Some(bad_econ_compute::system::DrawAlias {
            table: <#table as ::bad_econ_core::table::TableName>::NAME,
            name: stringify!(#name),
        })),
        None => quote!(None),
    };
    let work = attribute::<Expr>(&item.attrs, "query_work")?.map(|expr| {
        quote! {
            const QUERY_WORK: &'static [bad_econ_compute::system::QueryWork] = &#expr;
        }
    });
    let transition = attribute::<Transition>(&item.attrs, "transition")?;
    Collection::purchase(&item, &arguments, transition.as_ref())?;
    let partitioned = match attribute::<partition::Partition>(&item.attrs, "partitioned")? {
        Some(partition) => {
            partition.checked(&arguments, &item)?;
            quote!(bad_econ_compute::system::KeyWrites::Partitioned)
        }
        None => quote!(bad_econ_compute::system::KeyWrites::Unproven),
    };
    let SystemArguments {
        form,
        over,
        per,
        lanes,
        filter,
    } = &arguments;
    let kinds = Kinds {
        generics: &item.sig.generics,
    };
    let (learning, access) = match attribute::<AccessList>(&item.attrs, "access")? {
        Some(access) => (Learning::Listed, access),
        None => (Learning::Traced, AccessList::default()),
    };
    let touched = |paths: &[Path]| {
        paths
            .iter()
            .map(|path| Touched::new(path, over))
            .collect::<Result<Vec<_>>>()
    };
    let reads = touched(&access.reads)?;
    let writes = touched(&access.writes)?;
    let name = &item.sig.ident;
    let visibility = &item.vis;
    let declared = match (&endpoint, &transition) {
        (None, None) => kinds.declared(visibility, name),
        (Some(_), None) | (None, Some(_)) if item.sig.generics.params.is_empty() => {
            kinds.declared(&parse_quote!(pub), name)
        }
        _ => Err(syn::Error::new_spanned(
            &item.sig,
            "a transition needs a single concrete system without a payment endpoint",
        ))?,
    };
    let label = kinds.label(name);
    let location = quote::quote_spanned!(name.span()=> concat!(file!(),":",line!(),":",column!()));
    let (parameters_of, arguments_of, bounds_of) = item.sig.generics.split_for_impl();
    let exactly = arguments_of.as_turbofish();
    let body_name = format_ident!("{name}_body");
    let mut owners = reads
        .iter()
        .chain(&writes)
        .map(Touched::owner_name)
        .collect::<Vec<_>>();
    if let Over::Table(table) = over {
        owners.push(path_name(table));
    }
    let viewed = |ty: &Type| {
        let name = type_name(ty);
        owners
            .iter()
            .any(|owner| name == format!("{owner}Row") || name == format!("{owner}s"))
    };
    let viewing = |ty: &Type, system: Type| {
        let mut ty = ty.clone();
        if learning == Learning::Listed
            && viewed(&ty)
            && let Type::Path(path) = &mut ty
            && let Some(segment) = path.path.segments.last_mut()
        {
            segment.arguments = PathArguments::AngleBracketed(parse_quote!(<#system>));
        }
        ty
    };
    let parameters = item
        .sig
        .inputs
        .iter()
        .map(|argument| match argument {
            FnArg::Typed(argument) => Ok(Parameter {
                pattern: (*argument.pat).clone(),
                inner: viewing(&argument.ty, parse_quote!(super::#name)),
                outer: viewing(&argument.ty, parse_quote!(Self)),
            }),
            FnArg::Receiver(receiver) => Err(syn::Error::new(
                receiver.span(),
                "a system is a free function",
            )),
        })
        .collect::<Result<Vec<_>>>()?;
    let named = |suffix: &str, touched: &Touched| {
        parameters.iter().any(|parameter| {
            type_name(&parameter.inner) == format!("{}{suffix}", touched.owner_name())
        })
    };
    let reach = |touched: &Touched| match named("s", touched) || !named("Row", touched) {
        true => quote!(Any),
        false => quote!(Own),
    };
    let patterns = parameters.iter().map(|parameter| &parameter.pattern);
    let types = parameters
        .iter()
        .map(|parameter| &parameter.inner)
        .collect::<Vec<_>>();
    let bindings = types.iter().map(|ty| Parameter::binding(ty));
    let owned = parameters
        .iter()
        .map(|parameter| Parameter::binding(&parameter.outer))
        .collect::<Vec<_>>();
    let walked: Option<Type> = match over {
        Over::Listed(list) => Some(parse_quote!(::bad_econ_core::list::Listed<#list>)),
        Over::Table(_) | Over::Stream(_) | Over::Dispatched => None,
    };
    let walked = walked.iter().collect::<Vec<_>>();
    let grasps = parameters.iter().map(Parameter::grasp).collect::<Vec<_>>();
    let read_markers = reads.iter().map(|touched| &touched.marker);
    let write_markers = writes
        .iter()
        .map(|touched| &touched.marker)
        .collect::<Vec<_>>();
    let only_reads = reads
        .iter()
        .filter(|read| writes.iter().all(|write| write.marker != read.marker))
        .map(|touched| &touched.marker);
    let read_reach = reads.iter().map(reach);
    let write_reach = writes.iter().map(reach);

    let every = &access.every;
    let faults = &access.faults;
    let indexes = &access.indexes;
    let emitted = types
        .iter()
        .filter_map(|ty| argument(ty, "Emit"))
        .collect::<Vec<_>>();
    let emitting = match emitted.as_slice() {
        [record] => quote! {
            impl #parameters_of ::bad_econ_core::stream::Emitting for #name #arguments_of #bounds_of {
                type Record = #record;
            }
        },
        _ => quote!(),
    };
    let configs = types
        .iter()
        .filter_map(|ty| argument(ty, "Config"))
        .collect::<Vec<_>>();
    let launched = match configs.as_slice() {
        [input] => quote! {
            impl #parameters_of bad_econ_compute::system::Launched for #name #arguments_of #bounds_of {
                type Input = #input;
                #shader
            }
        },
        _ => quote!(),
    };
    let key_count = per.as_ref().map_or_else(
        || quote!(1u32.into()),
        |key| quote!(<#key as ::bad_econ_core::table::Key>::COUNT),
    );
    let extent = match over {
        Over::Table(table) => quote! {
            bad_econ_compute::system::Extent::Rows {
                table: <#table as ::bad_econ_core::table::TableName>::NAME,
                keys: #key_count,
            }
        },
        Over::Stream(record) => quote! {
            bad_econ_compute::system::Extent::Records {
                record: <#record as ::bad_econ_core::stream::Record>::NAME,
            }
        },
        Over::Listed(list) => quote! {
            bad_econ_compute::system::Extent::Listed {
                list: ::std::any::type_name::<#list>(),
            }
        },
        Over::Dispatched => quote!(bad_econ_compute::system::Extent::Dispatched),
    };
    let lanes = lanes.as_ref().map_or_else(
        || quote!(bad_econ_compute::system::Lanes::Single),
        |lanes| quote!(bad_econ_compute::system::Lanes::#lanes),
    );
    let filter = filter.as_ref().map_or_else(
        || quote!(None),
        |filter| quote!(Some(<#filter as ::bad_econ_core::filter::Filter>::touch())),
    );
    let filter = match attribute::<Expr>(&item.attrs, "model_changes")? {
        Some(changes) => quote!(Some(#changes)),
        None => filter,
    };
    let form = match form {
        Form::Rows => quote!(bad_econ_compute::system::Form::Rows),
        Form::Threads => quote!(bad_econ_compute::system::Form::Threads),
    };
    let (standings, learned) = match learning {
        Learning::Listed => (quote!(_standings), quote!(declared)),
        Learning::Traced => (
            quote!(standings),
            quote! {
                bad_econ_compute::system::traced(
                    self,
                    declared,
                    [
                        #expose
                        #(bad_econ_compute::system::Exposure::of::<#walked>(
                            bad_econ_compute::system::Grasp::Shared,
                        ),)*
                        #(bad_econ_compute::system::Exposure::of::<#owned>(
                            bad_econ_compute::system::Grasp::#grasps,
                        )),*
                    ],
                    standings,
                )
            },
        ),
    };
    let ports = match crate::syntax::marked(&item.attrs, "dataflow") {
        true => dataflow(&item)?,
        false => quote!(),
    };
    let guard::Guard {
        definition,
        parameter,
        selection,
        body: block,
        plan: learned,
    } = guard::Guard::of(&item, &arguments, learned);
    let rule = item.attrs.iter().any(|a| {
        a.path().is_ident("model_context")
            && a.parse_args::<Ident>().is_ok_and(|kind| kind == "named")
    });
    let inputs = rule.then(|| {
        quote! {
            const RULE_INPUT: Option<fn(&bad_econ_compute::system::StandIn) -> bool> =
                Some(::bad_econ_core::filter::rule_input);
        }
    });
    let measure = !definition.is_empty() || crate::syntax::marked(&item.attrs, "measure_row_work");
    let kernel = quote! {
        #definition
        #declared
        #ports

        #(impl ::bad_econ_core::table::Reads<#only_reads> for #name {})*
        #(
            impl ::bad_econ_core::table::Reads<#write_markers> for #name {}
            impl ::bad_econ_core::table::Writes<#write_markers> for #name {}
        )*

        #[allow(unused_imports, unused_mut)]
        mod #body_name {
            use super::*;
            use cubecl::prelude::*;
            use cubecl::frontend::Cast as __CubeCast;

            #[cubecl::prelude::cube(debug_symbols)]
            pub fn body #parameters_of (#parameter #(#patterns: #types),*) #bounds_of #block

            pub fn expand #parameters_of (
                unit: &bad_econ_compute::system::Unit<'_>,
            ) #bounds_of {
                #ownership
                #binding
                body::expand #exactly (
                    unit.scope,
                    #selection
                    #(<#bindings as bad_econ_compute::system::SystemParam>::fetch(unit)),*
                );
            }
        }

        impl #parameters_of bad_econ_compute::system::System for #name #arguments_of #bounds_of {
            const FORM: bad_econ_compute::system::Form = #form;
            const MEASURE_ROW_WORK: bool = #measure;
            #inputs
            #work
            #row_program

            fn spec_under(
                &self,
                #standings: &bad_econ_compute::system::Standings,
            ) -> bad_econ_compute::system::SystemSpec {
                let declared = bad_econ_compute::system::SystemSpec {
                    functions: vec![#analysis],
                    name: #label,
                    location: #location,
                    temporaries: [#(<#owned as bad_econ_compute::system::SystemParam>::temporaries()),*].concat(),
                    journals: [#(<#owned as bad_econ_compute::system::SystemParam>::journals()),*].concat(),
                    draws_with: #draws_with,
                    form: Self::FORM,
                    extent: #extent,
                    filter: #filter,
                    lanes: #lanes,
                    key_writes: #partitioned,
                    whole_rows: Vec::new(),
                    aligned_rows: Vec::new(),
                    deferred_rows: Vec::new(),
                    scope: [#(<#owned as bad_econ_compute::system::SystemParam>::scope(
                        &|view: bad_econ_compute::system::View| {
                            view.scope(bad_econ_compute::system::Grasp::#grasps)
                        },
                    )),*]
                        .into_iter()
                        .max()
                        .unwrap_or_default(),
                    reads: [
                        vec![#(bad_econ_compute::system::Touch {
                            column: <#read_markers as ::bad_econ_core::table::ColumnMarker>::ID,
                            reach: bad_econ_compute::system::Reach::#read_reach,
                        }),*],
                        #(<#every as ::bad_econ_core::table::Table>::schema().touches()),*
                    ]
                    .concat(),
                    writes: [
                        vec![#(bad_econ_compute::system::Touch {
                            column: <#write_markers as ::bad_econ_core::table::ColumnMarker>::ID,
                            reach: bad_econ_compute::system::Reach::#write_reach,
                        }),*],
                        #(<#owned as bad_econ_compute::system::SystemParam>::gifts()
                            .iter()
                            .map(bad_econ_compute::system::Gift::touch)
                            .collect()),*
                    ]
                    .concat(),
                    gifts: [#(<#owned as bad_econ_compute::system::SystemParam>::gifts()),*]
                        .concat(),
                    past: Vec::new(),
                    faults: vec![#(::bad_econ_core::fault::FaultId::of::<#faults>()),*],
                    indexes: [
                        vec![#(<#indexes as ::bad_econ_core::index::Index>::id()),*],
                        #(<#owned as bad_econ_compute::system::SystemParam>::indexes()),*
                    ]
                    .concat(),
                    surveys: [#(<#owned as bad_econ_compute::system::SystemParam>::surveys()),*]
                        .concat(),
                    emits: vec![#(<#emitted as ::bad_econ_core::stream::Record>::NAME),*],
                    looks: [#(<#owned as bad_econ_compute::system::SystemParam>::looks()),*].concat(),
                    tables: [#(<#owned as bad_econ_compute::system::SystemParam>::tables()),*]
                        .concat(),
                    opened: Vec::new(),
                    loose: [#(<#owned as bad_econ_compute::system::SystemParam>::loose(
                        &|view: bad_econ_compute::system::View| {
                            view.scope(bad_econ_compute::system::Grasp::#grasps)
                        },
                    )),*]
                        .concat(),
                    spare: bad_econ_compute::system::Spare::joined([
                        #(<#owned as bad_econ_compute::system::SystemParam>::spare()),*
                    ]),
                    tallies: [
                        #(<#walked as bad_econ_compute::system::SystemParam>::tallies(),)*
                        #(<#owned as bad_econ_compute::system::SystemParam>::tallies()),*
                    ]
                    .concat(),
                    configs: [#(<#owned as bad_econ_compute::system::SystemParam>::configs()),*]
                        .concat(),
                    resources: [#(<#owned as bad_econ_compute::system::SystemParam>::resources()),*]
                        .concat(),
                    tracing: bad_econ_compute::system::Tracing::Listed,
                };
                #learned
            }

            fn expand(&self, unit: &bad_econ_compute::system::Unit<'_>) {
                #body_name::expand #exactly (unit);
            }
        }

        #launched
        #emitting
    };
    match (endpoint, transition) {
        (Some(endpoint), _) => endpoint.wrap(&item, over, kernel),
        (None, Some(transition)) => Ok(transition.wrap(&item, kernel)),
        (None, None) => Ok(kernel),
    }
}
