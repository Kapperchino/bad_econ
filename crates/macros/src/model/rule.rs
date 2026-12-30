use super::lifecycle::Stage;
use super::population::{self, Input, Population, Target};
use crate::{syntax::attribute, table::snake};
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::collections::BTreeSet;
use syn::{
    BinOp, Error, Expr, ExprField, Ident, ImplItemFn, Member, Pat, Result, ReturnType, Type,
    parse_quote,
    visit_mut::{self, VisitMut},
};

pub(super) struct Rule {
    pub stage: Stage,
    pub definition: TokenStream,
    pub step: TokenStream,
}

impl Rule {
    pub fn compile(owner: &Type, mut method: ImplItemFn) -> Result<Self> {
        let sig = &method.sig;
        if sig.asyncness.is_some()
            || sig.unsafety.is_some()
            || sig.constness.is_some()
            || !sig.generics.params.is_empty()
        {
            Err(Error::new_spanned(
                sig,
                "a model method must be a concrete synchronous function",
            ))?;
        }
        method.attrs.retain(|attr| !attr.path().is_ident("doc"));
        match method.attrs.as_slice() {
            [] => Ok(()),
            [attr] if attr.path().is_ident("every") => Ok(()),
            _ => Err(Error::new_spanned(
                sig,
                "expected at most one #[every(interval)] on a method",
            )),
        }?;
        let entity = population::name(owner)?;
        let row = format_ident!("{entity}Row");
        let name = format_ident!("{}_{}", snake(&entity), method.sig.ident);
        let receiver = method
            .sig
            .receiver()
            .filter(|arg| arg.reference.is_some())
            .ok_or_else(|| {
                Error::new_spanned(&method.sig, "use &self or &mut self on a model method")
            })?;
        let mutable = receiver.mutability;
        let mut body = Body::new(&entity);
        let mut inputs = Vec::new();
        for arg in method.sig.inputs.iter().skip(1) {
            match Population::parse(arg)? {
                Some(population) => body.populations.push(population),
                None => inputs.push(arg),
            }
        }
        body.visit_block_mut(&mut method.block);
        if let Some(error) = body.error {
            Err(error)?;
        }
        let extra = body.inputs.iter().map(|input| input.parameter(&entity));
        let block = &method.block;
        let step = body
            .stage
            .step(&entity, &name, attribute(&method.attrs, "every")?)?;
        let events = body.stage.parameter(&entity);
        match &method.sig.output {
            ReturnType::Default => Ok(Self {
                stage: body.stage,
                definition: quote! {
                    #[::bad_econ_core::system(over = #owner)]
                    fn #name(#mutable __entity: #row, #(#inputs,)* #(#extra,)* #events) #block
                },
                step,
            }),
            output
                if mutable.is_none()
                    && body.inputs.is_empty()
                    && body.populations.is_empty()
                    && matches!(body.stage, Stage::Update)
                    && method.attrs.is_empty() =>
            {
                Ok(Self {
                    stage: Stage::Update,
                    definition: quote! {
                        #[cube]
                        fn #name(__entity: &#row, #(#inputs,)*) #output #block
                    },
                    step: TokenStream::new(),
                })
            }
            _ => Err(Error::new_spanned(
                &method.sig,
                "calculations with a result take &self and ordinary values",
            )),
        }
    }
}

enum Neighborhood {
    Grid,
    Spatial,
}

struct Neighbor {
    name: Ident,
    kind: Neighborhood,
}

struct Body {
    owner: Ident,
    stage: Stage,
    loops: usize,
    inputs: BTreeSet<Input>,
    neighbors: Vec<Neighbor>,
    populations: Vec<Population>,
    error: Option<Error>,
}

fn named(expr: &Expr, name: &str) -> bool {
    matches!(expr, Expr::Path(path) if path.path.is_ident(name))
}

fn own(expr: &Expr) -> Option<&Ident> {
    match expr {
        Expr::Field(ExprField {
            base,
            member: Member::Named(field),
            ..
        }) if named(base, "self") => Some(field),
        _ => None,
    }
}

impl Body {
    fn new(entity: &Ident) -> Self {
        Self {
            owner: entity.clone(),
            stage: Stage::Update,
            loops: 0,
            inputs: BTreeSet::new(),
            neighbors: Vec::new(),
            populations: Vec::new(),
            error: None,
        }
    }

    fn neighbor(&self, base: &Expr) -> Option<&Neighborhood> {
        self.neighbors
            .iter()
            .rev()
            .find_map(|other| named(base, &other.name.to_string()).then_some(&other.kind))
    }

    fn neighborhood(
        &mut self,
        call: &syn::ExprMethodCall,
        walk: &syn::ExprForLoop,
    ) -> Result<Expr> {
        let mut walk = walk.clone();
        let name = match &*walk.pat {
            Pat::Ident(pat) => Ok(pat.ident.clone()),
            pat => Err(Error::new_spanned(pat, "name the neighbor in this loop")),
        }?;
        self.inputs.insert(Input::Neighbors);
        let kind = match call.method.to_string().as_str() {
            "neighbors" if call.args.is_empty() => {
                walk.expr = parse_quote!(__neighbors.around(__entity.id()));
                Neighborhood::Grid
            }
            "nearby" if call.args.len() == 2 => {
                let field = own(&call.args[0]).ok_or_else(|| {
                    Error::new_spanned(call, "use a position field with #[sight]")
                })?;
                let mut radius = call.args[1].clone();
                self.visit_expr_mut(&mut radius);
                let input = Input::Near(field.clone());
                let near = input.binding();
                self.inputs.insert(input);
                walk.expr =
                    parse_quote!(#near.within(__entity.#field(), #radius).except(__entity.id()));
                Neighborhood::Spatial
            }
            _ => Err(Error::new_spanned(
                call,
                "use self.neighbors() or self.nearby(self.position, radius)",
            ))?,
        };
        self.neighbors.push(Neighbor { name, kind });
        self.visit_block_mut(&mut walk.body);
        self.neighbors.pop();
        Ok(Expr::ForLoop(walk))
    }

    fn target(&self, expr: &Expr) -> Option<Target> {
        self.populations
            .iter()
            .find_map(|population| population.field(expr))
    }

    fn update(&mut self, field: &Ident, op: &str, value: &Expr) -> Expr {
        let method = format_ident!("{op}_{field}");
        let mut value = value.clone();
        self.visit_expr_mut(&mut value);
        parse_quote!(__entity.#method(#value))
    }

    fn compound(&mut self, binary: &syn::ExprBinary) -> Result<Option<Expr>> {
        let op = match binary.op {
            BinOp::MulAssign(_) => Some(quote!(*)),
            BinOp::DivAssign(_) => Some(quote!(/)),
            BinOp::RemAssign(_) => Some(quote!(%)),
            BinOp::BitAndAssign(_) => Some(quote!(&)),
            BinOp::BitOrAssign(_) => Some(quote!(|)),
            BinOp::BitXorAssign(_) => Some(quote!(^)),
            BinOp::ShlAssign(_) => Some(quote!(<<)),
            BinOp::ShrAssign(_) => Some(quote!(>>)),
            _ => None,
        };
        let left = &binary.left;
        let right = &binary.right;
        match (op, own(left)) {
            (Some(op), Some(field)) => Ok(Some(self.update(
                field,
                "set",
                &parse_quote!(#left #op (#right)),
            ))),
            (Some(_), None) if self.target(left).is_some() => {
                Err(Error::new_spanned(binary, "use += to sum contributions"))
            }
            _ => Ok(None),
        }
    }

    fn rewrite(&mut self, expr: &Expr) -> Result<Option<Expr>> {
        let changed = match expr {
            Expr::Assign(assign) if self.target(&assign.left).is_some() => {
                Err(Error::new_spanned(
                    &assign.left,
                    "concurrent assignments are ambiguous, use += to sum contributions",
                ))?
            }
            Expr::Assign(assign) => {
                own(&assign.left).map(|field| self.update(field, "set", &assign.right))
            }
            Expr::Binary(binary)
                if matches!(binary.op, BinOp::AddAssign(_) | BinOp::SubAssign(_)) =>
            {
                let op = match binary.op {
                    BinOp::AddAssign(_) => "add",
                    _ => "sub",
                };
                match self.target(&binary.left) {
                    Some(mut target) if matches!(binary.op, BinOp::AddAssign(_)) => {
                        let mut value = (*binary.right).clone();
                        self.visit_expr_mut(&mut value);
                        self.visit_expr_mut(&mut target.row);
                        Some(target.contribute(&mut self.inputs, value)?)
                    }
                    Some(_) => Err(Error::new_spanned(binary, "use += to sum contributions"))?,
                    None => own(&binary.left).map(|field| self.update(field, op, &binary.right)),
                }
            }
            Expr::Binary(binary) => self.compound(binary)?,
            Expr::Field(field) => {
                let member = &field.member;
                let base = &field.base;
                match &**base {
                    Expr::Path(path) if path.path.is_ident("self") => {
                        Some(parse_quote!(__entity.#member()))
                    }
                    _ if matches!(self.neighbor(base), Some(Neighborhood::Grid)) => {
                        Some(parse_quote!(__neighbors.at(#base).#member()))
                    }
                    _ if matches!(self.neighbor(base), Some(Neighborhood::Spatial)) => {
                        Some(parse_quote!(__neighbors.at(#base.id).#member()))
                    }
                    _ => self.target(expr).map(|mut target| {
                        self.visit_expr_mut(&mut target.row);
                        target.read(&mut self.inputs)
                    }),
                }
            }
            Expr::MethodCall(call) if named(&call.receiver, "self") => {
                let mut args = call.args.clone();
                args.iter_mut().for_each(|arg| self.visit_expr_mut(arg));
                match call.method.to_string().as_str() {
                    "spawn" | "despawn" if self.loops > 0 => Err(Error::new_spanned(
                        call,
                        "spawn or despawn once outside a loop",
                    ))?,
                    "spawn" if args.len() == 1 => Some(self.stage.spawn(&self.owner, &args[0])?),
                    "despawn" if args.is_empty() => Some(self.stage.despawn(&self.owner, expr)?),
                    "index" if args.is_empty() => Some(parse_quote!(__entity.id().row())),
                    "day" if args.is_empty() => {
                        self.inputs.insert(Input::Clock);
                        Some(parse_quote!(__clock.day()))
                    }
                    "random" => {
                        self.inputs.insert(Input::Random);
                        Some(parse_quote!(__draw.unit(#args)))
                    }
                    _ => {
                        let function = format_ident!("{}_{}", snake(&self.owner), call.method);
                        Some(parse_quote!(#function(&__entity, #args)))
                    }
                }
            }
            Expr::MethodCall(call)
                if matches!(self.neighbor(&call.receiver), Some(Neighborhood::Spatial))
                    && matches!(
                        call.method.to_string().as_str(),
                        "offset" | "distance_squared"
                    )
                    && call.args.is_empty() =>
            {
                let other = &call.receiver;
                let method = &call.method;
                Some(parse_quote!(#other.#method))
            }
            Expr::MethodCall(call) if call.method == "len" && call.args.is_empty() => self
                .populations
                .iter()
                .find_map(|population| population.count(&call.receiver, &mut self.inputs)),
            Expr::ForLoop(walk) => match &*walk.expr {
                Expr::MethodCall(call) if named(&call.receiver, "self") => {
                    Some(self.neighborhood(call, walk)?)
                }
                _ => None,
            },
            Expr::Cast(cast) => {
                let ty = &cast.ty;
                let mut value = cast.expr.clone();
                self.visit_expr_mut(&mut value);
                Some(parse_quote!(#ty::cast_from(#value)))
            }
            _ => None,
        };
        Ok(changed)
    }
}

impl VisitMut for Body {
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        let nesting = self.loops;
        self.loops += usize::from(matches!(
            expr,
            Expr::ForLoop(_) | Expr::While(_) | Expr::Loop(_)
        ));
        match self.rewrite(expr) {
            Ok(Some(changed)) => *expr = changed,
            Ok(None) => visit_mut::visit_expr_mut(self, expr),
            Err(error) => self.error = Some(error),
        }
        self.loops = nesting;
    }
}
