use proc_macro2::TokenStream;
use quote::quote;
use std::collections::{BTreeMap, BTreeSet};
use syn::{BinOp, Expr, Ident, ItemFn, Lit, Member, Pat, Stmt, Type};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Field {
    Word,
    Buffer,
}

impl Field {
    fn ty(self) -> TokenStream {
        match self {
            Self::Word => quote!(u32),
            Self::Buffer => quote!(bad_econ_compute::storage::tiles::Words),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Word,
    Condition,
    Statement,
}

struct Inference<'a> {
    config: &'a Ident,
    members: Option<&'a Ident>,
    stores: BTreeSet<Ident>,
    fields: BTreeMap<Ident, Field>,
    locals: BTreeMap<Ident, Kind>,
}

fn ident(pattern: &Pat) -> Option<&Ident> {
    match pattern {
        Pat::Ident(id) if id.subpat.is_none() && id.by_ref.is_none() && id.ident != "__code" => {
            Some(&id.ident)
        }
        _ => None,
    }
}

fn variable(expr: &Expr) -> Option<&Ident> {
    match expr {
        Expr::Path(path) => path.path.get_ident(),
        _ => None,
    }
}

pub(super) fn field(expr: &Expr, owner: &Ident) -> Option<Ident> {
    match expr {
        Expr::Field(access) if variable(&access.base)? == owner => match &access.member {
            Member::Named(id) => Some(id.clone()),
            _ => None,
        },
        _ => None,
    }
}

impl Inference<'_> {
    fn bind(&mut self, expr: &Expr, kind: Field) -> Option<()> {
        let id = field(expr, self.config)?;
        (*self.fields.entry(id).or_insert(kind) == kind).then_some(())
    }

    fn statements(&mut self, statements: &[Stmt]) -> Option<()> {
        let outer = self.locals.clone();
        for statement in statements {
            match statement {
                Stmt::Local(local) if local.attrs.is_empty() => {
                    let id = ident(&local.pat)?;
                    (id != self.config && Some(id) != self.members).then_some(())?;
                    let value = self.expression(&local.init.as_ref()?.expr)?;
                    (value != Kind::Statement).then_some(())?;
                    self.locals.insert(id.clone(), value);
                }
                Stmt::Expr(expr, _) => (self.expression(expr)? == Kind::Statement).then_some(())?,
                _ => None?,
            }
        }
        self.locals = outer;
        Some(())
    }

    fn store(&mut self, place: &Expr, value: &Expr) -> Option<Kind> {
        let name = field(place, self.config)?;
        self.bind(place, Field::Word)?;
        self.stores.insert(name);
        (self.expression(value)? == Kind::Word).then_some(Kind::Statement)
    }

    fn expression(&mut self, expr: &Expr) -> Option<Kind> {
        use Kind::*;
        match expr {
            Expr::Path(_) => self.locals.get(variable(expr)?).copied(),
            Expr::Paren(value) => self.expression(&value.expr),
            Expr::Field(_)
                if self
                    .members
                    .and_then(|id| field(expr, id))
                    .is_some_and(|id| {
                        matches!(id.to_string().as_str(), "item" | "unit" | "group" | "width")
                    }) =>
            {
                Some(Word)
            }
            Expr::Field(_) => self.bind(expr, Field::Word).map(|_| Word),
            Expr::Lit(value) if matches!(&value.lit, Lit::Int(n) if matches!(n.suffix(), "" | "u32") && n.base10_parse::<u32>().is_ok()) => {
                Some(Word)
            }
            Expr::Cast(cast) if crate::columns::type_name(&cast.ty) == "u32" => {
                (self.expression(&cast.expr)? == Condition).then_some(Word)
            }
            Expr::Binary(binary)
                if self.members.is_none()
                    && matches!(binary.op, BinOp::AddAssign(_) | BinOp::SubAssign(_)) =>
            {
                self.store(&binary.left, &binary.right)
            }
            Expr::Binary(binary) => {
                let left = self.expression(&binary.left)?;
                (self.expression(&binary.right)? == left).then_some(())?;
                match (&binary.op, left) {
                    (
                        BinOp::Add(_)
                        | BinOp::Sub(_)
                        | BinOp::Mul(_)
                        | BinOp::BitAnd(_)
                        | BinOp::BitOr(_)
                        | BinOp::BitXor(_),
                        Word,
                    ) => Some(Word),
                    (
                        BinOp::Gt(_)
                        | BinOp::Ge(_)
                        | BinOp::Lt(_)
                        | BinOp::Le(_)
                        | BinOp::Eq(_)
                        | BinOp::Ne(_),
                        Word,
                    ) => Some(Condition),
                    (BinOp::And(_) | BinOp::Or(_), Condition) => Some(Condition),
                    _ => None,
                }
            }
            Expr::Assign(assign)
                if self.members.is_none() && matches!(*assign.left, Expr::Field(_)) =>
            {
                self.store(&assign.left, &assign.right)
            }
            Expr::Assign(assign) => {
                let target = self.locals.get(variable(&assign.left)?).copied()?;
                (target == Word && self.expression(&assign.right)? == Word).then_some(Statement)
            }
            Expr::MethodCall(call) if self.members.is_some() && call.turbofish.is_none() => {
                self.bind(&call.receiver, Field::Buffer)?;
                for arg in &call.args {
                    (self.expression(arg)? == Word).then_some(())?;
                }
                match (call.method.to_string().as_str(), call.args.len()) {
                    ("get", 1) => Some(Word),
                    ("set", 2) => Some(Statement),
                    _ => None,
                }
            }
            Expr::If(branch) if branch.else_branch.is_none() => {
                (self.expression(&branch.cond)? == Condition).then_some(())?;
                self.statements(&branch.then_branch.stmts)?;
                Some(Statement)
            }
            _ => None,
        }
    }

    fn emit(self, config: &Type) -> TokenStream {
        let declarations = self.fields.iter().map(|(name, field)| {
            let ty = field.ty();
            quote!(#name: <#ty as __shader::ShaderInput>::Fields)
        });
        let bindings = self.fields.iter().map(|(name, field)| {
            let ty = field.ty();
            quote!(#name: __shader::field::<#config, _, #ty>(|settings| &settings.#name, &mut input.#name, &mut frame)?)
        });
        quote! {
            #[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
            struct Fields { #(#declarations,)* }
            let fields = Fields { #(#bindings,)* };
        }
    }
}

pub(super) fn layout(item: &ItemFn, ty: &Type, input: &Pat, members: &Pat) -> Option<TokenStream> {
    let (first, rest) = item.block.stmts.split_first()?;
    let local = match first {
        Stmt::Local(local) => Some(local),
        _ => None,
    }?;
    (field(&local.init.as_ref()?.expr, ident(input)?)? == "value").then_some(())?;
    let mut plan = Inference {
        config: ident(&local.pat)?,
        members: Some(ident(members)?),
        stores: BTreeSet::new(),
        fields: BTreeMap::new(),
        locals: BTreeMap::new(),
    };
    plan.statements(rest)?;
    plan.fields
        .values()
        .any(|field| *field == Field::Buffer)
        .then(|| plan.emit(ty))
}

pub(crate) fn row(item: &ItemFn, owner: &Ident) -> Option<TokenStream> {
    (owner != "__code"
        && item.sig.inputs.len() == 1
        && item.sig.generics.params.is_empty()
        && item.attrs.iter().all(|attr| attr.path().is_ident("doc")))
    .then_some(())?;
    let mut plan = Inference {
        config: owner,
        members: None,
        stores: BTreeSet::new(),
        fields: BTreeMap::new(),
        locals: BTreeMap::new(),
    };
    plan.statements(&item.block.stmts)?;
    let mut block = item.block.clone();
    super::Lower::body(&mut block, Some(owner.clone()));
    let columns = plan.fields.keys().map(ToString::to_string);
    let writes = plan.stores.iter().map(ToString::to_string);
    let name = &item.sig.ident;
    (!plan.stores.is_empty()).then(|| {
        quote! {
            const ROW_SHADER: Option<bad_econ_compute::system::shader::RowShader> =
                Some(bad_econ_compute::system::shader::RowShader {
                    name: stringify!(#name),
                    columns: &[#(#columns,)*],
                    writes: &[#(#writes,)*],
                    build: |__code, #owner| #block,
                });
        }
    })
}
