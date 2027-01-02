use crate::{columns::type_name, syntax::marked};
use quote::{format_ident, quote};
use std::collections::BTreeSet;
use syn::{
    BinOp, Error, Expr, Ident, Lit, Pat, Result, Stmt, parse_quote,
    visit::{self, Visit},
    visit_mut::{self, VisitMut},
};

fn assignment(op: &BinOp) -> bool {
    matches!(
        op,
        BinOp::AddAssign(_)
            | BinOp::SubAssign(_)
            | BinOp::MulAssign(_)
            | BinOp::DivAssign(_)
            | BinOp::RemAssign(_)
            | BinOp::BitOrAssign(_)
            | BinOp::BitXorAssign(_)
            | BinOp::BitAndAssign(_)
            | BinOp::ShlAssign(_)
            | BinOp::ShrAssign(_)
    )
}

fn name(expr: &Expr) -> Option<&Ident> {
    match expr {
        Expr::Path(path) => path.path.get_ident(),
        _ => None,
    }
}

#[derive(Default)]
struct Writes(BTreeSet<Ident>);

impl<'ast> Visit<'ast> for Writes {
    fn visit_expr(&mut self, expr: &'ast Expr) {
        let place = match expr {
            Expr::Binary(binary) if assignment(&binary.op) => name(&binary.left),
            Expr::Assign(store) => name(&store.left),
            _ => None,
        };
        self.0.extend(place.cloned());
        visit::visit_expr(self, expr);
    }
}

pub(super) struct Lower {
    row: Option<Ident>,
    writes: Writes,
    locals: BTreeSet<Ident>,
}

impl Lower {
    pub(super) fn block(block: &mut syn::Block) {
        Self::body(block, None);
    }

    pub(super) fn body(block: &mut syn::Block, row: Option<Ident>) {
        let mut writes = Writes::default();
        writes.visit_block(block);
        Self {
            row,
            writes,
            locals: BTreeSet::new(),
        }
        .visit_block_mut(block);
    }

    fn operator(op: &BinOp) -> Result<Ident> {
        let name = match op {
            BinOp::Add(_) | BinOp::AddAssign(_) => "Add",
            BinOp::Sub(_) | BinOp::SubAssign(_) => "Subtract",
            BinOp::Mul(_) | BinOp::MulAssign(_) => "Multiply",
            BinOp::Div(_) | BinOp::DivAssign(_) => "Divide",
            BinOp::Rem(_) | BinOp::RemAssign(_) => "Modulo",
            BinOp::BitXor(_) | BinOp::BitXorAssign(_) => "ExclusiveOr",
            BinOp::BitAnd(_) | BinOp::BitAndAssign(_) => "And",
            BinOp::BitOr(_) | BinOp::BitOrAssign(_) => "InclusiveOr",
            BinOp::Shl(_) | BinOp::ShlAssign(_) => "ShiftLeft",
            BinOp::Shr(_) | BinOp::ShrAssign(_) => "ShiftRight",
            BinOp::Eq(_) => "Equal",
            BinOp::Lt(_) => "Less",
            BinOp::Le(_) => "LessEqual",
            BinOp::Ne(_) => "NotEqual",
            BinOp::Ge(_) => "GreaterEqual",
            BinOp::Gt(_) => "Greater",
            _ => Err(Error::new_spanned(
                op,
                "shader assignments need an explicit store",
            ))?,
        };
        Ok(format_ident!("{name}"))
    }

    fn column(&self, place: &Expr) -> Option<Expr> {
        let row = self.row.as_ref()?;
        let field = super::infer::field(place, row)?.to_string();
        Some(parse_quote!(#row[#field]))
    }

    fn store(&mut self, place: &Expr, op: Option<&BinOp>, right: &mut Expr) -> Result<Expr> {
        let id = self
            .column(place)
            .or_else(|| {
                name(place)
                    .filter(|id| self.locals.contains(*id))
                    .map(|_| place.clone())
            })
            .ok_or_else(|| Error::new_spanned(place, "expected a mutable word local"))?;
        self.visit_expr_mut(right);
        let value = match op {
            Some(op) => {
                let op = Self::operator(op)?;
                quote!(__code.binary(bad_econ_compute::system::shader::BinaryOperator::#op, #id.load(__code), #right))
            }
            None => quote!(#right),
        };
        Ok(parse_quote!(#id.store(__code, #value)))
    }

    fn range(&mut self, loop_: &mut syn::ExprForLoop) -> Result<Expr> {
        let pat = &loop_.pat;
        let (start, end) = match loop_.expr.as_mut() {
            Expr::Range(syn::ExprRange {
                start: Some(start),
                end: Some(end),
                limits: syn::RangeLimits::HalfOpen(_),
                ..
            }) => (start, end),
            range => Err(Error::new_spanned(
                range,
                "expected start..end in a shader loop",
            ))?,
        };
        self.visit_expr_mut(start);
        self.visit_expr_mut(end);
        let outer = self.locals.clone();
        if let Pat::Ident(binding) = pat.as_ref() {
            self.locals.remove(&binding.ident);
        }
        let body = &mut loop_.body;
        self.visit_block_mut(body);
        self.locals = outer;
        match marked(&loop_.attrs, "unroll") {
            true => Ok(parse_quote!(for #pat in #start..#end #body)),
            false => Ok(parse_quote!({ __code.flow().range(#start, #end, |#pat| #body); })),
        }
    }

    fn lower(&mut self, expr: &mut Expr) -> Result<Expr> {
        match expr {
            Expr::Const(value) => match value.block.stmts.as_slice() {
                [Stmt::Expr(fixed, None)] => Ok(fixed.clone()),
                _ => Err(Error::new_spanned(
                    value,
                    "expected a single fixed expression",
                )),
            },
            Expr::Macro(value) if value.mac.path.is_ident("comptime") => value.mac.parse_body(),
            Expr::Path(path)
                if path
                    .path
                    .get_ident()
                    .is_some_and(|id| self.locals.contains(id)) =>
            {
                Ok(parse_quote!(#path.load(__code)))
            }
            Expr::Field(_) if self.row.is_some() => {
                let column = self
                    .column(expr)
                    .ok_or_else(|| Error::new_spanned(&*expr, "expected a row field"))?;
                Ok(parse_quote!(#column.load(__code)))
            }
            Expr::Assign(store) => self.store(&store.left, None, &mut store.right),
            Expr::Binary(binary) if assignment(&binary.op) => {
                self.store(&binary.left, Some(&binary.op), &mut binary.right)
            }
            Expr::ForLoop(loop_) => self.range(loop_),
            _ => {
                visit_mut::visit_expr_mut(self, expr);
                Self::expression(expr)
            }
        }
    }

    fn expression(expr: &mut Expr) -> Result<Expr> {
        match expr {
            Expr::Struct(record) => {
                if record.rest.is_some() {
                    Err(Error::new_spanned(
                        &*record,
                        "list every shader record field",
                    ))?;
                }
                let ty = super::record_type(&syn::Type::Path(syn::TypePath {
                    qself: None,
                    path: record.path.clone(),
                }))?;
                let fields = record.fields.iter().map(|field| {
                    let name = &field.member;
                    let value = &field.expr;
                    quote!(#name: bad_econ_compute::system::shader::Operand::value(#value, __code))
                });
                Ok(parse_quote!(#ty { #(#fields,)* }))
            }
            Expr::Paren(inner) => Ok(*inner.expr.clone()),
            Expr::Binary(binary) => {
                let left = &binary.left;
                let right = &binary.right;
                match &binary.op {
                    BinOp::And(_) => Ok(
                        parse_quote!(__code.flow().condition(#left, || #right, || __code.falsity())),
                    ),
                    BinOp::Or(_) => Ok(
                        parse_quote!(__code.flow().condition(#left, || __code.truth(), || #right)),
                    ),
                    op => {
                        let op = Self::operator(op)?;
                        Ok(
                            parse_quote!(__code.binary(bad_econ_compute::system::shader::BinaryOperator::#op, #left, #right)),
                        )
                    }
                }
            }
            Expr::While(loop_) => {
                let test = &loop_.cond;
                let body = &loop_.body;
                Ok(parse_quote!({ __code.flow().repeat(|| #test, || #body); }))
            }
            Expr::If(branch) => {
                let test = &branch.cond;
                let yes = &branch.then_branch;
                let no = branch.else_branch.as_ref().map(|(_, value)| quote!(#value));
                match (yes.stmts.last(), no) {
                    (Some(Stmt::Expr(_, None)), Some(no)) => {
                        Ok(parse_quote!(__code.flow().choose(#test, || #yes, || #no)))
                    }
                    (_, no) => Ok(parse_quote!({ __code.branch(#test, || #yes, || { #no }); })),
                }
            }
            Expr::MethodCall(call) => {
                call.args.insert(0, parse_quote!(__code));
                Ok(expr.clone())
            }
            Expr::Call(call) => {
                let name = name(&call.func)
                    .ok_or_else(|| Error::new_spanned(&call.func, "expected a shader operation"))?;
                let args = &call.args;
                Ok(parse_quote!(__code.#name(#args)))
            }
            Expr::Cast(cast) if type_name(&cast.ty) == "u32" => {
                let value = &cast.expr;
                Ok(parse_quote!(__code.flag(#value)))
            }
            Expr::Lit(literal) => match &literal.lit {
                Lit::Bool(value) if value.value => Ok(parse_quote!(__code.truth())),
                Lit::Bool(_) => Ok(parse_quote!(__code.falsity())),
                _ => Ok(expr.clone()),
            },
            _ => Ok(expr.clone()),
        }
    }
}

impl VisitMut for Lower {
    fn visit_block_mut(&mut self, block: &mut syn::Block) {
        let outer = self.locals.clone();
        visit_mut::visit_block_mut(self, block);
        self.locals = outer;
    }

    fn visit_local_mut(&mut self, local: &mut syn::Local) {
        visit_mut::visit_local_mut(self, local);
        if let Pat::Ident(binding) = &mut local.pat {
            let id = &binding.ident;
            self.locals.remove(id);
            if let Some(init) = &mut local.init
                && binding.mutability.is_some()
                && self.writes.0.contains(id)
            {
                binding.mutability = None;
                self.locals.insert(id.clone());
                let value = &init.expr;
                *init.expr = parse_quote!(__code.flow().word(#value));
            }
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        *expr = self
            .lower(expr)
            .unwrap_or_else(|error| Expr::Verbatim(error.into_compile_error()));
    }
}
