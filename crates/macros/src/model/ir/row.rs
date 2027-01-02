use super::{Mutation, Op, Program, Symbols, Target, Value};
use crate::columns::{argument, type_name};
use proc_macro2::TokenStream;
use quote::quote;
use std::collections::BTreeMap;
use syn::{BinOp, Block, Expr, FnArg, Ident, ItemFn, Lit, Pat, Stmt, Type};

#[derive(Default)]
struct Row {
    symbols: Symbols,
    key: Option<Ident>,
    source: Option<Source>,
    locals: BTreeMap<Ident, usize>,
    indices: BTreeMap<Ident, u32>,
    steps: Vec<TokenStream>,
    values: usize,
    iterations: u32,
}

struct Source {
    id: Ident,
    ty: Type,
    reads: usize,
}

fn name(expr: &Expr) -> Option<&Ident> {
    match expr {
        Expr::Path(path) => path.path.get_ident(),
        _ => None,
    }
}

fn integer(expr: &Expr) -> Option<u32> {
    match expr {
        Expr::Lit(lit)
            if let Lit::Int(n) = &lit.lit
                && matches!(n.suffix(), "" | "u32") =>
        {
            n.base10_parse().ok()
        }
        _ => None,
    }
}

fn simple(pat: &Pat) -> Option<&Ident> {
    match pat {
        Pat::Ident(id) if id.by_ref.is_none() && id.subpat.is_none() => Some(&id.ident),
        _ => None,
    }
}

pub(in crate::model) fn compile(item: &ItemFn, owner: &Ident, table: &Type) -> Option<TokenStream> {
    (item.sig.generics.params.is_empty()
        && matches!(item.sig.output, syn::ReturnType::Default)
        && item
            .attrs
            .iter()
            .all(|attr| attr.path().is_ident("doc") || attr.path().is_ident("partitioned")))
    .then_some(())?;
    let mut row = Row::default();
    row.symbols.rows.insert(owner.clone());
    for arg in &item.sig.inputs {
        let FnArg::Typed(arg) = arg else { None? };
        let id = simple(&arg.pat)?;
        match id == owner {
            true => (type_name(&arg.ty) == format!("{}Row", type_name(table))).then_some(())?,
            false if argument(&arg.ty, "At").is_some() => {
                row.key.replace(id.clone()).is_none().then_some(())?;
            }
            false if matches!(*arg.ty, Type::Path(_)) && item.sig.inputs.len() == 2 => {
                row.source = Some(Source {
                    reads: 0,
                    id: id.clone(),
                    ty: (*arg.ty).clone(),
                });
            }
            _ => None?,
        }
    }
    (row.key.is_some() == crate::syntax::marked(&item.attrs, "partitioned")).then_some(())?;
    row.block(&item.block, None)?;
    row.source
        .as_ref()
        .is_none_or(|source| source.reads > 0)
        .then_some(())?;
    Some(row.steps())
}

pub(in crate::model) fn method(item: &syn::ImplItemFn) -> Option<TokenStream> {
    (item.sig.inputs.len() == 1
        && item.sig.receiver()?.mutability.is_some()
        && matches!(item.sig.output, syn::ReturnType::Default))
    .then_some(())?;
    let mut row = Row {
        symbols: Symbols::inline(BTreeMap::new()),
        ..Row::default()
    };
    row.block(&item.block, None)?;
    let steps = row.steps();
    Some(quote!(#[model_program(#steps)]))
}

impl Row {
    fn local_name(&self, id: &Ident) -> bool {
        !self.symbols.rows.contains(id)
            && Some(id) != self.key.as_ref()
            && self.source.as_ref().is_none_or(|s| s.id != *id)
            && !self.locals.contains_key(id)
    }

    fn steps(self) -> TokenStream {
        let steps = self.steps;
        match self.source {
            None => quote!(__ir::Program::new(__name,&[#(#steps,)*],|cell|__schema.row_kind(cell))),
            Some(Source { ty, .. }) => quote!({
                let __related=<#ty as bad_econ_compute::system::SystemParam>::row_source()?;
                (__related.table!=__schema.name).then_some(())?;
                __ir::Program::new(__name,&[#(#steps,)*],|cell|match cell.index {
                    __ir::Index::Related{..}=>(__related.kind)(cell),
                    _=>__schema.row_kind(cell),
                })
            }),
        }
    }

    fn value(&mut self, op: TokenStream) -> usize {
        let id = self.values;
        self.steps.push(quote!(__ir::Step::Value(#op)));
        self.values += 1;
        id
    }

    fn binary(&mut self, op: TokenStream, left: usize, right: usize) -> usize {
        self.value(quote!(__ir::Op::Binary(__ir::Operator::#op,__ir::Id(#left),__ir::Id(#right))))
    }

    fn select(&mut self, test: usize, yes: usize, no: usize) -> usize {
        self.value(
            quote!(__ir::Op::Select{test:__ir::Id(#test),yes:__ir::Id(#yes),no:__ir::Id(#no)}),
        )
    }

    fn cell(&self, expr: &Expr) -> Option<TokenStream> {
        let (field, index) = match expr {
            Expr::Index(index) => {
                let field = self.symbols.field(&index.expr)?;
                let at = match index.index.as_ref() {
                    Expr::Path(p) if Some(p.path.get_ident()?) == self.key.as_ref() => {
                        quote!(__ir::Index::Current)
                    }
                    Expr::Call(call)
                        if self.key.is_none()
                            && call.args.len() == 1
                            && let Expr::Path(path) = call.func.as_ref()
                            && path.path.segments.len() == 2
                            && path.path.segments[0].ident == "At"
                            && path.path.segments[1].ident == "new" =>
                    {
                        let expr = &call.args[0];
                        let key =
                            integer(expr).or_else(|| self.indices.get(name(expr)?).copied())?;
                        quote!(__ir::Index::Fixed(#key))
                    }
                    _ => None?,
                };
                (field, at)
            }
            _ => (self.symbols.field(expr)?, quote!(__ir::Index::Single)),
        };
        let name = field.to_string();
        Some(quote!(__ir::Cell{name:#name,index:#index}))
    }

    fn operand(&mut self, value: &Value<'_>) -> Option<usize> {
        let op = match (value.op, value.source, value.inputs.as_slice()) {
            (Op::Literal, Expr::Lit(lit), _) => match &lit.lit {
                Lit::Int(n) if n.suffix() == "u64" => {
                    let n = n.base10_parse::<u64>().ok()?;
                    quote!(__ir::Op::Wide(#n))
                }
                Lit::Bool(b) => quote!(__ir::Op::Flag(#b)),
                _ => {
                    let n = integer(value.source)?;
                    quote!(__ir::Op::Word(#n))
                }
            },
            (Op::Load(_) | Op::Index, expr, _) => {
                let cell = self.cell(expr)?;
                quote!(__ir::Op::Load(#cell))
            }
            (Op::Call(_), Expr::MethodCall(call), _)
                if call.args.is_empty() && call.turbofish.is_none() =>
            {
                match call.method.to_string().as_str() {
                    "index" if Some(name(&call.receiver)?) == self.key.as_ref() => {
                        quote!(__ir::Op::Key)
                    }
                    "row"
                        if let Expr::MethodCall(id) = call.receiver.as_ref()
                            && id.method == "id"
                            && id.args.is_empty()
                            && id.turbofish.is_none()
                            && self.symbols.rows.contains(name(&id.receiver)?) =>
                    {
                        quote!(__ir::Op::Row)
                    }
                    _ if let Expr::MethodCall(at) = call.receiver.as_ref()
                        && at.method == "at"
                        && at.turbofish.is_none()
                        && at.args.len() == 1
                        && name(&at.receiver)? == &self.source.as_ref()?.id =>
                    {
                        self.source.as_mut()?.reads += 1;
                        let via = self.symbols.field(&at.args[0])?.to_string();
                        let field = call.method.to_string();
                        quote!(__ir::Op::Load(__ir::Cell{name:#field,index:__ir::Index::Related {table:__related.table,via:#via}}))
                    }
                    _ => None?,
                }
            }
            (Op::Cast, Expr::Cast(cast), [input]) => {
                let to = match type_name(&cast.ty).as_str() {
                    "u32" => quote!(Word),
                    "u64" => quote!(Wide),
                    _ => None?,
                };
                let arg = self.expression(input)?;
                quote!(__ir::Op::Cast(__ir::Kind::#to,__ir::Id(#arg)))
            }
            _ => None?,
        };
        Some(self.value(op))
    }

    fn expression(&mut self, value: &Value<'_>) -> Option<usize> {
        match (value.op, value.inputs.as_slice()) {
            (Op::Name(id), _) => self.locals.get(id).copied(),
            (Op::Group, [inner]) => self.expression(inner),
            (Op::Binary(op), [a, b]) => {
                let op = match op {
                    BinOp::Add(_) => quote!(Add),
                    BinOp::Sub(_) => quote!(Subtract),
                    BinOp::Mul(_) => quote!(Multiply),
                    BinOp::Div(_) => quote!(Divide),
                    BinOp::Rem(_) => quote!(Remainder),
                    BinOp::BitAnd(_) => quote!(And),
                    BinOp::BitOr(_) => quote!(Or),
                    BinOp::BitXor(_) => quote!(Xor),
                    BinOp::And(_) => quote!(Both),
                    BinOp::Or(_) => quote!(Either),
                    BinOp::Eq(_) => quote!(Equal),
                    BinOp::Ne(_) => quote!(NotEqual),
                    BinOp::Lt(_) => quote!(Less),
                    BinOp::Le(_) => quote!(LessEqual),
                    BinOp::Gt(_) => quote!(Greater),
                    BinOp::Ge(_) => quote!(GreaterEqual),
                    _ => None?,
                };
                let left = self.expression(a)?;
                let right = self.expression(b)?;
                Some(self.binary(op, left, right))
            }
            (Op::Branch, [test, yes, no]) if matches!(value.source,Expr::If(b) if b.else_branch.is_some() && matches!(b.then_branch.stmts.as_slice(),[Stmt::Expr(_,None)])) =>
            {
                let test = self.expression(test)?;
                let yes = self.expression(yes)?;
                let no = self.expression(no)?;
                Some(self.select(test, yes, no))
            }
            (Op::Block, [inner]) if matches!(value.source, Expr::Block(b) if matches!(b.block.stmts.as_slice(),[Stmt::Expr(_,None)])) => {
                self.expression(inner)
            }
            _ => self.operand(value),
        }
    }

    fn store(
        &mut self,
        place: &Expr,
        mut value: usize,
        update: Option<&BinOp>,
        test: Option<usize>,
    ) -> Option<()> {
        let local = name(place);
        let field = self.cell(place);
        let mut store = quote!(Assign);
        if let Some(op) = update {
            let op = match op {
                BinOp::AddAssign(_) => quote!(Add),
                BinOp::SubAssign(_) => quote!(Subtract),
                _ => None?,
            };
            let prior = match local {
                Some(id) => *self.locals.get(id)?,
                None => {
                    let cell = field.as_ref()?;
                    self.value(quote!(__ir::Op::Load(#cell)))
                }
            };
            value = self.binary(op, prior, value);
            store = quote!(Update);
        }
        match local {
            Some(id) => {
                let previous = *self.locals.get(id)?;
                let next = test.map_or(value, |cond| self.select(cond, value, previous));
                self.locals.insert(id.clone(), next);
            }
            None => {
                let cell = field?;
                (self.key.is_none() || matches!(place, Expr::Index(_))).then_some(())?;
                let test = test.map_or_else(|| quote!(None), |id| quote!(Some(__ir::Id(#id))));
                self.steps.push(quote!(__ir::Step::Write{cell:#cell,value:__ir::Id(#value),test:#test,store:__ir::Store::#store}));
            }
        }
        Some(())
    }

    fn block(&mut self, block: &Block, test: Option<usize>) -> Option<()> {
        let symbols = Symbols {
            rows: self.symbols.rows.clone(),
            ..Default::default()
        };
        let program = Program::lower(&symbols, block);
        let outer = self.locals.clone();
        for (instruction, stmt) in program.steps.iter().zip(&block.stmts) {
            let value = instruction.value.as_ref()?;
            match (&instruction.target, stmt, value.op) {
                (_, Stmt::Local(local), _)
                    if local.attrs.is_empty() && local.init.as_ref()?.diverge.is_none() =>
                {
                    let id = simple(&local.pat)?;
                    self.local_name(id).then_some(())?;
                    let index = self.expression(value)?;
                    self.locals.insert(id.clone(), index);
                }
                (Target::Column(_), Stmt::Expr(Expr::Assign(assign), _), _)
                    if assign.attrs.is_empty() =>
                {
                    let rhs = self.expression(value)?;
                    self.store(&assign.left, rhs, None, test)?;
                }
                (
                    _,
                    Stmt::Expr(expr, _),
                    Op::Store(Mutation::Assign { target, .. } | Mutation::Update { target, .. }),
                ) => {
                    let rhs = self.expression(value.inputs.last()?)?;
                    let update = match expr {
                        Expr::Binary(b) if b.attrs.is_empty() => Some(&b.op),
                        Expr::Assign(a) if a.attrs.is_empty() => None,
                        _ => None?,
                    };
                    self.store(target, rhs, update, test)?;
                }
                (_, Stmt::Expr(Expr::If(branch), _), Op::Branch) if branch.attrs.is_empty() => {
                    let cond = self.expression(value.inputs.first()?)?;
                    let guard = test.map_or(cond, |parent| self.binary(quote!(Both), parent, cond));
                    self.block(&branch.then_branch, Some(guard))?;
                    if let Some((_, other)) = &branch.else_branch {
                        let Expr::Block(other) = other.as_ref() else {
                            None?
                        };
                        let no = self.value(quote!(__ir::Op::Flag(false)));
                        let opposite = self.binary(quote!(Equal), cond, no);
                        let guard = test.map_or(opposite, |parent| {
                            self.binary(quote!(Both), parent, opposite)
                        });
                        self.block(&other.block, Some(guard))?;
                    }
                }
                (_, Stmt::Expr(Expr::ForLoop(walk), _), Op::Loop) => self.range(walk, test)?,
                _ => None?,
            }
        }
        self.locals.retain(|id, _| outer.contains_key(id));
        Some(())
    }

    fn range(&mut self, walk: &syn::ExprForLoop, test: Option<usize>) -> Option<()> {
        let variable = simple(&walk.pat)?;
        (matches!(walk.pat.as_ref(),Pat::Ident(p) if p.mutability.is_none())
            && self.local_name(variable)
            && walk.attrs.iter().all(|attr| attr.path().is_ident("unroll")))
        .then_some(())?;
        let range = match walk.expr.as_ref() {
            Expr::Const(c) if let [Stmt::Expr(range, None)] = c.block.stmts.as_slice() => range,
            range => range,
        };
        let Expr::Range(range) = range else { None? };
        matches!(range.limits, syn::RangeLimits::HalfOpen(_)).then_some(())?;
        let start = integer(range.start.as_ref()?)?;
        let end = integer(range.end.as_ref()?)?;
        self.iterations = self.iterations.checked_add(end.checked_sub(start)?)?;
        (self.iterations <= 64 && start < end).then_some(())?;
        for i in start..end {
            let index = self.value(quote!(__ir::Op::Word(#i)));
            self.locals.insert(variable.clone(), index);
            self.indices.insert(variable.clone(), i);
            self.block(&walk.body, test)?;
        }
        self.indices.remove(variable);
        self.locals.remove(variable);
        Some(())
    }
}
