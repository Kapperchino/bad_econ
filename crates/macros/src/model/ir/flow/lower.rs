use super::super::{Arm, Effect, Helper, Scalar, Scope, assignment};
use super::{
    control::{self, Cycle, Repeat},
    graph::{End, Graph, Id, Kind, Operation},
    locals::{Binder, Fixed, State},
    memory::{Access, Place},
    types::{Data, Series, Storage, Types},
};
use bad_econ_ir::Unsigned;
use std::collections::BTreeSet;
use syn::{BinOp, Block, Expr, FnArg, Pat, Signature, Stmt, Type, UnOp};

pub(super) struct Lower<'a> {
    pub graph: Graph,
    pub state: State,
    pub unit: Id,
    pub cycles: Vec<Cycle>,
    types: &'a Types,
}

impl<'a> Lower<'a> {
    pub fn new(types: &'a Types) -> Self {
        let mut graph = Graph::new();
        let state = State::default();
        let unit = graph.emit(
            state.site,
            Kind::Operation(Operation::Literal),
            Data::Unit,
            Vec::new(),
        );
        Self {
            graph,
            state,
            unit,
            cycles: Vec::new(),
            types,
        }
    }

    pub fn function(mut self, sig: &Signature, body: &Block, owner: Option<&Type>) -> Graph {
        for arg in &sig.inputs {
            match arg {
                FnArg::Receiver(r) => {
                    let owner = owner.map_or(Data::Unresolved, |ty| self.types.resolve(ty));
                    let ty = match r.reference {
                        Some(_) => Data::Reference(Box::new(owner)),
                        None => owner,
                    };
                    let arg = self.emit(Kind::Argument, ty, vec![]);
                    self.graph.defs[arg.0].place =
                        Some(Place::root("self".into(), self.graph.ty(arg)));
                    self.state
                        .introduce(syn::Ident::new("self", r.self_token.span), arg, None);
                }
                FnArg::Typed(arg) => {
                    let input = self.emit(Kind::Argument, self.types.resolve(&arg.ty), vec![]);
                    self.bind(&arg.pat, input);
                }
            }
        }
        let output = self.block(body);
        self.complete(output);
        self.graph
    }

    pub fn unused(mut self, body: &Block, candidates: &BTreeSet<usize>) -> BTreeSet<usize> {
        for (slot, stmt) in body.stmts.iter().enumerate() {
            let start = self.graph.defs.len();
            if self.open() {
                self.statement(stmt);
            } else {
                self.graph.pinned.extend(self.state.visible());
            }
            match stmt {
                Stmt::Local(local)
                    if candidates.contains(&slot)
                        && self.open()
                        && let Pat::Ident(binding) = &local.pat
                        && let Some(id) = self.state.value(&binding.ident) =>
                {
                    self.graph.bindings.insert(slot, id);
                }
                _ => self
                    .graph
                    .pinned
                    .extend((start..self.graph.defs.len()).map(Id)),
            }
        }
        self.graph.unused(candidates)
    }

    pub fn open(&self) -> bool {
        self.graph.open(self.state.site)
    }

    pub fn close(&mut self, end: End) {
        if self.open() {
            self.graph.close(self.state.site, end);
        }
    }

    fn complete(&mut self, value: Id) {
        if self.open() && self.graph.ty(value).contains_storage() {
            self.graph.memory.escaping.insert(value);
        }
        self.close(End::Return(value));
    }

    fn emit(&mut self, kind: Kind, ty: Data, inputs: Vec<Id>) -> Id {
        match self.open() {
            true => self.graph.emit(self.state.site, kind, ty, inputs),
            false => self.unit,
        }
    }

    pub fn op(&mut self, op: Operation, ty: Data, inputs: Vec<Id>) -> Id {
        self.emit(Kind::Operation(op), ty, inputs)
    }

    pub fn bind(&mut self, pat: &Pat, value: Id) {
        if self.open() {
            Binder {
                graph: &mut self.graph,
                state: &mut self.state,
                types: self.types,
            }
            .bind(pat, value);
        }
    }

    pub fn refine(&mut self, test: &Expr, arm: Arm) {
        let mut scope = Scope::default();
        for (name, key) in &self.state.names {
            let ty = self.graph.ty(self.state.versions[key]);
            scope.define(name.clone(), ty.scalar(), ty.series().map(|s| s.length));
        }
        let refined = scope.arm(test, arm);
        for (name, key) in &self.state.names {
            let value = self.state.versions[key];
            let scalar = refined.get(name);
            if scalar != Scalar::Unknown && self.graph.ty(value).scalar() != scalar {
                let id = self.graph.emit(
                    self.state.site,
                    Kind::Operation(Operation::Refine),
                    Data::Scalar(scalar),
                    vec![value],
                );
                self.graph.names.insert(id, name.to_string());
                self.state.versions.insert(*key, id);
            }
        }
    }

    pub fn opaque(&mut self, reason: &str) -> Id {
        let inputs = self.state.visible().collect::<Vec<_>>();
        self.graph.memory.boundary(reason.to_string(), &inputs);
        self.graph.pinned.extend(&inputs);
        self.op(Operation::Opaque, Data::Unresolved, inputs)
    }

    pub fn block(&mut self, block: &Block) -> Id {
        let outer = self.state.clone();
        let mut result = self.unit;
        for stmt in &block.stmts {
            if self.open() {
                result = self.statement(stmt);
            } else {
                self.graph.pinned.extend(self.state.visible());
            }
        }
        self.state.leave(outer);
        result
    }

    fn statement(&mut self, stmt: &Stmt) -> Id {
        match stmt {
            Stmt::Local(local) => {
                let init = match &local.init {
                    Some(init) if init.diverge.is_none() => self.expr(&init.expr),
                    Some(_) => self.opaque("let-else"),
                    None => self.op(Operation::Literal, Data::Unresolved, vec![]),
                };
                self.bind(&local.pat, init);
                self.unit
            }
            Stmt::Expr(expr, semi) => {
                let value = self.expr(expr);
                if semi.is_none() { value } else { self.unit }
            }
            Stmt::Macro(_) => self.opaque("statement macro"),
            Stmt::Item(_) => self.opaque("local item"),
        }
    }

    fn projected(
        &mut self,
        kind: Operation,
        ty: Data,
        inputs: Vec<Id>,
        place: Option<Place>,
    ) -> Id {
        let id = self.op(kind, ty, inputs);
        if id != self.unit {
            self.graph.defs[id.0].place = place;
        }
        id
    }

    fn access(&mut self, id: Id, access: Access) {
        match self.graph.place(id) {
            Some(place) => self.graph.memory.note(place, access),
            None if access == Access::Write => {
                self.graph.memory.boundary("indirect store".into(), &[id])
            }
            None => (),
        }
    }

    fn address(&mut self, expr: &Expr) -> Id {
        match expr {
            Expr::Path(p)
                if let Some(name) = p.path.get_ident()
                    && let Some(value) = self.state.value(name) =>
            {
                self.projected(
                    Operation::Load,
                    self.graph.ty(value).clone(),
                    vec![value],
                    self.graph.place(value),
                )
            }
            Expr::Path(p) => self.op(Operation::Load, self.types.called(&p.path), vec![]),
            Expr::Paren(p) => self.address(&p.expr),
            Expr::Group(g) => self.address(&g.expr),
            Expr::Field(field) => {
                let base = self.address(&field.base);
                let ty = self.types.field(self.graph.ty(base), &field.member);
                let member = &field.member;
                let place = self
                    .graph
                    .place(base)
                    .map(|p| p.field(quote::quote!(#member).to_string()));
                self.projected(Operation::Project, ty, vec![base], place)
            }
            Expr::Index(index) => {
                let base = self.address(&index.expr);
                let key = self.expr(&index.index);
                let source = self.graph.ty(base).series();
                let safe = source
                    .zip(self.graph.ty(key).integer())
                    .is_some_and(|(s, n)| n.upper() < s.length.lower());
                let ty = source.map_or(Data::Unresolved, |s| *s.item.clone());
                if !safe {
                    self.graph.memory.effects.insert("fault");
                }
                let place = self
                    .graph
                    .place(base)
                    .map(|p| p.index(key, self.graph.ty(key)));
                self.projected(Operation::Index, ty, vec![base, key], place)
            }
            Expr::Unary(u) if matches!(u.op, UnOp::Deref(_)) => {
                let base = self.address(&u.expr);
                let ty = match self.graph.ty(base) {
                    Data::Reference(inner) => *inner.clone(),
                    _ => Data::Unresolved,
                };
                self.projected(Operation::Project, ty, vec![base], self.graph.place(base))
            }
            _ => self.expr(expr),
        }
    }

    fn store(&mut self, target: &Expr, source: &Expr, update: Option<&BinOp>) -> Id {
        let rhs = self.expr(source);
        match target {
            Expr::Path(p)
                if let Some(name) = p.path.get_ident()
                    && let Some(key) = self.state.names.get(name).copied() =>
            {
                let old = self.state.versions[&key];
                let value = update.map_or(rhs, |op| self.binary(op, old, rhs));
                let version = self.emit(Kind::Update, self.graph.ty(value).clone(), vec![value]);
                self.state.versions.insert(key, version);
            }
            _ => {
                let address = self.address(target);
                let value = match update {
                    Some(op) => {
                        self.access(address, Access::Read);
                        self.binary(op, address, rhs)
                    }
                    None => rhs,
                };
                self.access(address, Access::Write);
                if self.graph.ty(value).contains_storage() {
                    self.graph.memory.escaping.insert(value);
                }
                self.op(Operation::Store, Data::Unit, vec![address, value]);
            }
        }
        self.unit
    }

    fn binary(&mut self, op: &BinOp, a: Id, b: Id) -> Id {
        if matches!(
            op,
            BinOp::Div(_) | BinOp::Rem(_) | BinOp::DivAssign(_) | BinOp::RemAssign(_)
        ) && !self.graph.ty(b).integer().is_some_and(Unsigned::nonzero)
        {
            self.graph.memory.effects.insert("fault");
        }
        let left = self.graph.ty(a);
        let right = self.graph.ty(b);
        let ty = match Scalar::binary(op, left.as_operand(right), right.as_operand(left)) {
            Scalar::Unknown
                if left == right
                    && matches!(left, Data::Primitive(_) | Data::Scalar(Scalar::Signed)) =>
            {
                left.clone()
            }
            Scalar::Unknown => Data::Unresolved,
            ty => Data::Scalar(ty),
        };
        self.op(Operation::Binary, ty, vec![a, b])
    }

    pub fn element(&mut self, items: Id) -> Id {
        let ty = self
            .graph
            .ty(items)
            .series()
            .map_or(Data::Unresolved, |s| *s.item.clone());
        let place = self
            .graph
            .place(items)
            .map(|p| p.index(items, &Data::Unresolved));
        self.projected(Operation::Iterate, ty, vec![items], place)
    }

    fn closure(&mut self, c: &syn::ExprClosure, source: Option<Id>) -> Id {
        let entry = self.graph.label();
        let next = self.graph.label();
        self.close(End::Closure { entry, next });
        let mut outer = self.state.clone();
        outer.site = next;
        self.state.site = entry;
        let cycles = std::mem::take(&mut self.cycles);
        let start = self.graph.defs.len();
        for pat in &c.inputs {
            let param = match source {
                Some(items) if c.inputs.len() == 1 => self.element(items),
                _ => self.emit(Kind::Argument, Data::Unresolved, vec![]),
            };
            self.bind(pat, param);
        }
        let body = self.expr(&c.body);
        let output = self.graph.ty(body).clone();
        self.complete(body);
        self.state = outer;
        self.cycles = cycles;
        let captured = self.graph.defs[start..]
            .iter()
            .flat_map(|d| d.inputs.iter().copied())
            .filter(|id| id.0 < start && *id != self.unit)
            .collect::<BTreeSet<_>>();
        let inputs = captured
            .into_iter()
            .map(|id| self.emit(Kind::Capture, self.graph.ty(id).clone(), vec![id]))
            .collect();
        self.op(Operation::Closure, Data::Closure(Box::new(output)), inputs)
    }

    fn resolved(&mut self, name: &syn::Ident, helper: &Helper, inputs: &[Id]) -> Data {
        self.graph.memory.calls.insert(name.to_string());
        self.graph.memory.resolved.insert(name.to_string());
        self.graph.memory.effects.insert("call");
        if helper.effect == Effect::Checked {
            self.graph.memory.effects.insert("fault");
        }
        for column in &helper.columns {
            if let Some(base) = self.graph.place(inputs[0]) {
                self.graph
                    .memory
                    .note(base.field(column.to_string()), Access::Read);
            }
        }
        match helper.specialize(inputs[1..].iter().map(|id| self.graph.ty(*id).scalar())) {
            Scalar::Unknown => self.types.resolve(&helper.result),
            ty => Data::Scalar(ty),
        }
    }

    fn method(&mut self, call: &syn::ExprMethodCall) -> Id {
        let receiver = self.expr(&call.receiver);
        let mut inputs = vec![receiver];
        for (index, arg) in call.args.iter().enumerate() {
            let value = match arg {
                Expr::Closure(c)
                    if index == 2
                        && matches!(
                            call.method.to_string().as_str(),
                            "join_by"
                                | "full_join_by"
                                | "left_join_by"
                                | "semi_join_by"
                                | "anti_join_by"
                        ) =>
                {
                    self.closure(c, Some(inputs[1]))
                }
                Expr::Closure(c) => self.closure(c, Some(receiver)),
                _ => self.expr(arg),
            };
            inputs.push(value);
        }
        let args = inputs[1..]
            .iter()
            .map(|id| match self.graph.ty(*id) {
                Data::Closure(output) => *output.clone(),
                ty => ty.clone(),
            })
            .collect::<Vec<_>>();
        if let Some(helper) = self.types.helper(self.graph.ty(receiver), call) {
            let ty = self.resolved(&call.method, helper, &inputs);
            self.op(Operation::Call, ty, inputs)
        } else {
            self.builtin(call, receiver, inputs, &args)
        }
    }

    fn builtin(
        &mut self,
        call: &syn::ExprMethodCall,
        receiver: Id,
        inputs: Vec<Id>,
        args: &[Data],
    ) -> Id {
        let ty = self.types.method(self.graph.ty(receiver), call, args);
        self.graph.memory.call(&call.method, &inputs);
        match call.method.to_string().as_str() {
            "consume" | "produce" | "transfer" | "claim" | "set" | "insert" | "remove" | "push"
            | "post" => self.access(receiver, Access::Write),
            "next"
                if let Expr::Path(p) = &*call.receiver
                    && let Some(key) = p
                        .path
                        .get_ident()
                        .and_then(|name| self.state.names.get(name))
                        .copied()
                    && let Some(series) = self.graph.ty(receiver).series() =>
            {
                let mut cursor = series.clone();
                cursor.storage = Storage::Cursor;
                cursor.length = Unsigned::full(cursor.length.width())
                    .intersect(
                        cursor.length.lower().saturating_sub(1),
                        cursor.length.upper().saturating_sub(1),
                    )
                    .expect("advancing a cursor preserves the length interval");
                let id = self.emit(Kind::Update, Data::Collection(cursor), vec![receiver]);
                self.state.versions.insert(key, id);
            }
            _ => (),
        }
        let place = match ty.series() {
            Some(series) if matches!(series.storage, Storage::Iterator | Storage::Cursor) => {
                self.graph.place(receiver)
            }
            _ => None,
        };
        self.projected(Operation::Call, ty, inputs, place)
    }

    fn call(&mut self, call: &syn::ExprCall) -> Id {
        let callee = self.expr(&call.func);
        let mut inputs = vec![callee];
        inputs.extend(call.args.iter().map(|arg| self.expr(arg)));
        let ty = match &*call.func {
            Expr::Path(p)
                if let Some(helper) = self.types.function(p, call.args.len())
                    && let Some(segment) = p.path.segments.last()
                    && self.state.value(&segment.ident).is_none() =>
            {
                self.resolved(&segment.ident, helper, &inputs)
            }
            Expr::Path(p) if let Some(segment) = p.path.segments.last() => {
                self.graph.memory.call(&segment.ident, &inputs[1..]);
                self.types.called(&p.path)
            }
            _ => {
                self.graph.memory.boundary("indirect call".into(), &inputs);
                Data::Unresolved
            }
        };
        self.op(Operation::Call, ty, inputs)
    }

    pub fn expr(&mut self, expr: &Expr) -> Id {
        match expr {
            _ if !self.open() => self.unit,
            Expr::Lit(lit) => self.op(Operation::Literal, Data::literal(&lit.lit), vec![]),
            Expr::Paren(p) => self.expr(&p.expr),
            Expr::Group(g) => self.expr(&g.expr),
            Expr::Block(b) if b.label.is_none() => self.block(&b.block),
            Expr::Const(c) => {
                let inputs = Fixed::inputs(&self.state, &c.block);
                let ty = match c.block.stmts.as_slice() {
                    [Stmt::Expr(Expr::Lit(l), None)] => Data::literal(&l.lit),
                    [Stmt::Expr(Expr::Cast(cast), None)] => self.types.resolve(&cast.ty),
                    [Stmt::Expr(Expr::Path(_), None)] if inputs.len() == 1 => {
                        self.graph.ty(inputs[0]).clone()
                    }
                    _ => Data::Unresolved,
                };
                self.graph.memory.effects.insert("fixed");
                self.op(Operation::Fixed, ty, inputs)
            }
            Expr::Path(_) => self.address(expr),
            Expr::Index(_)
            | Expr::Field(_)
            | Expr::Unary(syn::ExprUnary {
                op: UnOp::Deref(_), ..
            }) => {
                let value = self.address(expr);
                self.access(value, Access::Read);
                value
            }
            Expr::Reference(r) => {
                let base = self.address(&r.expr);
                let access = match r.mutability {
                    Some(_) => Access::Write,
                    None => Access::Read,
                };
                self.access(base, access);
                self.projected(
                    Operation::Borrow,
                    Data::Reference(Box::new(self.graph.ty(base).clone())),
                    vec![base],
                    self.graph.place(base),
                )
            }
            Expr::Cast(c) => {
                let input = self.expr(&c.expr);
                let target = self.types.resolve(&c.ty);
                let ty = match self.graph.ty(input).as_operand(&target).cast(&c.ty) {
                    Scalar::Unknown => target,
                    ty => Data::Scalar(ty),
                };
                self.op(Operation::Cast, ty, vec![input])
            }
            Expr::Unary(u) => {
                let input = self.expr(&u.expr);
                self.op(
                    Operation::Unary,
                    self.graph.ty(input).widened(),
                    vec![input],
                )
            }
            Expr::Assign(a) => self.store(&a.left, &a.right, None),
            Expr::Binary(b) if assignment(&b.op) => self.store(&b.left, &b.right, Some(&b.op)),
            Expr::Binary(b) if matches!(b.op, BinOp::And(_) | BinOp::Or(_)) => {
                control::short(self, b)
            }
            Expr::Binary(b) => {
                let a = self.expr(&b.left);
                let rhs = self.expr(&b.right);
                self.binary(&b.op, a, rhs)
            }
            Expr::If(b) => control::branch(self, b),
            Expr::Match(m) => control::selection(self, m),
            Expr::Let(pattern) => {
                let source = self.expr(&pattern.expr);
                self.op(Operation::Test, Data::Scalar(Scalar::Bool), vec![source])
            }
            Expr::While(w) => {
                control::repeat(self, w.label.as_ref(), Repeat::While(&w.cond), &w.body)
            }
            Expr::Loop(l) => control::repeat(self, l.label.as_ref(), Repeat::Forever, &l.body),
            Expr::ForLoop(f) => {
                let items = self.expr(&f.expr);
                control::repeat(self, f.label.as_ref(), Repeat::For(&f.pat, items), &f.body)
            }
            Expr::Return(r) => {
                let value = r.expr.as_deref().map_or(self.unit, |e| self.expr(e));
                self.complete(value);
                self.unit
            }
            Expr::Break(b) => {
                let value = b.expr.as_deref().map_or(self.unit, |e| self.expr(e));
                control::transfer(self, b.label.as_ref(), Some(value))
            }
            Expr::Continue(c) => control::transfer(self, c.label.as_ref(), None),
            Expr::Closure(c) => self.closure(c, None),
            Expr::MethodCall(call) => self.method(call),
            Expr::Call(call) => self.call(call),
            Expr::Tuple(t) => {
                let inputs = t.elems.iter().map(|e| self.expr(e)).collect::<Vec<_>>();
                let ty =
                    Data::Product(inputs.iter().map(|id| self.graph.ty(*id).clone()).collect());
                self.op(Operation::Aggregate, ty, inputs)
            }
            Expr::Struct(s) => {
                let inputs = s
                    .fields
                    .iter()
                    .map(|f| &f.expr)
                    .chain(s.rest.as_deref())
                    .map(|e| self.expr(e))
                    .collect();
                let ty = self.types.named(crate::columns::path_name(&s.path));
                self.op(Operation::Aggregate, ty, inputs)
            }
            Expr::Array(a) => {
                let inputs = a.elems.iter().map(|e| self.expr(e)).collect::<Vec<_>>();
                let item = inputs
                    .iter()
                    .map(|id| self.graph.ty(*id).clone())
                    .reduce(|a, b| a.join(&b))
                    .unwrap_or(Data::Unresolved);
                let series = Series::new(item, Storage::Array, Some(inputs.len() as u64));
                self.op(Operation::Aggregate, Data::Collection(series), inputs)
            }
            Expr::Repeat(r) => {
                let item = self.expr(&r.expr);
                let len = self.expr(&r.len);
                let cap = self.graph.ty(len).integer().and_then(Unsigned::constant);
                let series = Series::new(self.graph.ty(item).clone(), Storage::Array, cap);
                self.op(
                    Operation::Aggregate,
                    Data::Collection(series),
                    vec![item, len],
                )
            }
            Expr::Range(r) => {
                let start = r.start.as_deref().map_or(self.unit, |e| self.expr(e));
                let end = r.end.as_deref().map_or(self.unit, |e| self.expr(e));
                let series = Series::range(self.graph.ty(start), self.graph.ty(end), &r.limits);
                self.op(Operation::Range, Data::Collection(series), vec![start, end])
            }
            Expr::Macro(_) => self.opaque("expression macro"),
            _ => self.opaque("unsupported expression"),
        }
    }
}
