use super::{Body, Input, named, own};
use proc_macro2::TokenStream;
use quote::quote;
use std::collections::BTreeSet;
use syn::{
    Block, Expr, ExprMethodCall, FnArg, Ident, ImplItem, ImplItemFn, Pat, ReturnType, Stmt, Type,
    parse_quote, visit_mut::VisitMut,
};

#[derive(Default)]
pub(in crate::model) struct Fusion(Vec<Traversal>);

enum Traversal {
    Exclusive(Ident),
    Together(Ident),
    Ordered(Ident),
}

impl Fusion {
    pub fn plan(
        first: &mut ImplItemFn,
        methods: &mut std::iter::Peekable<impl Iterator<Item = ImplItem>>,
    ) -> Self {
        let mut steps = Vec::new();
        if let Some(mut trade) = Trade::read(first) {
            let mut active = trade.debits.clone();
            let mut statements = Vec::new();
            while let Some(ImplItem::Fn(next)) = methods.peek()
                && first.sig.inputs == next.sig.inputs
                && let Some(other) = Trade::read(next)
                && trade.compatible(&other)
            {
                let name = next.sig.ident.clone();
                let traversal = match trade.order {
                    Order::Exclusive => Traversal::Exclusive(name),
                    _ if active.is_disjoint(&other.debits) => Traversal::Together(name),
                    _ => {
                        active.clear();
                        Traversal::Ordered(name)
                    }
                };
                active.extend(other.debits.iter().cloned());
                trade.debits.extend(other.debits);
                trade.credits.extend(other.credits);
                steps.push(traversal);
                let block = &next.block;
                statements.push(quote!(#block));
                methods.next();
            }
            if !steps.is_empty() {
                let body = &first.block;
                first.block = parse_quote!({ #body #(#statements)* });
            }
        }
        Self(steps)
    }

    pub(super) fn lower(&self, body: &mut Body<'_>, block: &mut Block) {
        match self.0.as_slice() {
            [] => body.visit_block_mut(block),
            _ => {
                for statement in &mut block.stmts {
                    body.batch = None;
                    body.inputs
                        .retain(|input| !matches!(input, Input::Participants(_)));
                    body.visit_stmt_mut(statement);
                }
            }
        }
    }

    pub(super) fn describe(&self) -> impl Iterator<Item = String> {
        self.0.iter().map(|pass| match pass {
            Traversal::Exclusive(next) => format!("fused {next} with exclusive transactions"),
            Traversal::Together(next) => format!("fused {next} in one supplier traversal"),
            Traversal::Ordered(next) => format!("fused {next} in successive supplier traversals"),
        })
    }

    pub(super) fn passes(&self, block: &Block) -> Vec<TokenStream> {
        match self.0.as_slice() {
            [] => vec![quote!(#block)],
            steps => {
                let mut passes = Vec::new();
                let mut current = TokenStream::new();
                for (index, stmt) in block.stmts.iter().enumerate() {
                    if index > 0 && matches!(steps[index - 1], Traversal::Ordered(_)) {
                        passes.push(std::mem::take(&mut current));
                    }
                    current.extend(quote!(#stmt));
                }
                passes.push(current);
                passes
            }
        }
    }
}

#[derive(PartialEq)]
enum Order {
    Exclusive,
    Rotate,
    Ranked(Ident),
}

struct Trade {
    link: Option<Ident>,
    order: Order,
    debits: BTreeSet<Ident>,
    credits: BTreeSet<Ident>,
}

fn local(expr: &Expr) -> bool {
    match expr {
        Expr::Lit(_) => true,
        Expr::Field(_) => own(expr).is_some(),
        Expr::Paren(p) => local(&p.expr),
        Expr::Cast(c) => local(&c.expr),
        Expr::Unary(u) => matches!(u.op, syn::UnOp::Not(_)) && local(&u.expr),
        Expr::Binary(b) => {
            !crate::model::ir::assignment(&b.op) && local(&b.left) && local(&b.right)
        }
        _ => false,
    }
}

fn result(method: &ImplItemFn) -> Option<&ExprMethodCall> {
    let expr = match method.block.stmts.as_slice() {
        [Stmt::Expr(expr, _)] => expr,
        [Stmt::Local(binding), rest @ ..] if binding.attrs.is_empty() => {
            let init = binding.init.as_ref()?;
            init.diverge.is_none().then_some(())?;
            match rest {
                [] => (),
                [Stmt::Expr(Expr::Assign(store), _)]
                    if let Pat::Ident(name) = &binding.pat
                        && own(&store.left).is_some()
                        && matches!(&*store.right,Expr::Path(path) if path.path.is_ident(&name.ident)) =>
                    {}
                _ => None?,
            }
            &init.expr
        }
        _ => None?,
    };
    let Expr::MethodCall(call) = expr else { None? };
    named(&call.receiver, "self").then_some(call)
}

impl Trade {
    fn compatible(&self, other: &Self) -> bool {
        self.link == other.link
            && self.order == other.order
            && self.credits.is_disjoint(&other.debits)
            && other.credits.is_disjoint(&self.debits)
    }

    fn read(method: &ImplItemFn) -> Option<Self> {
        let sig = &method.sig;
        (method.attrs.iter().all(|a| a.path().is_ident("doc"))
            && sig.generics.params.is_empty()
            && sig.asyncness.is_none()
            && sig.constness.is_none()
            && sig.unsafety.is_none()
            && matches!(sig.output, ReturnType::Default))
        .then_some(())?;
        let mut args = sig.inputs.iter();
        let FnArg::Receiver(receiver) = args.next()? else {
            None?
        };
        (receiver.mutability.is_some() && receiver.reference.is_some()).then_some(())?;
        let population = match args.next() {
            Some(FnArg::Typed(input))
                if let Type::Reference(reference) = &*input.ty
                    && reference.mutability.is_some()
                    && matches!(&*reference.elem, Type::Slice(_))
                    && let Pat::Ident(name) = &*input.pat
                    && args.next().is_none() =>
            {
                Some(&name.ident)
            }
            None => None,
            _ => None?,
        };
        let call = result(method)?;
        let mut params = call.args.iter();
        let order = match call.method.to_string().as_str() {
            "transaction" => Order::Exclusive,
            "batch_transaction" => Order::Rotate,
            "batch_lots" if local(params.next()?) => Order::Rotate,
            "batch_transaction_by" => Order::Ranked(own(params.next()?)?.clone()),
            "batch_lots_by" if local(params.next()?) => Order::Ranked(own(params.next()?)?.clone()),
            _ => None?,
        };
        let Expr::Closure(action) = params.next()? else {
            None?
        };
        let Expr::Block(body) = &*action.body else {
            None?
        };
        (action.inputs.is_empty() && params.next().is_none()).then_some(())?;
        let mut link = None;
        let mut debits = BTreeSet::new();
        let mut credits = BTreeSet::new();
        let mut written = method
            .block
            .stmts
            .iter()
            .filter_map(|stmt| match stmt {
                Stmt::Expr(Expr::Assign(set), _) => own(&set.left).cloned(),
                _ => None,
            })
            .collect::<BTreeSet<_>>();
        let mut peer = |value: &Expr| {
            let Expr::Field(field) = value else { None? };
            let Expr::Index(index) = &*field.base else {
                None?
            };
            let Expr::Path(path) = &*index.expr else {
                None?
            };
            let Expr::MethodCall(row) = &*index.index else {
                None?
            };
            (path.path.is_ident(population?) && row.method == "row" && row.args.is_empty())
                .then_some(())?;
            let relation = own(&row.receiver)?;
            (link.get_or_insert_with(|| relation.clone()) == relation).then_some(())?;
            let syn::Member::Named(column) = &field.member else {
                None?
            };
            Some(column.clone())
        };
        for stmt in &body.block.stmts {
            match stmt {
                Stmt::Expr(Expr::Call(c), _)
                    if named(&c.func, "require") && c.args.len() == 1 && local(&c.args[0]) => {}
                Stmt::Expr(Expr::Call(c), _)
                    if named(&c.func, "reserve") && c.args.len() == 2 && local(&c.args[1]) =>
                {
                    if own(&c.args[0]).is_none() {
                        peer(&c.args[0])?;
                    }
                }
                Stmt::Expr(Expr::MethodCall(t), _)
                    if t.method == "transfer"
                        && t.args.len() == 2
                        && local(&t.args[1])
                        && let Expr::Reference(to) = &t.args[0]
                        && to.mutability.is_some() =>
                {
                    for (account, affected) in
                        [(&*t.receiver, &mut debits), (&*to.expr, &mut credits)]
                    {
                        match own(account) {
                            Some(name) => written.insert(name.clone()),
                            None => affected.insert(peer(account)?),
                        };
                    }
                }
                _ => None?,
            }
        }
        match (&link, &order) {
            (None, Order::Exclusive) if population.is_none() => (),
            (Some(key), _) if !written.contains(key) && !debits.is_empty() => (),
            _ => None?,
        }
        credits.is_disjoint(&debits).then_some(())?;
        (!matches!(&order,Order::Ranked(key) if written.contains(key))).then_some(())?;
        Some(Self {
            link,
            order,
            debits,
            credits,
        })
    }
}
