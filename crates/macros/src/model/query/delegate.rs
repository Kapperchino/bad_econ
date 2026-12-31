use super::{Input, Plan};
use std::collections::BTreeSet;
use syn::{
    Block, Error, Expr, ExprCall, Result, Stmt, parse_quote,
    visit::{self, Visit},
    visit_mut::{self, VisitMut},
};

fn delegates(call: &ExprCall) -> bool {
    matches!(&*call.func, Expr::Path(path) if path.path.is_ident("query"))
}

#[derive(Default)]
struct Detection {
    found: bool,
}

impl<'ast> Visit<'ast> for Detection {
    fn visit_block(&mut self, _: &'ast Block) {}

    fn visit_expr_call(&mut self, call: &'ast ExprCall) {
        self.found |= delegates(call);
        visit::visit_expr_call(self, call);
    }
}

pub(super) struct Delegate<'a> {
    plan: Plan,
    inputs: &'a mut BTreeSet<Input>,
    error: Option<Error>,
}

impl Delegate<'_> {
    pub fn present(stmt: &Stmt) -> bool {
        let mut detection = Detection::default();
        detection.visit_stmt(stmt);
        detection.found
    }

    pub fn apply(stmt: &mut Stmt, plan: Plan, inputs: &mut BTreeSet<Input>) -> Result<()> {
        let mut delegate = Delegate {
            plan,
            inputs,
            error: None,
        };
        delegate.visit_stmt_mut(stmt);
        match delegate.error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn expand(&mut self, call: &ExprCall) -> Result<Expr> {
        let mut helper = match call.args.len() {
            1 => Ok(call.args[0].clone()),
            _ => Err(Error::new_spanned(call, "query takes one calculation")),
        }?;
        let args = match &mut helper {
            Expr::Call(call) => {
                let Expr::Path(path) = &mut *call.func else {
                    Err(Error::new_spanned(call, "call a named calculation"))?
                };
                let name = &mut path.path.segments.last_mut().expect("function").ident;
                *name = quote::format_ident!("query_with_{name}");
                Ok(&mut call.args)
            }
            Expr::MethodCall(call) => {
                call.method = quote::format_ident!("query_with_{}", call.method);
                Ok(&mut call.args)
            }
            other => Err(Error::new_spanned(other, "call a calculation inside query")),
        }?;
        let plan = match &*call.func {
            Expr::Path(path) if path.path.is_ident("query_one") => Plan::Serial,
            _ => self.plan,
        };
        let group: Expr = match plan {
            Plan::Serial => parse_quote!(::bad_econ_core::system::Group::alone()),
            Plan::Cooperative | Plan::Inherited => {
                self.inputs.insert(Input::QueryGroup);
                parse_quote!(__query_group.clone())
            }
        };
        self.inputs.insert(Input::QueryFaults);
        args.push(parse_quote!(::bad_econ_core::model::query::Context::new(#group, __query_faults.clone())));
        Ok(helper)
    }
}

impl VisitMut for Delegate<'_> {
    fn visit_block_mut(&mut self, _: &mut Block) {}

    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        visit_mut::visit_expr_mut(self, expr);
        if let Expr::Call(call) = expr
            && matches!(&*call.func, Expr::Path(p) if p.path.is_ident("__forward"))
            && let [target, value] = call.args.iter().collect::<Vec<_>>().as_slice()
        {
            self.inputs.insert(Input::QueryGroup);
            *expr = parse_quote!({
                ::bad_econ_core::model::query::enter(__query_group.clone(), comptime!(::std::any::Any::type_id(&#target)));
                let __forwarded = #value;
                ::bad_econ_core::model::query::leave();
                __forwarded
            });
        } else if let Expr::Call(call) = expr
            && (delegates(call)
                || matches!(&*call.func, Expr::Path(path) if path.path.is_ident("query_one")))
        {
            match self.expand(call) {
                Ok(value) => *expr = value,
                Err(error) => self.error = Some(error),
            }
        }
    }
}

pub(super) fn receiver(ty: &syn::Path) -> Option<syn::Path> {
    let mut path = ty.clone();
    for part in &mut path.segments {
        match &part.arguments {
            syn::PathArguments::AngleBracketed(args)
                if args
                    .args
                    .iter()
                    .all(|arg| matches!(arg, syn::GenericArgument::Lifetime(_))) =>
            {
                part.arguments = syn::PathArguments::None
            }
            syn::PathArguments::None => (),
            _ => None?,
        }
    }
    Some(path)
}

fn binding(local: &syn::Local) -> Option<(&syn::Ident, syn::Path)> {
    let syn::Pat::Type(pattern) = &local.pat else {
        None?
    };
    let syn::Pat::Ident(id) = &*pattern.pat else {
        None?
    };
    let syn::Type::Path(ty) = &*pattern.ty else {
        None?
    };
    let name = &ty.path.segments.last()?.ident;
    (id.mutability.is_none() && name.to_string().starts_with(char::is_uppercase)).then_some(())?;
    Some((&id.ident, receiver(&ty.path)?))
}

fn method(local: &syn::Local, call: &syn::ExprMethodCall) -> Option<syn::Path> {
    let (id, ty) = binding(local)?;
    let name = &call.method;
    (call.turbofish.is_none() && matches!(&*call.receiver, Expr::Path(p) if p.path.is_ident(id)))
        .then(|| parse_quote!(#ty::#name))
}

pub(super) fn forward(block: &mut Block) {
    if let [.., Stmt::Local(local), Stmt::Expr(expr, None)] = block.stmts.as_mut_slice()
        && let Expr::MethodCall(call) = expr
        && let Some(target) = method(local, call)
    {
        *expr = parse_quote!(__forward(#target,#call));
    }
}

#[derive(Default)]
struct Workflow {
    posts: BTreeSet<syn::Ident>,
    locals: std::collections::BTreeMap<syn::Ident, syn::Path>,
    targets: Vec<syn::Path>,
    depth: usize,
    loops: usize,
    calls: usize,
}

impl Workflow {
    fn target(&self, statement: &Stmt) -> Option<syn::Path> {
        let call = match statement {
            Stmt::Expr(Expr::Assign(set), _) => &*set.right,
            Stmt::Expr(expr, _) => expr,
            Stmt::Local(local) => &*local.init.as_ref()?.expr,
            _ => None?,
        };
        let Expr::MethodCall(method) = call else {
            None?
        };
        let Expr::Path(receiver) = &*method.receiver else {
            None?
        };
        let ty = self.locals.get(receiver.path.get_ident()?)?;
        let name = &method.method;
        (method.turbofish.is_none() && method.args.iter().all(super::Reads::accepts))
            .then(|| parse_quote!(#ty::#name))
    }

    fn block(&mut self, block: &mut Block) -> Option<()> {
        let outer = self.locals.clone();
        let mut previous = false;
        let last = block.stmts.len().saturating_sub(1);
        for (i, stmt) in block.stmts.iter_mut().enumerate() {
            let target = self.target(stmt);
            let inferred = target.is_some();
            self.targets.extend(target);
            let delegated = inferred || Delegate::present(stmt);
            match stmt {
                Stmt::Local(local)
                    if local
                        .init
                        .as_ref()
                        .is_some_and(|init| super::Reads::accepts(&init.expr)) =>
                {
                    match &local.pat {
                        syn::Pat::Type(_) if let Some((id, ty)) = binding(local) => {
                            self.locals.insert(id.clone(), ty);
                        }
                        syn::Pat::Ident(id) => {
                            self.locals.remove(&id.ident);
                        }
                        _ => (),
                    }
                }
                Stmt::Expr(Expr::MethodCall(_), _) if inferred => (),
                Stmt::Expr(Expr::If(condition), _)
                    if condition.else_branch.is_none()
                        && super::Reads::accepts(&condition.cond) =>
                {
                    let settlement = i == last
                        && self.depth == 0
                        && self.loops > 0
                        && self.calls > 0
                        && matches!(condition.then_branch.stmts.first(), Some(Stmt::Local(local)) if matches!(&local.init, Some(init) if matches!(&*init.expr, Expr::MethodCall(call) if call.method == "edit")));
                    match settlement {
                        true => {
                            let body = &condition.then_branch;
                            condition.then_branch = parse_quote!({ once(|| #body); });
                        }
                        false => self.block(&mut condition.then_branch)?,
                    }
                }
                Stmt::Expr(Expr::ForLoop(walk), _)
                    if matches!(&*walk.expr, Expr::Range(_))
                        && super::Reads::accepts(&walk.expr) =>
                {
                    self.loops += 1;
                    self.depth += 1;
                    self.block(&mut walk.body)?;
                    self.depth -= 1;
                }
                Stmt::Expr(Expr::While(walk), _) if super::Reads::accepts(&walk.cond) => {
                    self.loops += 1;
                    self.depth += 1;
                    self.block(&mut walk.body)?;
                    self.depth -= 1;
                }
                Stmt::Expr(Expr::Call(call), _)
                    if delegates(call)
                        || matches!(&*call.func,Expr::Path(path) if path.path.is_ident("once") || path.path.is_ident("commit")) =>
                    {}
                Stmt::Expr(Expr::Assign(set), _)
                    if matches!(&*set.left, Expr::Path(_)) && super::Reads::accepts(&set.right) => {
                }
                Stmt::Expr(Expr::Binary(change), _)
                    if super::assignment(&change.op)
                        && matches!(&*change.left, Expr::Path(_))
                        && super::Reads::accepts(&change.right) => {}
                Stmt::Expr(Expr::MethodCall(action), _)
                    if action.method == "post"
                        && matches!(&*action.receiver, Expr::Path(p) if p.path.get_ident().is_some_and(|name| self.posts.contains(name)))
                        && action.args.iter().all(super::Reads::accepts) =>
                {
                    *stmt = parse_quote!(once(|| { #action; }););
                }
                Stmt::Expr(Expr::MethodCall(action), _)
                    if i == last
                        && previous
                        && matches!(&*action.receiver, Expr::Call(_))
                        && action.args.iter().all(super::Reads::accepts) =>
                {
                    *stmt = parse_quote!(commit(|| { #action; }););
                }
                _ => None?,
            }
            self.calls += usize::from(delegated);
            previous = delegated;
        }
        self.locals = outer;
        Some(())
    }
}

fn uniform(stmt: &Stmt) -> bool {
    matches!(stmt, Stmt::Local(local) if local.init.as_ref().is_some_and(|init| super::Reads::accepts(&init.expr)))
        && !Delegate::present(stmt)
}

fn post(input: &syn::FnArg) -> Option<syn::Ident> {
    match input {
        syn::FnArg::Typed(arg)
            if crate::columns::type_name(&arg.ty) == "Post"
                && let syn::Pat::Ident(name) = &*arg.pat =>
        {
            Some(name.ident.clone())
        }
        _ => None,
    }
}

pub(in crate::model) fn infer_workflow(item: &mut syn::ItemFn) {
    let block = &mut item.block;
    match block.stmts.as_mut_slice() {
        [
            prefix @ ..,
            Stmt::Local(local),
            Stmt::Expr(Expr::If(branch), _),
        ] if prefix.iter().all(uniform)
            && local
                .init
                .as_ref()
                .is_some_and(|init| super::Reads::accepts(&init.expr))
            && branch.else_branch.is_none()
            && super::Reads::accepts(&branch.cond)
            && let [Stmt::Expr(Expr::MethodCall(call), _)] =
                branch.then_branch.stmts.as_slice()
            && call.args.iter().all(super::Reads::accepts)
            && let Some(target) = method(local, call) =>
        {
            item.attrs.push(parse_quote!(#[model_delegate(#target)]));
        }
        [prefix @ .., Stmt::Local(local), Stmt::Local(value), last]
            if prefix.iter().all(uniform)
                && local
                    .init
                    .as_ref()
                    .is_some_and(|init| super::Reads::accepts(&init.expr))
                && matches!(last, Stmt::Expr(Expr::Assign(_), _))
                && let Some(init) = &value.init
                && let Expr::MethodCall(call) = &*init.expr
                && let Some(target) = method(local, call) =>
        {
            item.attrs.push(parse_quote!(#[model_delegate(#target)]));
            *last = parse_quote!(if __query_group.leader() { #last });
        }
        [prefix @ .., last]
            if matches!(
                last,
                Stmt::Expr(Expr::ForLoop(_) | Expr::If(_) | Expr::While(_), _)
            ) && prefix.iter().all(uniform) =>
        {
            let mut candidate: Block = parse_quote!({ #last });
            let posts = item.sig.inputs.iter().filter_map(post).collect();
            let mut workflow = Workflow {
                posts,
                ..Workflow::default()
            };
            if workflow.block(&mut candidate).is_some() && workflow.loops > 0 && workflow.calls > 0
            {
                let targets = workflow.targets;
                if targets.len() == workflow.calls {
                    item.attrs
                        .push(parse_quote!(#[model_delegate(#(#targets),*)]));
                }
                if targets.is_empty() || targets.len() == workflow.calls {
                    *last = parse_quote!(query(|| #candidate););
                }
            }
        }
        _ => (),
    }
}
