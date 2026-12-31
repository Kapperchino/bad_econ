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

#[derive(Default)]
struct Workflow {
    loops: usize,
    calls: usize,
}

impl Workflow {
    fn block(&mut self, block: &mut Block) -> Option<()> {
        let mut previous = false;
        let last = block.stmts.len().saturating_sub(1);
        for (i, stmt) in block.stmts.iter_mut().enumerate() {
            let delegated = Delegate::present(stmt);
            match stmt {
                Stmt::Local(local)
                    if local
                        .init
                        .as_ref()
                        .is_some_and(|init| super::Reads::accepts(&init.expr)) => {}
                Stmt::Expr(Expr::If(condition), _)
                    if condition.else_branch.is_none()
                        && super::Reads::accepts(&condition.cond) =>
                {
                    self.block(&mut condition.then_branch)?;
                }
                Stmt::Expr(Expr::ForLoop(walk), _)
                    if matches!(&*walk.expr, Expr::Range(_))
                        && super::Reads::accepts(&walk.expr) =>
                {
                    self.loops += 1;
                    self.block(&mut walk.body)?;
                }
                Stmt::Expr(Expr::While(walk), _) if super::Reads::accepts(&walk.cond) => {
                    self.loops += 1;
                    self.block(&mut walk.body)?;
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
        Some(())
    }
}

pub(in crate::model) fn infer_workflow(block: &mut Block) {
    if let [prefix @ .., last] = block.stmts.as_mut_slice()
        && matches!(last, Stmt::Expr(Expr::ForLoop(_) | Expr::If(_) | Expr::While(_), _))
        && prefix.iter().all(|stmt| matches!(stmt, Stmt::Local(value) if value.init.as_ref().is_some_and(|init| super::Reads::accepts(&init.expr)) && !Delegate::present(stmt))) {
        let mut candidate: Block = parse_quote!({ #last });
        let mut workflow = Workflow::default();
        if workflow.block(&mut candidate).is_some() && workflow.loops > 0 && workflow.calls > 0 {
            *last = parse_quote!(query(|| #candidate););
        }
    }
}
