use super::{Execution, Query, Reads};
use std::collections::BTreeSet;
use syn::{
    Block, Expr, ExprCall, Ident, Stmt,
    visit::{self, Visit},
};

#[derive(Clone, Copy)]
pub(in crate::model) enum Plan {
    Cooperative,
    Inherited,
    Serial,
}

#[derive(Default)]
struct Detection {
    found: bool,
}

impl<'ast> Visit<'ast> for Detection {
    fn visit_block(&mut self, _: &'ast Block) {}

    fn visit_expr_call(&mut self, call: &'ast ExprCall) {
        self.found |= matches!(&*call.func, Expr::Path(path) if path.path.is_ident("query"));
        visit::visit_expr_call(self, call);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::model) enum Delegation {
    None,
    Read,
    Write,
}

impl Delegation {
    pub fn of(stmt: &Stmt) -> Self {
        let mut detection = Detection::default();
        detection.visit_stmt(stmt);
        match stmt {
            _ if !detection.found => Self::None,
            Stmt::Expr(Expr::Assign(_) | Expr::Binary(_), _) => Self::Write,
            _ => Self::Read,
        }
    }

    pub fn present(self) -> bool {
        self != Self::None
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::model) enum Position {
    Binding,
    Statement,
}

pub(in crate::model) enum Step {
    Query {
        query: Box<Query>,
        position: Position,
        delegation: Delegation,
    },
    Statement {
        source: Box<Stmt>,
        delegation: Delegation,
    },
}

impl Step {
    pub fn query(query: Query, source: &Stmt) -> Self {
        let position = match source {
            Stmt::Local(_) => Position::Binding,
            _ => Position::Statement,
        };
        Self::Query {
            query: Box::new(query),
            position,
            delegation: Delegation::of(source),
        }
    }

    pub fn statement(source: Stmt) -> Self {
        Self::Statement {
            delegation: Delegation::of(&source),
            source: Box::new(source),
        }
    }

    pub fn compatible(&self, pending: &[Query]) -> bool {
        matches!(self, Self::Query {query, ..} if query.compatible(pending))
    }

    pub fn delegation(&self) -> Delegation {
        match self {
            Self::Query { delegation, .. } | Self::Statement { delegation, .. } => *delegation,
        }
    }

    pub fn binding(&self) -> bool {
        match self {
            Self::Query { position, .. } => *position == Position::Binding,
            Self::Statement { source, .. } => {
                matches!(&**source, Stmt::Local(local) if local.init.as_ref().is_some_and(|init| Reads::accepts(&init.expr)))
            }
        }
    }
}

pub(in crate::model) struct Sequence {
    pub plan: Plan,
    pub last: Option<usize>,
    pub execution: Execution,
    pub delegation: Delegation,
}

impl Sequence {
    pub fn analyze(steps: &[Step], request: Plan, sparse: &BTreeSet<Ident>) -> Self {
        let last = steps
            .iter()
            .rposition(|step| matches!(step, Step::Query { .. }) || step.delegation().present());
        let prefix = last.unwrap_or_else(|| steps.len().saturating_sub(1));
        let independent = steps[..prefix].iter().all(Step::binding)
            && steps.iter().all(|step| match step {
                Step::Query { query, .. } => query.independent(),
                Step::Statement { .. } => true,
            });
        let delegation = steps
            .iter()
            .map(Step::delegation)
            .max()
            .unwrap_or(Delegation::None);
        let execution = steps
            .iter()
            .filter_map(|step| match step {
                Step::Query { query, .. } => Some(Execution::estimate(query, sparse)),
                Step::Statement { delegation, .. } => {
                    delegation.present().then_some(Execution::Search)
                }
            })
            .max()
            .unwrap_or(Execution::Search);
        let plan = match request {
            Plan::Inherited => Plan::Inherited,
            Plan::Cooperative
                if independent
                    && execution != Execution::Serial
                    && delegation != Delegation::Write =>
            {
                Plan::Cooperative
            }
            _ => Plan::Serial,
        };
        Self {
            plan,
            last,
            execution,
            delegation,
        }
    }
}
