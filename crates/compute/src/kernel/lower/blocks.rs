use super::{Expr, SITE};
use naga::{
    Block, Expression, Function, Module, Statement,
    proc::{ConstantEvaluator, Emitter, ExpressionKind, ExpressionKindTracker, Layouter},
};

enum Branch {
    Accept(Expr),
    Reject { condition: Expr, accept: Block },
    Loop,
}

struct Parent {
    body: Block,
    branch: Branch,
}

pub(super) struct Blocks {
    pub function: Function,
    pending: Vec<Parent>,
    emitter: Emitter,
    kinds: ExpressionKindTracker,
    layouter: Layouter,
}

impl Blocks {
    pub fn new() -> Self {
        Self {
            function: Function::default(),
            pending: Vec::new(),
            emitter: Emitter::default(),
            kinds: ExpressionKindTracker::new(),
            layouter: Layouter::default(),
        }
    }

    fn flush(&mut self) {
        if self.emitter.is_running() {
            self.function
                .body
                .extend(self.emitter.finish(&self.function.expressions));
        }
    }

    pub fn expression(&mut self, module: &mut Module, expression: Expression) -> Expr {
        if !self.emitter.is_running() {
            self.emitter.start(&self.function.expressions);
        }
        ConstantEvaluator::for_wgsl_function(
            module,
            &mut self.function.expressions,
            &mut self.kinds,
            &mut self.layouter,
            &mut self.emitter,
            &mut self.function.body,
            false,
        )
        .try_eval_and_append(expression, SITE)
        .unwrap_or_else(|error| panic!("invalid kernel expression: {error}"))
    }

    pub fn immediate(&mut self, expression: Expression) -> Expr {
        self.flush();
        let kind = match expression {
            Expression::Literal(_) | Expression::ZeroValue(_) => ExpressionKind::Const,
            _ => ExpressionKind::Runtime,
        };
        let id = self.function.expressions.append(expression, SITE);
        self.kinds.insert(id, kind);
        id
    }

    pub fn binding(&mut self, expr: Expr) -> Expr {
        self.kinds.force_non_const(expr);
        expr
    }

    pub fn initializer(&self, value: Expr) -> Option<Expr> {
        let repeated = self
            .pending
            .iter()
            .any(|parent| matches!(parent.branch, Branch::Loop));
        (!repeated && self.kinds.is_const(value)).then_some(value)
    }

    pub fn push(&mut self, statement: Statement) {
        self.flush();
        self.function.body.push(statement, SITE);
    }

    fn start(&mut self, branch: Branch) {
        self.flush();
        self.pending.push(Parent {
            body: std::mem::take(&mut self.function.body),
            branch,
        });
    }

    pub fn branch(&mut self, condition: Expr) {
        self.start(Branch::Accept(condition));
    }

    pub fn repeat(&mut self) {
        self.start(Branch::Loop);
    }

    pub fn otherwise(&mut self) {
        self.flush();
        let parent = self.pending.last_mut().expect("else outside a branch");
        let Branch::Accept(condition) = parent.branch else {
            unreachable!("else requires an open if")
        };
        parent.branch = Branch::Reject {
            condition,
            accept: std::mem::take(&mut self.function.body),
        };
    }

    pub fn end(&mut self) {
        self.flush();
        let parent = self.pending.pop().expect("missing parent block");
        let body = std::mem::replace(&mut self.function.body, parent.body);
        let statement = match parent.branch {
            Branch::Accept(condition) => Statement::If {
                condition,
                accept: body,
                reject: Block::new(),
            },
            Branch::Reject { condition, accept } => Statement::If {
                condition,
                accept,
                reject: body,
            },
            Branch::Loop => Statement::Loop {
                body,
                continuing: Block::new(),
                break_if: None,
            },
        };
        self.push(statement);
    }

    pub fn finish(mut self) -> Function {
        assert!(self.pending.is_empty(), "unclosed kernel block");
        self.push(Statement::Return { value: None });
        self.function
    }
}
