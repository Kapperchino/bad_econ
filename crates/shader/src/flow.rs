use crate::{Builder, Operand, SITE, Value, ty};
use naga::{BinaryOperator, Block, Expression, LocalVariable, Scalar, Statement, TypeInner};

#[derive(Clone, Copy)]
pub struct Local {
    pointer: Value,
}

impl Local {
    fn new(code: &Builder, scalar: Scalar) -> Self {
        let ty = ty(&mut code.module.borrow_mut(), TypeInner::Scalar(scalar));
        let variable = code.function.borrow_mut().local_variables.append(
            LocalVariable {
                name: None,
                ty,
                init: None,
            },
            SITE,
        );
        Self {
            pointer: code.expression(Expression::LocalVariable(variable)),
        }
    }

    pub fn load(self, code: &Builder) -> Value {
        code.expression(Expression::Load {
            pointer: self.pointer.0,
        })
    }

    pub fn store(self, code: &Builder, value: impl Operand) {
        code.statement(Statement::Store {
            pointer: self.pointer.0,
            value: value.value(code).0,
        });
    }
}

pub struct Flow<'a>(pub(super) &'a Builder);

impl Flow<'_> {
    pub fn word(&self, initial: impl Operand) -> Local {
        let local = Local::new(self.0, Scalar::U32);
        local.store(self.0, initial);
        local
    }

    pub fn choose<A: Operand, B: Operand>(
        &self,
        test: Value,
        yes: impl FnOnce() -> A,
        no: impl FnOnce() -> B,
    ) -> Value {
        self.either(Scalar::U32, test, yes, no)
    }

    pub fn condition(
        &self,
        test: Value,
        yes: impl FnOnce() -> Value,
        no: impl FnOnce() -> Value,
    ) -> Value {
        self.either(Scalar::BOOL, test, yes, no)
    }

    fn either<A: Operand, B: Operand>(
        &self,
        scalar: Scalar,
        test: Value,
        yes: impl FnOnce() -> A,
        no: impl FnOnce() -> B,
    ) -> Value {
        let result = Local::new(self.0, scalar);
        self.0.branch(
            test,
            || result.store(self.0, yes()),
            || result.store(self.0, no()),
        );
        result.load(self.0)
    }

    pub fn repeat(&self, test: impl FnOnce() -> Value, build: impl FnOnce()) {
        let body = self.0.block(|| {
            self.0
                .branch(test(), || {}, || self.0.statement(Statement::Break));
            build();
        });
        self.0.statement(Statement::Loop {
            body,
            continuing: Block::new(),
            break_if: None,
        });
    }

    pub fn range(&self, start: impl Operand, end: impl Operand, build: impl FnOnce(Value)) {
        let cursor = self.word(start);
        let end = end.value(self.0);
        self.repeat(
            || {
                self.0
                    .binary(BinaryOperator::Less, cursor.load(self.0), end)
            },
            || {
                let index = cursor.load(self.0);
                build(index);
                cursor.store(self.0, self.0.binary(BinaryOperator::Add, index, 1));
            },
        );
    }
}
