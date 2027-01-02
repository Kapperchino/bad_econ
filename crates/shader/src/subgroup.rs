use crate::{Builder, Operand, SITE, Value, ty};
use naga::{
    Binding, BuiltIn, CollectiveOperation, Expression, FunctionArgument, GatherMode, Scalar,
    Statement, SubgroupOperation, TypeInner,
};

pub(super) struct Subgroup<'a> {
    code: &'a Builder,
    pub index: Value,
    pub lane: Value,
    pub width: u32,
}

impl<'a> Subgroup<'a> {
    pub fn available(code: &'a Builder) -> Option<Self> {
        let width = code.target.subgroup?;
        let usable = width.is_power_of_two()
            && code.target.width.is_multiple_of(width)
            && code.target.width / width <= width;
        usable.then(|| {
            let coordinate = |builtin| {
                let mut function = code.function.borrow_mut();
                let binding = Some(Binding::BuiltIn(builtin));
                let index = function
                    .arguments
                    .iter()
                    .position(|arg| arg.binding == binding)
                    .unwrap_or_else(|| {
                        let index = function.arguments.len();
                        function.arguments.push(FunctionArgument {
                            name: None,
                            ty: ty(
                                &mut code.module.borrow_mut(),
                                TypeInner::Scalar(Scalar::U32),
                            ),
                            binding,
                        });
                        index
                    });
                Value(
                    function
                        .expressions
                        .append(Expression::FunctionArgument(index as u32), SITE),
                )
            };
            Self {
                code,
                index: coordinate(BuiltIn::SubgroupId),
                lane: coordinate(BuiltIn::SubgroupInvocationId),
                width,
            }
        })
    }

    fn result(&self) -> Value {
        let ty = ty(
            &mut self.code.module.borrow_mut(),
            TypeInner::Scalar(Scalar::U32),
        );
        Value(
            self.code
                .function
                .borrow_mut()
                .expressions
                .append(Expression::SubgroupOperationResult { ty }, SITE),
        )
    }

    pub fn add(&self, kind: CollectiveOperation, value: Value) -> Value {
        let result = self.result();
        self.code.statement(Statement::SubgroupCollectiveOperation {
            op: SubgroupOperation::Add,
            collective_op: kind,
            argument: value.0,
            result: result.0,
        });
        result
    }

    pub fn shuffle(&self, value: Value, at: impl Operand) -> Value {
        let lane = at.value(self.code);
        let result = self.result();
        self.code.statement(Statement::SubgroupGather {
            mode: GatherMode::Shuffle(lane.0),
            argument: value.0,
            result: result.0,
        });
        result
    }
}
