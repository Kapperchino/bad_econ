mod flow;
mod metal;
pub use flow::{Flow, Local};
mod rows;
pub use rows::{Related, RowBindings};
mod scan;
mod subgroup;
use scan::Array;
pub use scan::{Members, Prefix, Scan, Ticks, WordPrefix};

pub use metal::{Access, Metal};
pub use naga::BinaryOperator;
use naga::{
    AddressSpace, ArraySize, Binding, Block, BuiltIn, EntryPoint, Expression, Function,
    FunctionArgument, GlobalVariable, Handle, Literal, MathFunction, Module, Range,
    ResourceBinding, Scalar, ShaderStage, Span, Statement, StorageAccess, Type, TypeInner,
    VectorSize,
};
use std::{cell::RefCell, num::NonZeroU32};

const SITE: Span = Span::UNDEFINED;

#[derive(Clone, Copy)]
pub struct Value(Handle<Expression>);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Parameter(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Buffer(pub usize);

pub trait Operand: Copy {
    fn value(self, code: &Builder) -> Value;
}

impl Operand for Value {
    fn value(self, _: &Builder) -> Value {
        self
    }
}

impl Operand for u32 {
    fn value(self, code: &Builder) -> Value {
        code.expression(Expression::Literal(Literal::U32(self)))
    }
}

impl Operand for Parameter {
    fn value(self, code: &Builder) -> Value {
        let base = code.parameters.expect("scalar binding").0;
        let pointer = code.expression(Expression::AccessIndex {
            base,
            index: self.0,
        });
        code.expression(Expression::Load { pointer: pointer.0 })
    }
}

impl Buffer {
    fn array(self, code: &Builder) -> Array {
        Array(code.buffers[self.0])
    }

    pub fn get(self, code: &Builder, index: impl Operand) -> Value {
        self.array(code).get(code, index.value(code))
    }

    pub fn set(self, code: &Builder, index: impl Operand, value: impl Operand) {
        self.array(code)
            .set(code, index.value(code), value.value(code));
    }

    pub fn amount(self, code: &Builder, index: Value) -> Ticks {
        self.array(code).amount(code, index)
    }

    pub fn set_amount(self, code: &Builder, index: Value, value: Ticks) {
        self.array(code).set_amount(code, index, value);
    }

    pub fn add_amount(self, code: &Builder, index: Value, value: Ticks) {
        let sum = self.amount(code, index).plus(code, value);
        self.set_amount(code, index, sum);
    }
}

pub struct Config<T> {
    pub value: T,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Target {
    pub width: u32,
    pub subgroup: Option<u32>,
}

pub struct Builder {
    module: RefCell<Module>,
    function: RefCell<Function>,
    buffers: Vec<Value>,
    parameters: Option<Value>,
    target: Target,
}

fn ty(module: &mut Module, inner: TypeInner) -> Handle<Type> {
    module.types.insert(Type { name: None, inner }, SITE)
}

impl Builder {
    pub fn new(target: Target, buffers: usize, words: usize) -> Self {
        let mut module = Module::default();
        let mut function = Function::default();
        let base = ty(&mut module, TypeInner::Scalar(Scalar::U32));
        let mut binding = |slot: usize, size, access| {
            let ty = ty(
                &mut module,
                TypeInner::Array {
                    base,
                    size,
                    stride: 4,
                },
            );
            let variable = module.global_variables.append(
                GlobalVariable {
                    name: Some(format!("data{slot}")),
                    space: AddressSpace::Storage { access },
                    binding: Some(ResourceBinding {
                        group: 0,
                        binding: slot as u32,
                    }),
                    ty,
                    init: None,
                    memory_decorations: Default::default(),
                },
                SITE,
            );
            Value(
                function
                    .expressions
                    .append(Expression::GlobalVariable(variable), SITE),
            )
        };
        let storage = (0..buffers)
            .map(|i| {
                binding(
                    i,
                    ArraySize::Dynamic,
                    StorageAccess::LOAD | StorageAccess::STORE,
                )
            })
            .collect();
        let parameters = NonZeroU32::new(words as u32)
            .map(|count| binding(buffers, ArraySize::Constant(count), StorageAccess::LOAD));
        let vector = ty(
            &mut module,
            TypeInner::Vector {
                size: VectorSize::Tri,
                scalar: Scalar::U32,
            },
        );
        function.arguments = [
            BuiltIn::GlobalInvocationId,
            BuiltIn::LocalInvocationId,
            BuiltIn::WorkGroupId,
        ]
        .into_iter()
        .map(|builtin| FunctionArgument {
            name: None,
            ty: vector,
            binding: Some(Binding::BuiltIn(builtin)),
        })
        .collect();
        Self {
            module: RefCell::new(module),
            function: RefCell::new(function),
            buffers: storage,
            parameters,
            target,
        }
    }

    pub fn members(&self) -> Members {
        let coordinate = |argument| {
            let base = self.expression(Expression::FunctionArgument(argument)).0;
            self.expression(Expression::AccessIndex { base, index: 0 })
        };
        Members {
            item: coordinate(0),
            unit: coordinate(1),
            group: coordinate(2),
            width: self.target.width,
        }
    }

    fn expression(&self, expression: Expression) -> Value {
        let mut function = self.function.borrow_mut();
        let emit = !expression.needs_pre_emit();
        let id = function.expressions.append(expression, SITE);
        if emit {
            function
                .body
                .push(Statement::Emit(Range::new_from_bounds(id, id)), SITE);
        }
        Value(id)
    }

    fn statement(&self, statement: Statement) {
        self.function.borrow_mut().body.push(statement, SITE);
    }

    fn block(&self, build: impl FnOnce()) -> Block {
        let outer = std::mem::take(&mut self.function.borrow_mut().body);
        build();
        std::mem::replace(&mut self.function.borrow_mut().body, outer)
    }

    pub fn flow(&self) -> Flow<'_> {
        Flow(self)
    }

    pub fn scan_prefix(
        &self,
        value: impl Operand,
        mode: impl Into<Scan>,
        members: &Members,
    ) -> WordPrefix {
        members.word_prefix(self, value.value(self), mode.into())
    }

    pub fn sync_storage(&self) {
        self.statement(Statement::ControlBarrier(naga::Barrier::STORAGE));
    }

    pub fn sync_group(&self) {
        self.statement(Statement::ControlBarrier(naga::Barrier::WORK_GROUP));
    }

    pub fn branch(&self, test: Value, yes: impl FnOnce(), no: impl FnOnce()) {
        let accept = self.block(yes);
        let reject = self.block(no);
        self.statement(Statement::If {
            condition: test.0,
            accept,
            reject,
        });
    }

    pub fn binary(&self, op: BinaryOperator, left: impl Operand, right: impl Operand) -> Value {
        self.expression(Expression::Binary {
            op,
            left: left.value(self).0,
            right: right.value(self).0,
        })
    }

    pub fn min(&self, a: impl Operand, b: impl Operand) -> Value {
        self.expression(Expression::Math {
            fun: MathFunction::Min,
            arg: a.value(self).0,
            arg1: Some(b.value(self).0),
            arg2: None,
            arg3: None,
        })
    }

    pub fn max(&self, a: impl Operand, b: impl Operand) -> Value {
        self.expression(Expression::Math {
            fun: MathFunction::Max,
            arg: a.value(self).0,
            arg1: Some(b.value(self).0),
            arg2: None,
            arg3: None,
        })
    }

    pub fn select(&self, condition: Value, yes: impl Operand, no: impl Operand) -> Value {
        self.expression(Expression::Select {
            condition: condition.0,
            accept: yes.value(self).0,
            reject: no.value(self).0,
        })
    }

    pub fn truth(&self) -> Value {
        self.expression(Expression::Literal(Literal::Bool(true)))
    }

    pub fn falsity(&self) -> Value {
        self.expression(Expression::Literal(Literal::Bool(false)))
    }

    pub fn flag(&self, condition: Value) -> Value {
        self.select(condition, 1, 0)
    }

    pub fn ceildiv(&self, a: impl Operand, b: impl Operand) -> Value {
        use BinaryOperator::*;
        let dividend = a.value(self);
        let divisor = b.value(self);
        let quotient = self.binary(Divide, dividend, divisor);
        let remainder = self.binary(Modulo, dividend, divisor);
        self.binary(
            Add,
            quotient,
            self.flag(self.binary(NotEqual, remainder, 0)),
        )
    }

    pub fn finish(self, name: &str) -> anyhow::Result<Metal> {
        let mut function = self.function.into_inner();
        function.body.push(Statement::Return { value: None }, SITE);
        let mut module = self.module.into_inner();
        module.entry_points.push(EntryPoint {
            name: name.to_owned(),
            stage: ShaderStage::Compute,
            early_depth_test: None,
            workgroup_size: [self.target.width, 1, 1],
            workgroup_size_overrides: None,
            function,
            mesh_info: None,
            task_payload: None,
            incoming_ray_payload: None,
        });
        Metal::compile(module, self.buffers.len())
    }
}
