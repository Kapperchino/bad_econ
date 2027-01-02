mod blocks;
mod interface;

use super::{
    KernelBuiltin, KernelElement, KernelLayout, KernelValue,
    instruction::{Address, AtomicOp, Base, Instruction, Operation, Parameter, PlaneOp},
};
use blocks::Blocks;
use interface::Interface;
use naga::{
    AtomicFunction, BinaryOperator, Block, BuiltIn, Expression, GatherMode, Handle, Literal,
    LocalVariable, Module, PredeclaredType, Scalar, Span, Statement, Type,
};
use std::collections::BTreeSet;

const SITE: Span = Span::UNDEFINED;
type Expr = Handle<Expression>;

#[derive(Clone, Copy)]
enum Slot {
    Vacant,
    Value(Expr),
    Local(Expr),
    Array { pointer: Expr, ty: Handle<Type> },
}

pub(super) struct Lower {
    interface: Interface,
    code: Blocks,
    slots: Vec<Slot>,
    layout: KernelLayout,
    parameters: Expr,
    group: Expr,
}

impl Lower {
    pub fn new(layout: KernelLayout, buffers: &[KernelElement], count: usize) -> Self {
        let mut interface = Interface::default();
        let mut code = Blocks::new();
        let parameters = interface.bind(&mut code, layout, buffers);
        let gid = interface.builtin(&mut code, BuiltIn::WorkGroupId);
        let grid = interface.builtin(&mut code, BuiltIn::NumWorkGroups);
        let mut group = code.expression(
            &mut interface.module,
            Expression::AccessIndex {
                base: gid,
                index: 2,
            },
        );
        for index in [1, 0] {
            let width = code.expression(
                &mut interface.module,
                Expression::AccessIndex { base: grid, index },
            );
            let offset = code.expression(
                &mut interface.module,
                Expression::Binary {
                    op: BinaryOperator::Multiply,
                    left: width,
                    right: group,
                },
            );
            let coordinate = code.expression(
                &mut interface.module,
                Expression::AccessIndex { base: gid, index },
            );
            group = code.expression(
                &mut interface.module,
                Expression::Binary {
                    op: BinaryOperator::Add,
                    left: coordinate,
                    right: offset,
                },
            );
        }
        Self {
            interface,
            code,
            slots: vec![Slot::Vacant; count],
            layout,
            parameters,
            group,
        }
    }

    pub fn shared(&mut self, id: usize, kind: KernelElement, count: usize) {
        let ty = self.interface.fixed(kind, count);
        let pointer = self.interface.shared(&mut self.code, ty);
        self.slots[id] = Slot::Array { pointer, ty };
    }

    fn expression(&mut self, expression: Expression) -> Expr {
        self.code.expression(&mut self.interface.module, expression)
    }

    fn local(&mut self, ty: Handle<Type>, value: Expr) -> Expr {
        let init = self.code.initializer(value);
        let variable = self.code.function.local_variables.append(
            LocalVariable {
                name: None,
                ty,
                init,
            },
            SITE,
        );
        let pointer = self.code.immediate(Expression::LocalVariable(variable));
        if init.is_none() {
            self.code.push(Statement::Store { pointer, value });
        }
        pointer
    }

    fn array(&self, id: usize) -> Expr {
        let Slot::Array { pointer, .. } = self.slots[id] else {
            panic!("expected kernel array {id}")
        };
        pointer
    }

    fn variable(&self, id: usize) -> Expr {
        let Slot::Local(pointer) = self.slots[id] else {
            panic!("expected mutable kernel local {id}")
        };
        pointer
    }

    fn value(&mut self, value: KernelValue) -> Expr {
        match value {
            KernelValue::Literal(literal) => self.code.immediate(Expression::Literal(literal)),
            KernelValue::Pair(words) => {
                let [low, high] =
                    words.map(|word| self.code.immediate(Expression::Literal(Literal::U32(word))));
                self.pair(low, high)
            }
            KernelValue::Id(id) => match self.slots[id] {
                Slot::Value(value) => value,
                Slot::Local(pointer) => self.expression(Expression::Load { pointer }),
                _ => panic!("undefined kernel value {id}"),
            },
        }
    }

    fn pair(&mut self, low: Expr, high: Expr) -> Expr {
        let ty = self.interface.element(KernelElement::Pair);
        self.expression(Expression::Compose {
            ty,
            components: vec![low, high],
        })
    }

    fn binary(&mut self, op: BinaryOperator, left: Expr, right: Expr) -> Expr {
        self.expression(Expression::Binary { op, left, right })
    }

    fn address(&mut self, address: Address) -> Expr {
        let index = self.value(address.index);
        match address.base {
            Base::Storage { binding, start } => {
                let base = self.interface.buffers[binding];
                let start = self.value(start);
                let index = self.binary(BinaryOperator::Add, start, index);
                self.expression(Expression::Access { base, index })
            }
            Base::Array(id) => self.expression(Expression::Access {
                base: self.array(id),
                index,
            }),
        }
    }

    fn parameter(&mut self, parameter: Parameter) -> Expr {
        let start = self.layout.buffers * 2;
        let index = match parameter {
            Parameter::Window(at) => at,
            Parameter::Word(at) => start + at,
            Parameter::Decimal(at) => start + self.layout.words + at,
        };
        let pointer = self.expression(Expression::AccessIndex {
            base: self.parameters,
            index: index as u32,
        });
        let word = self.expression(Expression::Load { pointer });
        match parameter {
            Parameter::Decimal(_) => self.expression(Expression::As {
                expr: word,
                kind: Scalar::F32.kind,
                convert: None,
            }),
            _ => word,
        }
    }

    fn builtin(&mut self, builtin: KernelBuiltin) -> Expr {
        match builtin {
            KernelBuiltin::Unit => self
                .interface
                .builtin(&mut self.code, BuiltIn::LocalInvocationIndex),
            KernelBuiltin::Lane => self
                .interface
                .builtin(&mut self.code, BuiltIn::SubgroupInvocationId),
            KernelBuiltin::PlaneWidth => self
                .interface
                .builtin(&mut self.code, BuiltIn::SubgroupSize),
            KernelBuiltin::PlaneIndex => {
                let unit = self.builtin(KernelBuiltin::Unit);
                let width = self.builtin(KernelBuiltin::PlaneWidth);
                self.binary(BinaryOperator::Divide, unit, width)
            }
            KernelBuiltin::GroupIndex => self.group,
            KernelBuiltin::GridSize => {
                let base = self
                    .interface
                    .builtin(&mut self.code, BuiltIn::NumWorkGroups);
                let [x, y, z] =
                    [0, 1, 2].map(|index| self.expression(Expression::AccessIndex { base, index }));
                let area = self.binary(BinaryOperator::Multiply, x, y);
                self.binary(BinaryOperator::Multiply, area, z)
            }
        }
    }

    fn atomic(&mut self, op: AtomicOp, address: Address, value: KernelValue) -> Expr {
        let pointer = self.address(address);
        let value = self.value(value);
        let fun = match op {
            AtomicOp::Fetch(fun) => fun,
            AtomicOp::Compare(old) => AtomicFunction::Exchange {
                compare: Some(self.value(old)),
            },
        };
        let ty = match op {
            AtomicOp::Fetch(_) => self.interface.element(KernelElement::Scalar(Scalar::U32)),
            AtomicOp::Compare(_) => self.interface.module.generate_predeclared_type(
                PredeclaredType::AtomicCompareExchangeWeakResult(Scalar::U32),
            ),
        };
        let result = self.code.immediate(Expression::AtomicResult {
            ty,
            comparison: matches!(op, AtomicOp::Compare(_)),
        });
        self.code.push(Statement::Atomic {
            pointer,
            fun,
            value,
            result: Some(result),
        });
        match op {
            AtomicOp::Fetch(_) => result,
            AtomicOp::Compare(_) => self.expression(Expression::AccessIndex {
                base: result,
                index: 0,
            }),
        }
    }

    fn plane(&mut self, op: PlaneOp, kind: KernelElement, argument: KernelValue) -> Expr {
        let argument = self.value(argument);
        let ty = self.interface.element(kind);
        let result = self
            .code
            .immediate(Expression::SubgroupOperationResult { ty });
        let statement = match op {
            PlaneOp::Collective(op, collective_op) => Statement::SubgroupCollectiveOperation {
                op,
                collective_op,
                argument,
                result,
            },
            PlaneOp::Shuffle(index) => Statement::SubgroupGather {
                mode: GatherMode::Shuffle(self.value(index)),
                argument,
                result,
            },
            PlaneOp::ShuffleXor(index) => Statement::SubgroupGather {
                mode: GatherMode::ShuffleXor(self.value(index)),
                argument,
                result,
            },
        };
        self.code.push(statement);
        result
    }

    fn operation(&mut self, op: Operation) -> Expr {
        match op {
            Operation::Read(value) => self.value(value),
            Operation::Builtin(builtin) => self.builtin(builtin),
            Operation::Parameter(parameter) => self.parameter(parameter),
            Operation::Unary(op, value) => {
                let expr = self.value(value);
                self.expression(Expression::Unary { op, expr })
            }
            Operation::Binary(op, left, right) => {
                let left = self.value(left);
                let right = self.value(right);
                self.binary(op, left, right)
            }
            Operation::Math(fun, a, b, c) => {
                let arg = self.value(a);
                let arg1 = b.map(|v| self.value(v));
                let arg2 = c.map(|v| self.value(v));
                self.expression(Expression::Math {
                    fun,
                    arg,
                    arg1,
                    arg2,
                    arg3: None,
                })
            }
            Operation::Select { condition, yes, no } => {
                let condition = self.value(condition);
                let accept = self.value(yes);
                let reject = self.value(no);
                self.expression(Expression::Select {
                    condition,
                    accept,
                    reject,
                })
            }
            Operation::Cast(input, scalar) | Operation::Bitcast(input, scalar) => {
                let expr = self.value(input);
                let convert = matches!(op, Operation::Cast(..)).then_some(scalar.width);
                self.expression(Expression::As {
                    expr,
                    kind: scalar.kind,
                    convert,
                })
            }
            Operation::Pair(low, high) => {
                let low = self.value(low);
                let high = self.value(high);
                self.pair(low, high)
            }
            Operation::Extract(pair, index) => {
                let base = self.value(pair);
                let index = self.value(index);
                self.expression(Expression::Access { base, index })
            }
            Operation::Load(address) => {
                let pointer = self.address(address);
                self.expression(Expression::Load { pointer })
            }
            Operation::Atomic(op, address, value) => self.atomic(op, address, value),
            Operation::Plane(op, ty, value) => self.plane(op, ty, value),
        }
    }

    fn store(&mut self, address: Address, value: KernelValue) {
        let pointer = self.address(address);
        let value = self.value(value);
        self.code.push(Statement::Store { pointer, value });
    }

    pub fn instruction(&mut self, instruction: Instruction, modified: &BTreeSet<usize>) {
        match instruction {
            Instruction::Define { id, op } => {
                let value = self.operation(op);
                self.slots[id] = Slot::Value(self.code.binding(value));
            }
            Instruction::Bind { id, ty, initial } => {
                let value = self.value(initial);
                self.slots[id] = match modified.contains(&id) {
                    false => Slot::Value(self.code.binding(value)),
                    true => {
                        let ty = self.interface.element(ty);
                        Slot::Local(self.local(ty, value))
                    }
                };
            }
            Instruction::Assign { id, value } => {
                let pointer = self.variable(id);
                let value = self.value(value);
                self.code.push(Statement::Store { pointer, value });
            }
            Instruction::Increment { id, step } => {
                let pointer = self.variable(id);
                let old = self.value(KernelValue::Id(id));
                let step = self.value(step);
                let value = self.binary(BinaryOperator::Add, old, step);
                self.code.push(Statement::Store { pointer, value });
            }
            Instruction::Private { id, ty, count } => {
                let ty = self.interface.fixed(ty, count);
                let zero = self.code.immediate(Expression::ZeroValue(ty));
                let pointer = self.local(ty, zero);
                self.slots[id] = Slot::Array { pointer, ty };
            }
            Instruction::Copy { id, source } => {
                let Slot::Array { pointer, ty } = self.slots[source] else {
                    panic!("expected private array {source}")
                };
                let value = self.expression(Expression::Load { pointer });
                let pointer = self.local(ty, value);
                self.slots[id] = Slot::Array { pointer, ty };
            }
            Instruction::Store {
                address,
                value,
                limit: None,
            } => self.store(address, value),
            Instruction::Store {
                address,
                value,
                limit: Some(limit),
            } => {
                let index = self.value(address.index);
                let limit = self.value(limit);
                let inside = self.binary(BinaryOperator::Less, index, limit);
                self.code.branch(inside);
                self.store(address, value);
                self.code.end();
            }
            Instruction::If(test) => {
                let condition = self.value(test);
                self.code.branch(condition);
            }
            Instruction::Else => self.code.otherwise(),
            Instruction::Loop => self.code.repeat(),
            Instruction::Condition(test) => {
                let condition = self.value(test);
                self.code.push(Statement::If {
                    condition,
                    accept: Block::new(),
                    reject: Block::from_vec(vec![Statement::Break]),
                });
            }
            Instruction::End => self.code.end(),
            Instruction::Barrier(barrier) => self.code.push(Statement::ControlBarrier(barrier)),
        }
    }

    pub fn finish(self, width: u32) -> Module {
        self.interface.finish(self.code.finish(), width)
    }
}
