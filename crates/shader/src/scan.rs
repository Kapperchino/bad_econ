use crate::{Buffer, Builder, Operand, SITE, Value, ty};
use bad_econ_words::ticks::TickLayout;
use naga::{
    AddressSpace, ArraySize, Barrier, BinaryOperator::*, Expression, GlobalVariable, Scalar,
    Statement, TypeInner,
};

pub struct Members {
    pub item: Value,
    pub unit: Value,
    pub group: Value,
    pub width: u32,
}

#[derive(Clone, Copy)]
pub struct Ticks {
    low: Value,
    high: Value,
}

impl Ticks {
    pub(super) fn plus(self, code: &Builder, other: Ticks) -> Self {
        let low = code.binary(Add, self.low, other.low);
        let carry = code.flag(code.binary(Less, low, self.low));
        let high = code.binary(Add, code.binary(Add, self.high, other.high), carry);
        Self { low, high }
    }
}

pub struct Prefix {
    pub value: Ticks,
    pub total: Ticks,
}

#[derive(Clone, Copy)]
pub(super) struct Array(pub Value);

impl Array {
    fn scratch(code: &Builder) -> Self {
        let mut module = code.module.borrow_mut();
        let base = ty(&mut module, TypeInner::Scalar(Scalar::U32));
        let ty = ty(
            &mut module,
            TypeInner::Array {
                base,
                size: ArraySize::Constant((code.width * 2).try_into().expect("workgroup width")),
                stride: 4,
            },
        );
        let variable = module.global_variables.append(
            GlobalVariable {
                name: Some("partial".into()),
                space: AddressSpace::WorkGroup,
                binding: None,
                ty,
                init: None,
                memory_decorations: Default::default(),
            },
            SITE,
        );
        Self(code.expression(Expression::GlobalVariable(variable)))
    }

    fn address(self, code: &Builder, at: Value) -> Value {
        code.expression(Expression::Access {
            base: self.0.0,
            index: at.0,
        })
    }

    pub(super) fn get(self, code: &Builder, index: Value) -> Value {
        let pointer = self.address(code, index).0;
        code.expression(Expression::Load { pointer })
    }

    pub(super) fn set(self, code: &Builder, index: Value, value: Value) {
        let pointer = self.address(code, index).0;
        code.statement(Statement::Store {
            pointer,
            value: value.0,
        });
    }

    pub(super) fn amount(self, code: &Builder, index: Value) -> Ticks {
        let word = |offset: usize| self.get(code, code.binary(Add, index, offset as u32));
        Ticks {
            low: word(TickLayout::LOW),
            high: word(TickLayout::HIGH),
        }
    }

    pub(super) fn set_amount(self, code: &Builder, index: Value, value: Ticks) {
        let at = |offset: usize| code.binary(Add, index, offset as u32);
        self.set(code, at(TickLayout::LOW), value.low);
        self.set(code, at(TickLayout::HIGH), value.high);
    }

    fn merge(self, code: &Builder, destination: Value, stride: u32) {
        let active = code.binary(Less, destination, code.width);
        code.branch(
            active,
            || {
                let index = code.binary(Multiply, destination, 2);
                let previous = code.binary(Subtract, index, 2 * stride);
                let sum = self
                    .amount(code, index)
                    .plus(code, self.amount(code, previous));
                self.set_amount(code, index, sum);
            },
            || {},
        );
        code.statement(Statement::ControlBarrier(Barrier::WORK_GROUP));
    }
}

impl Members {
    pub fn tick_prefix(
        &self,
        code: &Builder,
        words: &Buffer,
        at: Value,
        count: impl Operand,
    ) -> Prefix {
        let sums = Array::scratch(code);
        let index = code.binary(Multiply, self.unit, 2);
        let present = code.binary(Less, self.item, count);
        code.branch(
            present,
            || sums.set_amount(code, index, words.amount(code, at)),
            || {
                let zero = 0u32.value(code);
                sums.set_amount(
                    code,
                    index,
                    Ticks {
                        low: zero,
                        high: zero,
                    },
                );
            },
        );
        code.statement(Statement::ControlBarrier(Barrier::WORK_GROUP));
        let next = code.binary(Add, self.unit, 1);
        let end = |stride: u32| code.binary(Subtract, code.binary(Multiply, next, 2 * stride), 1);
        let levels = self.width.ilog2();
        for level in 0..levels {
            let stride = 1 << level;
            sums.merge(code, end(stride), stride);
        }
        for level in (0..levels.saturating_sub(1)).rev() {
            let stride = 1 << level;
            sums.merge(code, code.binary(Add, end(stride), stride), stride);
        }
        Prefix {
            value: sums.amount(code, index),
            total: sums.amount(code, (2 * (self.width - 1)).value(code)),
        }
    }
}
