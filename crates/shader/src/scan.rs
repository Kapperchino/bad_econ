use crate::{Buffer, Builder, Operand, SITE, Value, subgroup::Subgroup, ty};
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
    fn from_sums(code: &Builder, low: Value, middle: Value, high: Value) -> Self {
        let carried = code.binary(Add, middle, code.binary(ShiftRight, low, 16));
        let low = code.binary(
            InclusiveOr,
            code.binary(And, low, 0xffff),
            code.binary(ShiftLeft, carried, 16),
        );
        let high = code.binary(Add, high, code.binary(ShiftRight, carried, 16));
        Self { low, high }
    }

    pub(super) fn plus(self, code: &Builder, other: Ticks) -> Self {
        let low = code.binary(Add, self.low, other.low);
        let carry = code.flag(code.binary(Less, low, self.low));
        let high = code.binary(Add, code.binary(Add, self.high, other.high), carry);
        Self { low, high }
    }
}

pub enum Scan {
    Shared,
    Subgroup,
}

#[derive(Clone, Copy)]
pub struct WordPrefix {
    pub inclusive: Value,
    pub total: Value,
}

pub struct Prefix {
    pub value: Ticks,
    pub total: Ticks,
}

#[derive(Clone, Copy)]
pub(super) struct Array(pub Value);

impl Array {
    fn scratch(code: &Builder, words: u32) -> Self {
        let mut module = code.module.borrow_mut();
        let base = ty(&mut module, TypeInner::Scalar(Scalar::U32));
        let ty = ty(
            &mut module,
            TypeInner::Array {
                base,
                size: ArraySize::Constant(words.try_into().expect("workgroup width")),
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
        let active = code.binary(Less, destination, code.target.width);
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
    pub(super) fn word_prefix(&self, code: &Builder, value: Value, mode: Scan) -> WordPrefix {
        let subgroup = match mode {
            Scan::Shared => None,
            Scan::Subgroup => Subgroup::available(code),
        };
        match subgroup {
            Some(group) => self.simd_prefix(code, &group, [value])[0],
            None => {
                let sums = Array::scratch(code, self.width);
                sums.set(code, self.unit, value);
                code.sync_group();
                for level in 0..self.width.ilog2() {
                    let stride = 1u32 << level;
                    let offset = code.min(self.unit, stride);
                    let index = code.binary(Subtract, self.unit, offset);
                    let current = sums.get(code, self.unit);
                    let other = sums.get(code, index);
                    let previous = code.select(code.binary(Less, self.unit, stride), 0, other);
                    code.sync_group();
                    sums.set(code, self.unit, code.binary(Add, current, previous));
                    code.sync_group();
                }
                WordPrefix {
                    inclusive: sums.get(code, self.unit),
                    total: sums.get(code, (self.width - 1).value(code)),
                }
            }
        }
    }

    fn simd_prefix<const N: usize>(
        &self,
        code: &Builder,
        group: &Subgroup<'_>,
        values: [Value; N],
    ) -> [WordPrefix; N] {
        use naga::CollectiveOperation::{InclusiveScan, Reduce};
        let inclusive = values.map(|value| group.add(InclusiveScan, value));
        match self.width / group.width {
            1 => std::array::from_fn(|i| WordPrefix {
                inclusive: inclusive[i],
                total: group.add(Reduce, values[i]),
            }),
            groups => {
                let partials = Array::scratch(code, groups * N as u32);
                let last = code.binary(Equal, group.lane, group.width - 1);
                let at = |i: usize, id: Value| code.binary(Add, i as u32 * groups, id);
                code.branch(
                    last,
                    || {
                        for (i, sum) in inclusive.iter().enumerate() {
                            partials.set(code, at(i, group.index), *sum);
                        }
                    },
                    || {},
                );
                code.sync_group();
                let read = code.min(group.lane, groups - 1);
                let prior = code.min(code.binary(Subtract, group.index, 1), groups - 1);
                let first = code.binary(Equal, group.index, 0);
                std::array::from_fn(|i| {
                    let partial = partials.get(code, at(i, read));
                    let sums = group.add(InclusiveScan, partial);
                    let preceding = code.select(first, 0, group.shuffle(sums, prior));
                    WordPrefix {
                        inclusive: code.binary(Add, inclusive[i], preceding),
                        total: group.shuffle(sums, groups - 1),
                    }
                })
            }
        }
    }

    pub fn tick_prefix(
        &self,
        code: &Builder,
        words: &Buffer,
        at: Value,
        count: impl Operand,
    ) -> Prefix {
        let present = code.binary(Less, self.item, count);
        match Subgroup::available(code) {
            Some(group) => {
                let read = |offset: usize| {
                    code.flow().choose(
                        present,
                        || words.get(code, code.binary(Add, at, offset as u32)),
                        || 0u32,
                    )
                };
                let first = read(TickLayout::LOW);
                let parts = [
                    code.binary(And, first, 0xffff),
                    code.binary(ShiftRight, first, 16),
                    read(TickLayout::HIGH),
                ];
                let [low, middle, high] = self.simd_prefix(code, &group, parts);
                Prefix {
                    value: Ticks::from_sums(code, low.inclusive, middle.inclusive, high.inclusive),
                    total: Ticks::from_sums(code, low.total, middle.total, high.total),
                }
            }
            None => self.shared_ticks(code, words, at, present),
        }
    }

    fn shared_ticks(&self, code: &Builder, words: &Buffer, at: Value, present: Value) -> Prefix {
        let sums = Array::scratch(code, self.width * 2);
        let index = code.binary(Multiply, self.unit, 2);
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
