use crate::{Buffer, Builder, Operand, Parameter, Value};
use bad_econ_ir::row::{Cell, Id, Index, Kind, Op, Operator, Program};
use bad_econ_words::ticks::TickLayout;
use naga::{
    BinaryOperator::{self, *},
    Expression, Literal, ScalarKind,
};
use std::collections::BTreeMap;

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Related {
    pub words: Buffer,
    pub rows: Parameter,
}

impl Related {
    fn read(&self, code: &Builder, start: Parameter, target: Value, kind: Kind) -> Value {
        let offset = match kind {
            Kind::Wide => code.binary(Multiply, target, 2),
            _ => target,
        };
        let present = code.binary(Less, target, self.rows);
        let at = code.select(present, code.binary(Add, start, offset), 0);
        let zero = match kind {
            Kind::Wide => code.expression(Expression::Literal(Literal::U64(0))),
            _ => 0u32.value(code),
        };
        code.select(present, RowBindings::load(self.words, code, at, kind), zero)
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct RowBindings {
    pub related: Option<Related>,
    pub words: Buffer,
    pub rows: Parameter,
    pub stride: Parameter,
    pub starts: BTreeMap<Cell, Parameter>,
    pub keys: u32,
}

fn binary(op: Operator) -> BinaryOperator {
    match op {
        Operator::Add => Add,
        Operator::Subtract => Subtract,
        Operator::Multiply => Multiply,
        Operator::Divide => Divide,
        Operator::Remainder => Modulo,
        Operator::And => And,
        Operator::Or => InclusiveOr,
        Operator::Xor => ExclusiveOr,
        Operator::Both => LogicalAnd,
        Operator::Either => LogicalOr,
        Operator::Equal => Equal,
        Operator::NotEqual => NotEqual,
        Operator::Less => Less,
        Operator::LessEqual => LessEqual,
        Operator::Greater => Greater,
        Operator::GreaterEqual => GreaterEqual,
    }
}

fn cast(code: &Builder, value: Value, bytes: u8) -> Value {
    code.expression(Expression::As {
        expr: value.0,
        kind: ScalarKind::Uint,
        convert: Some(bytes),
    })
}

impl RowBindings {
    pub fn build(&self, code: &Builder, program: &Program) {
        let item = code.members().item;
        let row = match self.keys {
            1 => item,
            keys => code.binary(Divide, item, keys),
        };
        code.branch(
            code.binary(Less, row, self.rows),
            || {
                let key = match self.keys {
                    1 => 0u32.value(code),
                    keys => code.binary(Modulo, item, keys),
                };
                let addresses = self
                    .starts
                    .iter()
                    .filter(|(cell, _)| cell.reference().is_none())
                    .map(|(&cell, &start)| {
                        let index = match cell.index {
                            Index::Current => {
                                code.binary(Add, row, code.binary(Multiply, key, self.stride))
                            }
                            _ => row,
                        };
                        let offset = match program.columns[&cell] {
                            Kind::Wide => code.binary(Multiply, index, 2),
                            _ => index,
                        };
                        (cell, code.binary(Add, start, offset))
                    })
                    .collect::<BTreeMap<_, _>>();
                let links = addresses
                    .iter()
                    .filter(|(cell, _)| matches!(cell.index, Index::Reference(_)))
                    .map(|(&cell, &address)| (cell, self.words.get(code, address)))
                    .collect::<BTreeMap<_, _>>();
                let live = program.live();
                let mut values = BTreeMap::<Id, Value>::new();
                for (id, node) in program
                    .nodes
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| live.contains(&Id(*i)))
                {
                    let value = match node.op {
                        Op::Word(n) => n.value(code),
                        Op::Wide(n) => code.expression(Expression::Literal(Literal::U64(n))),
                        Op::Flag(v) => code.expression(Expression::Literal(Literal::Bool(v))),
                        Op::Row => row,
                        Op::Key => key,
                        Op::Load(cell) => match cell.reference() {
                            Some(link) => self.related.as_ref().expect("bound relationship").read(
                                code,
                                self.starts[&cell],
                                links[&link],
                                node.kind,
                            ),
                            None => Self::load(self.words, code, addresses[&cell], node.kind),
                        },
                        Op::Binary(op, a, b) => code.binary(binary(op), values[&a], values[&b]),
                        Op::Select { test, yes, no } => {
                            code.select(values[&test], values[&yes], values[&no])
                        }
                        Op::Cast(kind, arg) => {
                            let input = match program.nodes[arg.0].kind {
                                Kind::Flag => code.flag(values[&arg]),
                                _ => values[&arg],
                            };
                            match kind {
                                Kind::Wide => cast(code, input, 8),
                                _ => cast(code, input, 4),
                            }
                        }
                    };
                    values.insert(Id(id), value);
                }
                for (cell, id) in &program.results {
                    self.store(code, addresses[cell], program.columns[cell], values[id]);
                }
            },
            || {},
        );
    }

    fn load(words: Buffer, code: &Builder, at: Value, kind: Kind) -> Value {
        match kind {
            Kind::Wide => {
                let part = |offset: usize| {
                    cast(
                        code,
                        words.get(code, code.binary(Add, at, offset as u32)),
                        8,
                    )
                };
                let high = code.binary(ShiftLeft, part(TickLayout::HIGH), 32);
                code.binary(InclusiveOr, part(TickLayout::LOW), high)
            }
            _ => words.get(code, at),
        }
    }

    fn store(&self, code: &Builder, at: Value, kind: Kind, value: Value) {
        match kind {
            Kind::Wide => {
                let part = |offset: usize, v| {
                    self.words
                        .set(code, code.binary(Add, at, offset as u32), cast(code, v, 4))
                };
                part(TickLayout::LOW, value);
                part(TickLayout::HIGH, code.binary(ShiftRight, value, 32));
            }
            _ => self.words.set(code, at, value),
        }
    }
}
