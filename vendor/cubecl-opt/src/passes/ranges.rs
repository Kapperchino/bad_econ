use super::unsigned::{constant, literal, word};
use crate::scoped_map::ScopedMap;
use alloc::vec;
use bad_econ_ir::{Binary, Reduction, Unsigned, Width};
use core::sync::atomic::{AtomicUsize, Ordering};
use cubecl_ir::{
    ElemType, UIntKind,
    dialect::{
        bitwise::{BitwiseAndOp, BitwiseOrOp, ShiftRightOp},
        cmp::{UMaxOp, UMinOp},
        general::{CastOp, SelectOp},
        math::{IAddOp, IMulOp, ISubOp, UDivOp, UMulHiOp, URemOp},
        vector::{CompositeConstructOp, CompositeExtractOp},
    },
    interfaces::TypedExt,
    prelude::{Inserter as _, Rewriter as _, *},
};
use pliron::{irbuild::listener::DummyListener, linked_list::ContainsLinkedList};

static NARROW: AtomicUsize = AtomicUsize::new(0);
static FIXED: AtomicUsize = AtomicUsize::new(0);
static FORWARDED: AtomicUsize = AtomicUsize::new(0);
static REMAINDERS: AtomicUsize = AtomicUsize::new(0);
static MEMBERS: AtomicUsize = AtomicUsize::new(0);

pub struct RangePass;

impl RangePass {
    pub fn counts() -> [(&'static str, usize); 5] {
        [
            ("bounded_arithmetic", NARROW.load(Ordering::Relaxed)),
            ("constant_from_bounds", FIXED.load(Ordering::Relaxed)),
            ("redundant_operation", FORWARDED.load(Ordering::Relaxed)),
            ("reused_quotient", REMAINDERS.load(Ordering::Relaxed)),
            ("record_projection", MEMBERS.load(Ordering::Relaxed)),
        ]
    }
}

#[pass_name]
impl Pass for RangePass {
    fn run(
        &mut self,
        op: Ptr<Operation>,
        ctx: &mut Context,
        _: &mut AnalysisManager,
    ) -> Result<PassResult> {
        let mut pass = Ranges::default();
        pass.regions(ctx, op);
        Ok(pass.result)
    }
}

fn width(ctx: &Context, value: Value) -> Option<Width> {
    value.is_unsigned_int(ctx).then_some(())?;
    match value.size_bits(ctx) {
        32 => Some(Width::Word),
        64 => Some(Width::Wide),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Operands {
    left: Value,
    right: Value,
}

struct Expression {
    kind: Binary,
    operands: Operands,
}

impl Expression {
    fn read(ctx: &Context, op: Ptr<Operation>) -> Option<Self> {
        let kind = match () {
            _ if op.is_op::<IAddOp>(ctx) => Binary::Add,
            _ if op.is_op::<ISubOp>(ctx) => Binary::Subtract,
            _ if op.is_op::<IMulOp>(ctx) => Binary::Multiply,
            _ if op.is_op::<UMulHiOp>(ctx) => Binary::MultiplyHigh,
            _ if op.is_op::<UDivOp>(ctx) => Binary::Divide,
            _ if op.is_op::<URemOp>(ctx) => Binary::Remainder,
            _ if op.is_op::<BitwiseAndOp>(ctx) => Binary::Mask,
            _ if op.is_op::<BitwiseOrOp>(ctx) => Binary::Or,
            _ if op.is_op::<ShiftRightOp>(ctx) => Binary::RightShift,
            _ if op.is_op::<UMinOp>(ctx) => Binary::Minimum,
            _ if op.is_op::<UMaxOp>(ctx) => Binary::Maximum,
            _ if op.is_op::<SelectOp>(ctx) => Binary::Select,
            _ => None?,
        };
        let start = usize::from(kind == Binary::Select);
        let operands = Operands {
            left: op.operand(ctx, start),
            right: op.operand(ctx, start + 1),
        };
        Some(Self { kind, operands })
    }
}

#[derive(Default)]
struct Ranges {
    values: ScopedMap<Value, Unsigned>,
    quotients: ScopedMap<Operands, Value>,
    rewriter: IRRewriter<DummyListener>,
    result: PassResult,
}

impl Ranges {
    fn regions(&mut self, ctx: &mut Context, op: Ptr<Operation>) {
        for region in op.regions(ctx) {
            let blocks = region.deref(ctx).iter(ctx).collect::<Vec<_>>();
            for block in blocks {
                self.values.push_scope();
                self.quotients.push_scope();
                let operations = block.deref(ctx).iter(ctx).collect::<Vec<_>>();
                for child in operations {
                    if child.deref(ctx).num_regions() > 0 {
                        self.regions(ctx, child);
                    } else if child.deref(ctx).get_num_results() == 1 {
                        self.rewriter.set_insertion_point_before_operation(child);
                        if let Some(replacement) = self.fold(ctx, child) {
                            self.rewriter.replace_operation_with_values(
                                ctx,
                                child,
                                vec![replacement],
                            );
                            self.result.ir_changed |= IRStatus::Changed;
                        }
                    }
                }
                self.quotients.pop_scope();
                self.values.pop_scope();
            }
        }
    }

    fn facts(&self, ctx: &Context, value: Value) -> Option<Unsigned> {
        let ty = width(ctx, value)?;
        Some(
            self.values
                .get(&value)
                .copied()
                .unwrap_or_else(|| Unsigned::full(ty)),
        )
    }

    fn fold(&mut self, ctx: &mut Context, op: Ptr<Operation>) -> Option<Value> {
        let output = op.result(ctx);
        if let Some(extract) = op.as_op::<CompositeExtractOp>(ctx) {
            let source = extract.composite(ctx).defining_op()?;
            source.as_op::<CompositeConstructOp>(ctx)?;
            let field = source.operand(ctx, extract.index(ctx).0);
            (field.get_type(ctx) == output.get_type(ctx)).then_some(())?;
            MEMBERS.fetch_add(1, Ordering::Relaxed);
            Some(field)
        } else {
            let ty = width(ctx, output)?;
            match op.as_op::<CastOp>(ctx) {
                Some(cast) => {
                    let input = cast.input(ctx);
                    let bound = self.facts(ctx, input)?.cast(ty);
                    self.values.insert(output, bound);
                    None
                }
                _ if let Some(n) = literal(ctx, output) => {
                    self.values.insert(output, Unsigned::literal(ty, n)?);
                    None
                }
                _ => self.binary(ctx, output, Expression::read(ctx, op)?),
            }
        }
    }

    fn binary(&mut self, ctx: &mut Context, output: Value, expr: Expression) -> Option<Value> {
        let Operands { left, right } = expr.operands;
        let a = self.facts(ctx, left)?;
        let b = self.facts(ctx, right)?;
        let evaluation = a.evaluate(expr.kind, b)?;
        let bound = evaluation.bounds;
        (width(ctx, output)? == bound.width()).then_some(())?;
        let replacement = match evaluation.reduction {
            Reduction::Constant(n) => {
                let ty = match bound.width() {
                    Width::Word => UIntKind::U32,
                    Width::Wide => UIntKind::U64,
                };
                let value = constant(ctx, ty, n);
                self.rewriter.insert_op(ctx, &value);
                FIXED.fetch_add(1, Ordering::Relaxed);
                Some(value.get_result(ctx))
            }
            choice @ (Reduction::Left | Reduction::Right) => {
                FORWARDED.fetch_add(1, Ordering::Relaxed);
                Some(match choice {
                    Reduction::Left => left,
                    _ => right,
                })
            }
            _ if expr.kind == Binary::Remainder
                && b.nonzero()
                && let Some(&q) = self.quotients.get(&expr.operands) =>
            {
                let product = IMulOp::new(ctx, q, right);
                self.rewriter.insert_op(ctx, &product);
                let rest = ISubOp::new(ctx, left, product.get_result(ctx));
                self.rewriter.insert_op(ctx, &rest);
                REMAINDERS.fetch_add(1, Ordering::Relaxed);
                Some(rest.get_result(ctx))
            }
            Reduction::Narrow => self.narrow(ctx, expr.kind, left, right),
            Reduction::Keep => None,
        };
        let result = replacement.unwrap_or(output);
        if result != left && result != right {
            self.values.insert(result, bound);
        }
        if expr.kind == Binary::Divide && b.nonzero() {
            self.quotients.insert(expr.operands, result);
        }
        replacement
    }

    fn narrow(
        &mut self,
        ctx: &mut Context,
        kind: Binary,
        left: Value,
        right: Value,
    ) -> Option<Value> {
        let ty = ElemType::UInt(UIntKind::U32).to_type(ctx);
        let mut small = |source| {
            word(ctx, source).unwrap_or_else(|| {
                let cast = CastOp::new(ctx, ty, source);
                self.rewriter.insert_op(ctx, &cast);
                cast.get_result(ctx)
            })
        };
        let a = small(left);
        let b = small(right);
        let calculation = match kind {
            Binary::Add => IAddOp::new(ctx, a, b).get_operation(),
            Binary::Subtract => ISubOp::new(ctx, a, b).get_operation(),
            Binary::Multiply => IMulOp::new(ctx, a, b).get_operation(),
            Binary::Divide => UDivOp::new(ctx, a, b).get_operation(),
            Binary::Remainder => URemOp::new(ctx, a, b).get_operation(),
            _ => None?,
        };
        self.rewriter.append_operation(ctx, calculation);
        let wide = CastOp::new(ctx, left.get_type(ctx), calculation.result(ctx));
        self.rewriter.insert_op(ctx, &wide);
        NARROW.fetch_add(1, Ordering::Relaxed);
        Some(wide.get_result(ctx))
    }
}
