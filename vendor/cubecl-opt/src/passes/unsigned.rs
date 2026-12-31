use alloc::vec;
use core::sync::atomic::{AtomicUsize, Ordering};
use cubecl_ir::{
    ConstantValue, ElemType, NamedRewrite, UIntKind,
    dialect::{
        bitwise::{BitwiseAndOp, BitwiseOrOp, ShiftLeftOp, ShiftRightOp},
        general::CastOp,
        math::{UDivOp, URemOp},
    },
    interfaces::{ConstantAttr, TypedExt},
    prelude::{Inserter as _, Rewriter as _, *},
    rewrite::MatchRewritePass,
};
use pliron::{
    attribute::attr_cast,
    builtin::{attributes::IntegerAttr, ops::ConstantOp},
};

pub type UnsignedPass = MatchRewritePass<Unsigned>;

#[derive(Default, Clone, Copy, NamedRewrite)]
pub struct Unsigned;

static ZEROS: AtomicUsize = AtomicUsize::new(0);
static WORDS: AtomicUsize = AtomicUsize::new(0);
static SHIFTS: AtomicUsize = AtomicUsize::new(0);
static MASKS: AtomicUsize = AtomicUsize::new(0);

impl Unsigned {
    pub fn counts() -> [(&'static str, usize); 4] {
        [
            ("zero_high_word", ZEROS.load(Ordering::Relaxed)),
            ("word_projection", WORDS.load(Ordering::Relaxed)),
            ("power_of_two_division", SHIFTS.load(Ordering::Relaxed)),
            ("power_of_two_remainder", MASKS.load(Ordering::Relaxed)),
        ]
    }
}

enum Fold {
    Zero,
    Word(Value),
    Binary(Binary, Value, u64),
}

enum Binary {
    Shift,
    Mask,
}

pub(super) fn literal(ctx: &Context, value: Value) -> Option<u64> {
    let constant = value.defining_op()?.as_op::<ConstantOp>(ctx)?;
    let attr = constant.get_value(ctx);
    match attr_cast::<dyn ConstantAttr>(&*attr)?.as_const_val(ctx)? {
        ConstantValue::UInt(n) => Some(n),
        _ => None,
    }
}

pub(super) fn word(ctx: &Context, value: Value) -> Option<Value> {
    let cast = value.defining_op()?.as_op::<CastOp>(ctx)?;
    let source = cast.input(ctx);
    (value.is_unsigned_int(ctx)
        && value.is_int_of_width(ctx, 64)
        && source.is_unsigned_int(ctx)
        && source.is_int_of_width(ctx, 32))
    .then_some(source)
}

struct Pair {
    low: Value,
    high: Value,
}

impl Pair {
    fn packed(ctx: &Context, value: Value) -> Option<Self> {
        let join = value.defining_op()?.as_op::<BitwiseOrOp>(ctx)?;
        let left = join.lhs(ctx);
        let right = join.rhs(ctx);
        [(left, right), (right, left)]
            .into_iter()
            .find_map(|(low, high)| {
                let shift = high.defining_op()?.as_op::<ShiftLeftOp>(ctx)?;
                (literal(ctx, shift.rhs(ctx)) == Some(32)).then_some(())?;
                Some(Self {
                    low: word(ctx, low)?,
                    high: word(ctx, shift.lhs(ctx))?,
                })
            })
    }
}

pub(super) fn constant(ctx: &mut Context, kind: UIntKind, value: u64) -> ConstantOp {
    let attr = ConstantValue::UInt(value).as_attribute(ctx, ElemType::UInt(kind));
    ConstantOp::new(
        ctx,
        attr.downcast::<IntegerAttr>().expect("unsigned integer"),
    )
}

impl Fold {
    fn of(ctx: &Context, op: Ptr<Operation>) -> Option<Self> {
        if let Some(shift) = op.as_op::<ShiftRightOp>(ctx) {
            word(ctx, shift.lhs(ctx))?;
            (32..64)
                .contains(&literal(ctx, shift.rhs(ctx))?)
                .then_some(Self::Zero)
        } else if let Some(cast) = op.as_op::<CastOp>(ctx) {
            let output = cast.get_result(ctx);
            (output.is_unsigned_int(ctx) && output.is_int_of_width(ctx, 32)).then_some(())?;
            let value = cast.input(ctx);
            let source = word(ctx, value)
                .or_else(|| Some(Pair::packed(ctx, value)?.low))
                .or_else(|| {
                    let shift = value.defining_op()?.as_op::<ShiftRightOp>(ctx)?;
                    (literal(ctx, shift.rhs(ctx)) == Some(32)).then_some(())?;
                    Some(Pair::packed(ctx, shift.lhs(ctx))?.high)
                })?;
            (source.get_type(ctx) == output.get_type(ctx)).then_some(Self::Word(source))
        } else {
            let (value, divisor) = if let Some(div) = op.as_op::<UDivOp>(ctx) {
                (div.lhs(ctx), div.rhs(ctx))
            } else {
                let rem = op.as_op::<URemOp>(ctx)?;
                (rem.lhs(ctx), rem.rhs(ctx))
            };
            (value.is_unsigned_int(ctx)
                && (value.is_int_of_width(ctx, 32) || value.is_int_of_width(ctx, 64)))
            .then_some(())?;
            let n = literal(ctx, divisor)?;
            (n > 1 && n.is_power_of_two()).then(|| match op.is_op::<UDivOp>(ctx) {
                true => Self::Binary(Binary::Shift, value, n.trailing_zeros().into()),
                false => Self::Binary(Binary::Mask, value, n - 1),
            })
        }
    }
}

impl MatchRewrite for Unsigned {
    fn r#match(&mut self, ctx: &Context, op: Ptr<Operation>) -> bool {
        Fold::of(ctx, op).is_some()
    }

    fn rewrite(
        &mut self,
        ctx: &mut Context,
        rewriter: &mut MatchRewriter,
        op: Ptr<Operation>,
    ) -> Result<()> {
        match Fold::of(ctx, op) {
            Some(Fold::Zero) => {
                let zero = constant(ctx, UIntKind::U64, 0);
                rewriter.insert_op(ctx, &zero);
                rewriter.replace_operation(ctx, op, zero.get_operation());
                ZEROS.fetch_add(1, Ordering::Relaxed);
            }
            Some(Fold::Word(source)) => {
                rewriter.replace_operation_with_values(ctx, op, vec![source]);
                WORDS.fetch_add(1, Ordering::Relaxed);
            }
            Some(Fold::Binary(binary, value, n)) => {
                let kind = match value.is_int_of_width(ctx, 32) {
                    true => UIntKind::U32,
                    false => UIntKind::U64,
                };
                let constant = constant(ctx, kind, n);
                rewriter.insert_op(ctx, &constant);
                let operand = constant.get_result(ctx);
                let result = match binary {
                    Binary::Shift => {
                        let shift = ShiftRightOp::new(ctx, value, operand);
                        rewriter.insert_op(ctx, &shift);
                        SHIFTS.fetch_add(1, Ordering::Relaxed);
                        shift.get_operation()
                    }
                    Binary::Mask => {
                        let mask = BitwiseAndOp::new(ctx, value, operand);
                        rewriter.insert_op(ctx, &mask);
                        MASKS.fetch_add(1, Ordering::Relaxed);
                        mask.get_operation()
                    }
                };
                rewriter.replace_operation(ctx, op, result);
            }
            None => (),
        }
        Ok(())
    }
}
