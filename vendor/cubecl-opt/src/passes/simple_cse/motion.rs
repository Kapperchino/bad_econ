use super::{ExpressionKey, Expressions, Rewriter};
use crate::passes::unsigned::literal;
use core::sync::atomic::{AtomicUsize, Ordering};
use cubecl_ir::{
    dialect::{
        bitwise::{BitwiseAndOp, BitwiseOrOp, BitwiseXorOp, ShiftRightOp},
        branch,
        cmp::{UMaxOp, UMinOp},
        general::CastOp,
        math::{IAddOp, IMulOp, ISubOp, UDivOp, UMulHiOp, URemOp},
        scf,
    },
    interfaces::TypedExt,
    prelude::{Rewriter as _, *},
};
use pliron::{basic_block::BasicBlock, builtin::ops::ConstantOp, linked_list::ContainsLinkedList};

static LATER: AtomicUsize = AtomicUsize::new(0);
static COMMON: AtomicUsize = AtomicUsize::new(0);
static INVARIANT: AtomicUsize = AtomicUsize::new(0);

pub struct StructuredMotion;

impl StructuredMotion {
    pub fn counts() -> [(&'static str, usize); 3] {
        [
            (
                "branch_and_continuation_integer",
                LATER.load(Ordering::Relaxed),
            ),
            ("common_branch_integer", COMMON.load(Ordering::Relaxed)),
            ("loop_invariant_integer", INVARIANT.load(Ordering::Relaxed)),
        ]
    }
}

#[pass_name]
impl Pass for StructuredMotion {
    fn run(
        &mut self,
        root: Ptr<Operation>,
        ctx: &mut Context,
        _: &mut AnalysisManager,
    ) -> Result<PassResult> {
        let mut motion = Motion::default();
        motion.visit(ctx, root, &Expressions::new());
        Ok(motion.result)
    }
}

#[derive(Default)]
struct Motion {
    rewriter: Rewriter,
    result: PassResult,
}

fn operations(ctx: &Context, block: Ptr<BasicBlock>) -> Vec<Ptr<Operation>> {
    block.deref(ctx).iter(ctx).collect()
}

fn movable(ctx: &Context, op: Ptr<Operation>) -> bool {
    op.deref(ctx).get_num_results() == 1
        && op.result(ctx).is_unsigned_int(ctx)
        && !op.result(ctx).is_vector(ctx)
        && (op.is_op::<ConstantOp>(ctx)
            || op.is_op::<IAddOp>(ctx)
            || op.is_op::<ISubOp>(ctx)
            || op.is_op::<IMulOp>(ctx)
            || op.is_op::<UMulHiOp>(ctx)
            || op.is_op::<BitwiseAndOp>(ctx)
            || op.is_op::<BitwiseOrOp>(ctx)
            || op.is_op::<BitwiseXorOp>(ctx)
            || op.is_op::<UMaxOp>(ctx)
            || op.is_op::<UMinOp>(ctx)
            || (op.is_op::<CastOp>(ctx) && op.operand(ctx, 0).is_unsigned_int(ctx))
            || ((op.is_op::<UDivOp>(ctx) || op.is_op::<URemOp>(ctx))
                && literal(ctx, op.operand(ctx, 1)).is_some_and(|n| n > 0))
            || (op.is_op::<ShiftRightOp>(ctx)
                && literal(ctx, op.operand(ctx, 1))
                    .is_some_and(|n| n < op.result(ctx).size_bits(ctx) as u64)))
}

struct Site {
    anchor: Ptr<Operation>,
    outer: Vec<Ptr<BasicBlock>>,
    words: usize,
}

impl Site {
    fn new(ctx: &Context, anchor: Ptr<Operation>) -> Self {
        let outer = core::iter::successors(anchor.deref(ctx).get_parent_block(), |b| {
            b.deref(ctx).get_parent_block(ctx)
        })
        .collect();
        Self {
            anchor,
            outer,
            words: 0,
        }
    }

    fn lift(&mut self, ctx: &Context, op: Ptr<Operation>, counter: &AtomicUsize) -> Option<()> {
        let constant = op.is_op::<ConstantOp>(ctx);
        let words = if constant {
            0
        } else {
            op.result(ctx).size_bits(ctx).div_ceil(32) as usize
        };
        (self.words + words <= 8
            && op.operands(ctx).iter().all(|v| {
                v.get_parent_block(ctx)
                    .is_some_and(|b| self.outer.contains(&b))
            }))
        .then_some(())?;
        op.unlink(ctx);
        op.insert_before(ctx, self.anchor);
        self.words += words;
        if !constant {
            counter.fetch_add(1, Ordering::Relaxed);
        }
        Some(())
    }
}

fn branch(ctx: &Context, op: Ptr<Operation>) -> bool {
    op.is_op::<branch::IfOp>(ctx) || op.is_op::<scf::IfOp>(ctx)
}

fn matching(
    ctx: &Context,
    child: Ptr<Operation>,
    expressions: &Expressions,
) -> Option<Ptr<Operation>> {
    movable(ctx, child).then_some(())?;
    let mut key = ExpressionKey::new(ctx, child, None);
    expressions
        .get(&key)
        .copied()
        .or_else(|| key.commuted(ctx, child, expressions))
}

impl Motion {
    fn block(&mut self, ctx: &mut Context, block: Ptr<BasicBlock>) {
        let ops = operations(ctx, block);
        let first = ops
            .iter()
            .position(|&child| branch(ctx, child))
            .unwrap_or(ops.len());
        let mut future = Expressions::new();
        for (index, child) in ops.into_iter().enumerate().rev() {
            let regions = child.deref(ctx).num_regions();
            match regions {
                0 if index > first && movable(ctx, child) => {
                    future.insert(ExpressionKey::new(ctx, child, None), child);
                }
                0 => (),
                _ => self.visit(ctx, child, &future),
            }
        }
    }

    fn visit(&mut self, ctx: &mut Context, op: Ptr<Operation>, future: &Expressions) {
        let blocks = op
            .regions(ctx)
            .into_iter()
            .flat_map(|region| region.deref(ctx).iter(ctx).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        for &block in &blocks {
            self.block(ctx, block);
        }
        match blocks.as_slice() {
            arms if branch(ctx, op) => {
                let mut site = Site::new(ctx, op);
                if let [left, right] = arms {
                    self.factor(ctx, &mut site, *left, *right);
                }
                for &arm in arms {
                    for child in operations(ctx, arm) {
                        if matching(ctx, child, future).is_some()
                            && site.lift(ctx, child, &LATER).is_some()
                        {
                            self.result.ir_changed |= IRStatus::Changed;
                        }
                    }
                }
            }
            _ if op.is_op::<branch::RangeLoopOp>(ctx)
                || op.is_op::<branch::WhileOp>(ctx)
                || op.is_op::<scf::ForOp>(ctx)
                || op.is_op::<scf::WhileOp>(ctx) =>
            {
                let mut site = Site::new(ctx, op);
                for block in blocks {
                    for child in operations(ctx, block) {
                        if movable(ctx, child) && site.lift(ctx, child, &INVARIANT).is_some() {
                            self.result.ir_changed |= IRStatus::Changed;
                        }
                    }
                }
            }
            _ => (),
        }
    }

    fn factor(
        &mut self,
        ctx: &mut Context,
        site: &mut Site,
        left: Ptr<BasicBlock>,
        right: Ptr<BasicBlock>,
    ) {
        let mut available = Expressions::new();
        for child in operations(ctx, left)
            .into_iter()
            .filter(|&c| movable(ctx, c))
        {
            available.insert(ExpressionKey::new(ctx, child, None), child);
        }
        for child in operations(ctx, right) {
            if let Some(common) = matching(ctx, child, &available)
                && common.deref(ctx).get_parent_block() == Some(left)
                && site.lift(ctx, common, &COMMON).is_some()
            {
                self.rewriter.replace_operation(ctx, child, common);
                self.result.ir_changed |= IRStatus::Changed;
            }
        }
    }
}
