//! Control-flow unaware common subexpression elimination. Useful for applying to structured
//! control flow representation that can't lower (i.e. for C++). May also be useful as a quick
//! "first-pass" to reduce the graph complexity before lowering to a CFG.
//!
//! Uses a scoped model where expressions are never hoisted, but fully redundant expressions are
//! eliminated. Only works for single-block regions, and will return an error if there are any
//! multi-block regions. The logic isn't complex enough to handle them properly.

mod motion;
mod stores;
pub use motion::StructuredMotion;

use alloc::string::{String, ToString};
use core::fmt::{self, Formatter};
use core::hash::{Hash, Hasher};
use core::sync::atomic::{AtomicUsize, Ordering};
use itertools::Itertools;

use cubecl_ir::{
    dialect::{
        bitwise::{BitwiseAndOp, BitwiseOrOp, BitwiseXorOp},
        cmp::{UMaxOp, UMinOp},
        math::{IAddOp, IMulOp, UMulHiOp},
    },
    interfaces::{TypedExt, memory_slot::MemoryValue, side_effects::MemoryEffectsOp},
    prelude::{Rewriter as _, *},
};
use derive_more::{Eq, PartialEq};
use pliron::{
    attribute::AttributeDict,
    graph::ControlFlowGraph,
    irbuild::listener::DummyListener,
    linked_list::ContainsLinkedList,
    op::OpId,
    opts::dce::SideEffects,
    printable::{Printable, State},
    verify_err,
};
use thiserror::Error;

use crate::{
    analyses::{alias_analysis::default_memory_ssa, memory_ssa::MemorySSA},
    scoped_map::ScopedMap,
};

#[derive(Clone, PartialEq, Eq)]
struct ExpressionKey {
    op_id: OpId,
    operands: Vec<Value>,
    attributes: AttributeDict,
    result_types: Vec<TypeHandle>,
    mem_value: Option<MemoryValue>,
}

impl Hash for ExpressionKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.op_id.hash(state);
        self.operands.hash(state);
        self.attributes.hash(state);
        self.result_types.hash(state);
        self.mem_value.hash(state);
    }
}

static UNCHANGED_STORES: AtomicUsize = AtomicUsize::new(0);
static COMMUTED: AtomicUsize = AtomicUsize::new(0);

impl ExpressionKey {
    fn commuted(
        &mut self,
        ctx: &Context,
        op: Ptr<Operation>,
        expressions: &Expressions,
    ) -> Option<Ptr<Operation>> {
        (self.operands.len() == 2
            && self.operands[0].is_int(ctx)
            && self.operands[0] != self.operands[1]
            && (op.is_op::<IAddOp>(ctx)
                || op.is_op::<IMulOp>(ctx)
                || op.is_op::<UMulHiOp>(ctx)
                || op.is_op::<BitwiseAndOp>(ctx)
                || op.is_op::<BitwiseOrOp>(ctx)
                || op.is_op::<BitwiseXorOp>(ctx)
                || op.is_op::<UMaxOp>(ctx)
                || op.is_op::<UMinOp>(ctx)))
        .then_some(())?;
        self.operands.swap(0, 1);
        let existing = expressions.get(self).copied();
        self.operands.swap(0, 1);
        existing
    }

    pub fn new(ctx: &Context, op: Ptr<Operation>, mem_value: Option<MemoryValue>) -> Self {
        let op_id = op.dyn_op(ctx).get_opid();
        let operands = op.operands(ctx);
        let attributes = op.deref(ctx).attributes.clone_skip_outlined(ctx);
        let result_types = op.deref(ctx).result_types().collect();
        Self {
            op_id,
            operands,
            attributes,
            result_types,
            mem_value,
        }
    }
}

impl Printable for ExpressionKey {
    fn fmt(&self, ctx: &Context, _state: &State, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "expression<{}, operands: [{}], attributes: [{}]>",
            self.op_id.disp(ctx),
            self.operands.iter().map(|it| it.disp(ctx)).join(", "),
            self.attributes.disp(ctx)
        )
    }
}

type Expressions = ScopedMap<ExpressionKey, Ptr<Operation>>;
type Rewriter = IRRewriter<DummyListener>;

#[derive(Error, Debug)]
pub enum SimpleCSEError {
    #[error("Encountered multi-block region op {_0}. This is not supported for simple CSE.")]
    MultiBlockRegion(String),
}

#[derive(Default)]
pub struct SimpleCSEPass {
    with_memory_ssa: bool,
}

impl SimpleCSEPass {
    pub fn counts() -> [(&'static str, usize); 2] {
        [
            (
                "commuted_integer_expression",
                COMMUTED.load(Ordering::Relaxed),
            ),
            (
                "unchanged_local_store",
                UNCHANGED_STORES.load(Ordering::Relaxed),
            ),
        ]
    }

    /// Run without `MemorySSA`, should be used before [`Mem2Reg`](crate::passes::mem2reg::Mem2RegPass)
    /// if the pass is run again afterwards.
    pub fn without_memory() -> Self {
        Self {
            with_memory_ssa: false,
        }
    }

    /// Run with `MemorySSA`, should be run after [`Mem2Reg`](crate::passes::mem2reg::Mem2RegPass)
    /// to eliminate local loads/stores if there are multiple runs, and should always be used if
    /// the pass is only run once.
    pub fn with_memory() -> Self {
        Self {
            with_memory_ssa: true,
        }
    }
}

#[pass_name]
impl Pass for SimpleCSEPass {
    fn run(
        &mut self,
        op: Ptr<Operation>,
        ctx: &mut Context,
        analyses: &mut AnalysisManager,
    ) -> Result<PassResult> {
        let mut res = PassResult::default();
        let mut rewriter = Rewriter::default();
        let mut expressions = ScopedMap::new();

        if self.with_memory_ssa {
            let mut memory_ssa = default_memory_ssa(ctx, op, analyses)?;
            res.ir_changed |= cse_op(ctx, op, &mut rewriter, &mut expressions, &mut memory_ssa)?;
            let removed = stores::eliminate(ctx, op, &mut rewriter);
            if removed > 0 {
                UNCHANGED_STORES.fetch_add(removed, Ordering::Relaxed);
                res.ir_changed |= IRStatus::Changed;
            }
        } else {
            let mut memory_ssa = MemorySSA::empty(op);
            res.ir_changed |= cse_op(ctx, op, &mut rewriter, &mut expressions, &mut memory_ssa)?;
        }

        Ok(res)
    }
}

fn cse_op(
    ctx: &mut Context,
    op: Ptr<Operation>,
    rewriter: &mut Rewriter,
    expressions: &mut Expressions,
    memory_ssa: &mut MemorySSA,
) -> Result<IRStatus> {
    if let Ok(mem_value) = can_eliminate(ctx, op, memory_ssa) {
        let mut key = ExpressionKey::new(ctx, op, mem_value);
        let existing = expressions.get(&key).copied().or_else(|| {
            key.commuted(ctx, op, expressions).inspect(|_| {
                COMMUTED.fetch_add(1, Ordering::Relaxed);
            })
        });
        if let Some(existing) = existing {
            rewriter.replace_operation(ctx, op, existing);
            return Ok(IRStatus::Changed);
        } else {
            expressions.insert(key, op);
            return Ok(IRStatus::Unchanged);
        }
    }

    let mut status = IRStatus::Unchanged;
    let regions = op.deref(ctx).regions().collect::<Vec<_>>();
    for region in regions {
        if region.deref(ctx).iter(ctx).count() > 1 {
            verify_err!(
                op.deref(ctx).loc(),
                SimpleCSEError::MultiBlockRegion(op.disp(ctx).to_string())
            )?;
        }
        expressions.push_scope();

        let block = region.entry_node(ctx).unwrap();
        let ops = block.deref(ctx).iter(ctx).collect::<Vec<_>>();
        for op in ops {
            status |= cse_op(ctx, op, rewriter, expressions, memory_ssa)?;
        }

        expressions.pop_scope();
    }
    Ok(status)
}

fn can_eliminate(
    ctx: &Context,
    op: Ptr<Operation>,
    memory_ssa: &mut MemorySSA,
) -> core::result::Result<Option<MemoryValue>, ()> {
    if op.deref(ctx).num_regions() > 0 {
        return Err(());
    }
    let dyn_op = op.dyn_op(ctx);
    if op_cast::<dyn SideEffects>(&*dyn_op).is_none_or(|effects| effects.has_side_effects(ctx)) {
        return Err(());
    }
    let Some(effects) = op_cast::<dyn MemoryEffectsOp>(&*dyn_op) else {
        return Err(());
    };
    if effects.has_effects(ctx) {
        match memory_ssa.optimized_use(ctx, op) {
            Some(value) => Ok(Some(value)),
            None => Err(()),
        }
    } else {
        Ok(None)
    }
}
