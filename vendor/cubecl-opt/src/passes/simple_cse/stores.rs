use super::Rewriter;
use cubecl_common::collections::HashMap;
use cubecl_ir::{
    AddressSpace,
    dialect::memory::{IndexOp, LoadOp, StoreOp},
    prelude::{Rewriter as _, *},
    types::PointerType,
};
use pliron::{
    linked_list::ContainsLinkedList,
    opts::{dce::SideEffects, mem2reg::PromotableAllocationInterface},
};

fn local_array(ctx: &Context, ptr: Value) -> Option<Value> {
    let base = ptr.defining_op()?.as_op::<IndexOp>(ctx)?.base(ctx);
    let ty = base.get_type(ctx).deref(ctx);
    (ty.downcast_ref::<PointerType>()?.address_space == AddressSpace::Local
        && op_cast::<dyn PromotableAllocationInterface>(&*base.defining_op()?.dyn_op(ctx))
            .is_some())
    .then_some(base)
}

struct Element {
    ptr: Value,
    value: Value,
}

#[derive(Default)]
struct Contents {
    arrays: HashMap<Value, Element>,
}

impl Contents {
    fn redundant(&mut self, ctx: &Context, op: Ptr<Operation>) -> bool {
        match op.as_op::<StoreOp>(ctx) {
            Some(store) if let Some(array) = local_array(ctx, store.ptr(ctx)) => {
                let ptr = store.ptr(ctx);
                let value = store.value(ctx);
                self.arrays
                    .insert(array, Element { ptr, value })
                    .is_some_and(|old| old.ptr == ptr && old.value == value)
            }
            _ => {
                if let Some(load) = op.as_op::<LoadOp>(ctx)
                    && let Some(array) = local_array(ctx, load.ptr(ctx))
                {
                    self.arrays.insert(
                        array,
                        Element {
                            ptr: load.ptr(ctx),
                            value: load.get_result(ctx),
                        },
                    );
                } else if op.deref(ctx).num_regions() != 0
                    || op_cast::<dyn SideEffects>(&*op.dyn_op(ctx))
                        .is_none_or(|effects| effects.has_side_effects(ctx))
                {
                    self.arrays.clear();
                }
                false
            }
        }
    }
}

pub(super) fn eliminate(ctx: &mut Context, op: Ptr<Operation>, rewriter: &mut Rewriter) -> usize {
    let mut removed = 0;
    let blocks = op
        .regions(ctx)
        .into_iter()
        .flat_map(|region| region.deref(ctx).iter(ctx).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    for block in blocks {
        let mut contents = Contents::default();
        let ops = block.deref(ctx).iter(ctx).collect::<Vec<_>>();
        for child in ops {
            if contents.redundant(ctx, child) {
                rewriter.erase_operation(ctx, child);
                removed += 1;
            } else if child.deref(ctx).num_regions() > 0 {
                removed += eliminate(ctx, child, rewriter);
            }
        }
    }
    removed
}
