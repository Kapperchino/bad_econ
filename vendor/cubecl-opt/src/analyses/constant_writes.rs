use alloc::{collections::BTreeMap, vec::Vec};

use bad_econ_schedule::{Constant, ConstantBuffers, Constants, Span, Touch};
use cubecl_ir::{
    AddressSpace, ConstantValue, Scope,
    attributes::BufferIOAttr,
    dialect::{
        general::CastOp,
        math::IAddOp,
        memory::{IndexOp, StoreOp},
        vector::{CompositeConstructOp, CompositeExtractOp},
    },
    interfaces::{ConstantAttr, TypedExt},
    prelude::*,
    types::PointerType,
};
use pliron::{
    attribute::attr_cast,
    builtin::{op_interfaces::OneResultInterface, ops::ConstantOp},
    r#type::Typed,
    value::Value,
};

const WORD_BITS: usize = 32;

pub fn constant_writes(scope: &Scope) -> ConstantBuffers {
    let ctx = scope.ctx();
    let entry = scope.state().entry_func.get_entry_block(ctx);
    entry
        .deref(ctx)
        .arguments()
        .filter_map(|argument| Some((buffer(ctx, argument)?, steady(ctx, argument)?)))
        .collect()
}

pub fn touch(
    constants: &ConstantBuffers,
    buffer: usize,
    io: BufferIOAttr,
    span: Span,
) -> Option<Touch> {
    match io {
        BufferIOAttr::Dead => None,
        BufferIOAttr::ReadOnly => Some(Touch::read(span)),
        BufferIOAttr::WriteOnly => Some(constants.write(buffer, span)),
        BufferIOAttr::ReadWrite => Some(Touch::write(span)),
    }
}

fn buffer(ctx: &Context, pointer: Value) -> Option<usize> {
    match pointer
        .get_type(ctx)
        .deref(ctx)
        .downcast_ref::<PointerType>()?
        .address_space
    {
        AddressSpace::Global(buffer) => Some(buffer),
        _ => None,
    }
}

fn steady(ctx: &Context, root: Value) -> Option<Constants> {
    let writes = writes(ctx, root, root)?;
    let words = writes
        .iter()
        .map(|write| (write.word, write.value))
        .collect::<BTreeMap<_, _>>();
    let agreed = writes
        .iter()
        .all(|write| words.get(&write.word) == Some(&write.value));
    (agreed && !words.is_empty()).then(|| {
        words
            .into_iter()
            .map(|(word, value)| Constant { word, value })
            .collect()
    })
}

fn writes(ctx: &Context, root: Value, holder: Value) -> Option<Vec<Constant>> {
    holder
        .uses(ctx)
        .into_iter()
        .map(|used| {
            let user = used.user_op();
            indexed(ctx, root, holder, user)
                .or_else(|| wrapped(ctx, root, user))
                .or_else(|| unwrapped(ctx, root, user))
        })
        .collect::<Option<Vec<_>>>()
        .map(|writes| writes.into_iter().flatten().collect())
}

fn indexed(
    ctx: &Context,
    root: Value,
    holder: Value,
    user: Ptr<Operation>,
) -> Option<Vec<Constant>> {
    let index = user.as_op::<IndexOp>(ctx)?;
    let place = index.get_result(ctx);
    match (index.base(ctx) == holder, buffer(ctx, holder) == buffer(ctx, root)) {
        (false, _) => None,
        (true, false) => Some(Vec::new()),
        (true, true) => {
            let word = constant(ctx, index.index(ctx))?;
            place
                .uses(ctx)
                .into_iter()
                .map(|used| {
                    let store = used.user_op().as_op::<StoreOp>(ctx)?;
                    let stored = store.value(ctx);
                    let ty = stored.get_type(ctx);
                    let whole = store.ptr(ctx) == place
                        && ty.is_unsigned_int(ctx)
                        && ty.size_bits(ctx) == WORD_BITS;
                    let value = whole.then(|| constant(ctx, stored))??;
                    Some(Constant { word, value })
                })
                .collect()
        }
    }
}

fn wrapped(ctx: &Context, root: Value, user: Ptr<Operation>) -> Option<Vec<Constant>> {
    writes(ctx, root, user.as_op::<CompositeConstructOp>(ctx)?.get_result(ctx))
}

fn unwrapped(ctx: &Context, root: Value, user: Ptr<Operation>) -> Option<Vec<Constant>> {
    let part = user.as_op::<CompositeExtractOp>(ctx)?.get_result(ctx);
    match is_count(ctx, part) {
        true => Some(Vec::new()),
        false => writes(ctx, root, part),
    }
}

fn is_count(ctx: &Context, value: Value) -> bool {
    let ty = value.get_type(ctx);
    ty.is_index(ctx) || (ty.is_unsigned_int(ctx) && ty.size_bits(ctx) == WORD_BITS)
}

fn constant(ctx: &Context, value: Value) -> Option<u32> {
    let definition = value.defining_op()?;
    literal(ctx, definition)
        .or_else(|| {
            let cast = definition.as_op::<CastOp>(ctx)?;
            is_count(ctx, value).then(|| constant(ctx, cast.input(ctx)))?
        })
        .or_else(|| {
            let sum = definition.as_op::<IAddOp>(ctx)?;
            is_count(ctx, value).then(|| {
                constant(ctx, sum.lhs(ctx))?.checked_add(constant(ctx, sum.rhs(ctx))?)
            })?
        })
        .or_else(|| {
            let part = definition.as_op::<CompositeExtractOp>(ctx)?;
            let whole = part.composite(ctx).defining_op()?;
            whole.as_op::<CompositeConstructOp>(ctx)?;
            let source = whole.deref(ctx).operands().nth(part.index(ctx).0)?;
            constant(ctx, source)
        })
}

fn literal(ctx: &Context, definition: Ptr<Operation>) -> Option<u32> {
    let constant = definition.as_op::<ConstantOp>(ctx)?;
    let ty = constant.get_result(ctx).get_type(ctx);
    let attribute = constant.get_value(ctx);
    let literal = attr_cast::<dyn ConstantAttr>(&*attribute)?;
    (ty.is_index(ctx) || ty.is_unsigned_int(ctx) || ty.is_signed_int(ctx))
        .then(|| literal.as_const_val(ctx))
        .flatten()
        .and_then(|value| match value {
            ConstantValue::UInt(value) => u32::try_from(value).ok(),
            ConstantValue::Int(value) => u32::try_from(value).ok(),
            _ => None,
        })
}
