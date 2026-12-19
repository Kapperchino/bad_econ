use bad_econ_schedule::{Constant, Span, Touch};
use cubecl_ir::{
    AddressType, Scope,
    attributes::BufferIOAttr,
    dialect::memory::{IndexOp, LoadOp, StoreOp},
    settings::{Dim3, ExecutionMode, KernelSettings},
    types::scalar::IndexType,
};
use cubecl_opt::analyses::constant_writes::{constant_writes, touch};
use pliron::{
    builtin::{
        attributes::IntegerAttr,
        ops::ConstantOp,
        types::{IntegerType, Signedness},
    },
    utils::apint::{APInt, bw},
    value::Value,
};

const SPAN: Span = Span {
    buffer: 7,
    start: 0,
    end: 64,
};

fn kernel() -> Scope {
    Scope::root(KernelSettings::new(
        Dim3 { x: 1, y: 1, z: 1 },
        ExecutionMode::Checked,
        AddressType::U32,
    ))
}

fn words(scope: &Scope) -> Value {
    let word = IntegerType::get(scope.ctx_mut(), 32, Signedness::Unsigned);
    scope.global(0, None, word.into())
}

fn word(scope: &Scope, value: u32) -> Value {
    let ty = IntegerType::get(scope.ctx_mut(), 32, Signedness::Unsigned);
    let attribute = IntegerAttr::new(ty, APInt::from_u32(value, bw(32)));
    let constant = ConstantOp::new(scope.ctx_mut(), Box::new(attribute));
    scope.register_with_result(&constant)
}

fn place(scope: &Scope, buffer: Value, index: Value) -> Value {
    let place = IndexOp::new(scope.ctx_mut(), buffer, index, None);
    scope.register_with_result(&place)
}

fn store(scope: &Scope, place: Value, value: Value) {
    let store = StoreOp::new(scope.ctx_mut(), place, value);
    scope.register(&store);
}

fn store_word(scope: &Scope, buffer: Value, index: usize, value: u32) {
    let place = place(scope, buffer, scope.const_usize(index));
    store(scope, place, word(scope, value));
}

fn load(scope: &Scope, buffer: Value) -> Value {
    let place = place(scope, buffer, scope.const_usize(0));
    let load = LoadOp::new(scope.ctx_mut(), place);
    scope.register_with_result(&load)
}

fn written(scope: &Scope) -> Option<Touch> {
    touch(&constant_writes(scope), 0, BufferIOAttr::WriteOnly, SPAN)
}

#[test]
fn constants_at_fixed_words_settle() {
    let scope = kernel();
    let buffer = words(&scope);
    store_word(&scope, buffer, 2, 4);
    store_word(&scope, buffer, 1, 2);
    store_word(&scope, buffer, 2, 4);
    let expected = [
        Constant { word: 1, value: 2 },
        Constant { word: 2, value: 4 },
    ];
    assert_eq!(
        written(&scope),
        Some(Touch::settle(SPAN, expected.into_iter().collect()))
    );
}

#[test]
fn two_values_for_one_word_stay_a_write() {
    let scope = kernel();
    let buffer = words(&scope);
    store_word(&scope, buffer, 1, 2);
    store_word(&scope, buffer, 1, 3);
    assert_eq!(written(&scope), Some(Touch::write(SPAN)));
}

#[test]
fn a_value_read_from_memory_stays_a_write() {
    let scope = kernel();
    let buffer = words(&scope);
    let value = load(&scope, buffer);
    let place = place(&scope, buffer, scope.const_usize(1));
    store(&scope, place, value);
    assert_eq!(written(&scope), Some(Touch::write(SPAN)));
}

#[test]
fn a_place_known_only_at_run_time_stays_a_write() {
    let scope = kernel();
    let buffer = words(&scope);
    let index_ty = IndexType::get(scope.ctx_mut()).to_handle();
    let indices = scope.global(1, None, index_ty);
    let place = place(&scope, buffer, load(&scope, indices));
    store(&scope, place, word(&scope, 1));
    assert_eq!(written(&scope), Some(Touch::write(SPAN)));
}

#[test]
fn only_write_only_buffers_settle() {
    let scope = kernel();
    let buffer = words(&scope);
    store_word(&scope, buffer, 1, 2);
    let constants = constant_writes(&scope);
    let used = |io| touch(&constants, 0, io, SPAN);
    assert_eq!(used(BufferIOAttr::ReadWrite), Some(Touch::write(SPAN)));
    assert_eq!(used(BufferIOAttr::ReadOnly), Some(Touch::read(SPAN)));
    assert_eq!(used(BufferIOAttr::Dead), None);
}
