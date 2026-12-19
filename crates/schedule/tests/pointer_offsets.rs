use cubecl_opt::{
    analyses::dataflow_solver::pre::{AnticipatedMode, InsertMode},
    passes::pre::run_pre,
};
use pliron::{
    context::Context,
    irfmt::parsers::spaced,
    operation::{Operation, verify_operation},
    parsable::parse_from_str,
    printable::Printable,
    result::ExpectOk,
};

const KERNEL: &str = r#"
builtin.func @f: builtin.function <(
    cube.bool, builtin.integer ui32, builtin.integer ui32,
    cube.ptr <cube.runtime_array [builtin.integer ui32], Global<0>>,
    cube.ptr <builtin.integer ui32, Global<1>>
) -> ()> [] {
  ^entry(
    chosen: cube.bool, row: builtin.integer ui32, value: builtin.integer ui32,
    buffer: cube.ptr <cube.runtime_array [builtin.integer ui32], Global<0>>,
    output: cube.ptr <builtin.integer ui32, Global<1>>
  ):
    never = cmp.u_less_than (row, row) [] []:
        <(builtin.integer ui32, builtin.integer ui32) -> (cube.bool)>;
    stored = scf.if never : builtin.integer ui32 then {
      ^unreachable():
        branch.yield (value)
    } else {
      ^always():
        field = builtin.constant <builtin.integer <5: ui32>> : builtin.integer ui32;
        word = math.i_mul (field, row) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        at = cube.cast (word) [] []: <(builtin.integer ui32) -> (cube.index)>;
        place = memory.index buffer[at] : cube.ptr <builtin.integer ui32, Global<0>>;
        memory.store (place, value) [] []:
            <(cube.ptr <builtin.integer ui32, Global<0>>, builtin.integer ui32) -> ()>;
        branch.yield (value)
    };
    loaded = scf.if chosen : builtin.integer ui32 then {
      ^then():
        near_field = builtin.constant <builtin.integer <5: ui32>> : builtin.integer ui32;
        near_word = math.i_mul (near_field, row) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        near_at = cube.cast (near_word) [] []: <(builtin.integer ui32) -> (cube.index)>;
        near = memory.index buffer[near_at] : cube.ptr <builtin.integer ui32, Global<0>>;
        seen = memory.load (near) [] []:
            <(cube.ptr <builtin.integer ui32, Global<0>>) -> (builtin.integer ui32)>;
        memory.store (output, seen) [] []:
            <(cube.ptr <builtin.integer ui32, Global<1>>, builtin.integer ui32) -> ()>;
        branch.yield (value)
    } else {
      ^else():
        far_field = builtin.constant <builtin.integer <5: ui32>> : builtin.integer ui32;
        far_word = math.i_mul (far_field, row) [] []:
            <(builtin.integer ui32, builtin.integer ui32) -> (builtin.integer ui32)>;
        far_at = cube.cast (far_word) [] []: <(builtin.integer ui32) -> (cube.index)>;
        far = memory.index buffer[far_at] : cube.ptr <builtin.integer ui32, Global<0>>;
        read = memory.load (far) [] []:
            <(cube.ptr <builtin.integer ui32, Global<0>>) -> (builtin.integer ui32)>;
        memory.store (output, read) [] []:
            <(cube.ptr <builtin.integer ui32, Global<1>>, builtin.integer ui32) -> ()>;
        branch.yield (value)
    };
    branch.return
}
"#;

#[test]
fn a_moved_load_recomputes_its_pointer() {
    let ctx = &mut Context::new();
    let kernel = parse_from_str(spaced(Operation::top_level_parser()), ctx, KERNEL).expect_ok(ctx);
    verify_operation(kernel, ctx).expect_ok(ctx);
    run_pre(
        ctx,
        kernel,
        AnticipatedMode::Speculative,
        InsertMode::Sparse,
    )
    .expect_ok(ctx);
    verify_operation(kernel, ctx).expect_ok(ctx);
    let text = kernel.disp(ctx).to_string();
    assert_eq!(text.matches("memory.load").count(), 1, "{text}");
    assert!(
        text.lines()
            .filter(|line| line.contains("scf.if"))
            .all(|line| !line.contains("cube.ptr")),
        "{text}"
    );
}
