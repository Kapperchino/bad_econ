# bad_econ_schedule

Orders GPU launches by the bytes they touch, so that launches which do not disturb each other can run at the same time. The patched GPU crates in `vendor/` use it. The economy does not. The order of stages in a simulated day belongs to [bad_econ_core](../core/README.md).

## How launches are ordered

A `Touch` says that a launch reads, writes or settles a `Span`, a range of bytes in one buffer. `Levels::place` takes all touches of a launch and returns its `Level`, which is one past the highest level of any earlier launch it conflicts with. Launches on the same level can run together.

- Two touches conflict only if their spans overlap in the same buffer.
- Reads do not conflict with each other. A write conflicts with every other touch.
- A settle is a write whose values are known before the launch. Two settles of the same span do not conflict when their constants agree.
- `ConstantBuffers::write` makes a settle when the constants of a buffer are known, and a plain write otherwise.
- Place launches in the order they were submitted. Call `clear` once everything placed so far has been waited for.

## Where it is used

| Crate | For |
| --- | --- |
| `vendor/cubecl-metal` | Launches on Apple GPUs. |
| `vendor/cubecl-wgpu` | Launches on Vulkan and the other `wgpu` backends. |
| `vendor/cubecl-opt` | Finds the constants a kernel writes, in `src/analyses/constant_writes.rs`. |

## Tests

`tests/orders.rs` checks random launches and a recorded day, `tests/day.txt`. `tests/constant_writes.rs` and `tests/pointer_offsets.rs` test the passes in `vendor/cubecl-opt`.
