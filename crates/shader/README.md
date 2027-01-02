# Naga shader generation

The engine generates Metal Shading Language for four standalone operations. Each has one Rust implementation. The same system body supplies both the Naga instructions and the CubeCL fallback.

| Operation | What it exercises |
| --- | --- |
| [Clear a buffer](../compute/src/gpu/clear.rs) | A fixed choice between filling the whole buffer and preserving a range |
| [Copy contiguous words](../compute/src/gpu/tensor.rs) | Separate input and output buffers, offsets and bounds |
| [Count tiles](../core/src/operator/rows.rs) | Nested arguments, helper methods and an indirect dispatch record |
| [Prefix sums](../core/src/operator/prefix.rs) | Two-word addition, shared memory, barriers and carry propagation |

## How it works

The [system macro](../macros/src/shader.rs) recognizes `#[shader]` on a `#[system(threads)]` function with a concrete `Config<T>` and `Members`. Derive `ShaderInput` on the settings and any nested records. A fixed field selects a variant. A word or buffer field selects a runtime binding. Methods on a settings type can be lowered by marking their `#[calculation]` implementation with `#[shader]`.

The macro emits calls to the [instruction builder](src/lib.rs). It handles word arithmetic, comparisons, conditional statements, fixed choices, and the engine operations used by the four systems above. [Scan expansion](src/scan.rs) specializes the tree to the workgroup width. Every participant writes an initial value, including zero for an unused position. Barriers separate the levels of the tree.

[Naga](https://docs.rs/naga/30.0.1/naga/) validates the module, determines which buffers the entry point reads and writes, and emits Metal 3 source. Buffer reads outside the bound range yield zero and out-of-range stores are skipped.

The [Metal adapter](src/metal.rs) fits the entry point to the runtime. It moves fixed-size threadgroup arrays inside the kernel, since the supplied-source path allocates no dynamic threadgroup memory. It combines Naga's buffer byte lengths and the scalar words into the final Metal binding. Both the word layout and the Metal signature matter when upgrading Naga.

The [launcher](../compute/src/system/shader.rs) caches each system by workgroup width and fixed inputs. The runtime pipeline key includes the generated source digest. A new buffer, scalar value or row count can reuse the existing shader. No profiling history or timing measurements enter selection.

## Coverage and fallback

This path runs on native Metal for direct, single-part dispatch with a power-of-two workgroup of up to 256 threads and up to 65,535 groups. The buffers must be plain, nonempty word buffers with matching declared and bound lengths that fit in a 32-bit byte count.

Other devices, unmarked systems, larger grids, indirect dispatches, persistent workgroups, fused programs and instanced launches use CubeCL. A failure to validate or translate a Naga module also selects CubeCL before submission. A driver error after submission propagates through the runtime. The engine never resubmits a failing write automatically.

The simulation API and scheduler remain unchanged. The compiler still uses CubeCL expansion to collect scheduler information. The engine shares CubeCL's existing allocation, submission, pipeline cache and readback paths.

## GPU verification

Run these commands on a Metal 3 Mac.

```sh
cargo gpu-test -p bad_econ_compute -p bad_econ_core --lib -- naga_ filtered_tiles tick_prefixes_carry
cargo check --locked --workspace --all-targets
```

The comparison tests check which compiler actually launched each system. They run a direct dispatch and the same operation with one explicit partition to exercise the CubeCL fallback. The scan checks cover 32, 64, 128 and 256 threads, including partial groups and wide carries. The filtered-row test consumes the indirect dispatch record on the GPU.

## Replay on Apple M5 Pro

The first release run with this backend used the ranked-wallet feature, one billion people in one million groups, a workgroup width of 64, four warmup days, a priming window and two measured 20-day trials. The earlier build at `e616034c` used the same settings. The measurements come from separate runs on the same device.

| Build | Mean ms/day | Median ms/day | Peak in use GB |
| --- | ---: | ---: | ---: |
| CubeCL at `e616034c` | 697.155 | 716.763 | 7.725 |
| Naga for four operations | 700.720 | 718.473 | 7.725 |

The measured mean increased by 3.565 ms/day (0.51%). Both trials matched the earlier build on starting state, audit schedule, phase order, event counts, frontier depths and final state. The day-24 hash was `f7d9260ea7118c373a13d3d0199747a6dce5aefc5d4909ff475c17eeea75a518`. See the [ranked replay commands](../../examples/distributed-wallets.md#reproduction) to repeat the comparison with the feature enabled on both revisions.
