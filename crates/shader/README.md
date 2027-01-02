# Naga shader generation

The engine uses Naga for every compute kernel. The [runtime](../compute/src/runtime) owns contiguous buffers, dispatch grids, in-memory pipeline caches, readback and queue synchronization. macOS uses native Metal by default. The portable path hands Naga modules to wgpu.

## General kernels

The [device macros](../macros/src/kernel) expand Rust expressions, calls, branches, loops and iterators into [typed instructions](../compute/src/kernel/instruction.rs). The [general compiler](../compute/src/kernel/lower.rs) builds a Naga module directly. It resolves immutable bindings to expression handles and uses function locals for values that the kernel assigns. It preserves the order of loads, stores, atomics, barriers and subgroup operations across [nested blocks](../compute/src/kernel/lower/blocks.rs).

The [kernel interface](../compute/src/kernel/lower/interface.rs) binds the storage arrays in registration order. The last binding contains a base and length for each buffer, followed by integer words and the bit patterns of floating-point arguments. Storage reads outside a logical window yield zero and writes outside it are skipped. Naga also checks physical buffer bounds. General and specialized Metal shaders use the same [MSL adapter](src/metal.rs).

The [stage launcher](../compute/src/system/stage.rs) supports direct, indirect, persistent, partitioned and instanced execution. An instanced stage loads scalar values, offsets and lengths from its frame table. The compiler records which buffers a stage writes and rejects writes shared by multiple instances before dispatch.

The scheduler can use the [typed row program](../ir/src/row.rs) directly or observe the accesses made by the general compiler. Simulation code uses model and engine APIs in both cases.

## Standalone systems

The [system macro](../macros/src/shader.rs) recognizes a concrete `Config<T>` and `Members` on a `#[system(threads)]` function. Both compiler paths use the same function body.

| Operations observed in GPU tests | How they compile |
| --- | --- |
| [Copy words](../compute/src/gpu/tensor.rs), [write patches](../compute/src/parallel/columns.rs), [carry block totals](../compute/src/parallel/systems.rs) | Inferred word loads, arithmetic, bounds checks and stores |
| [Mark removals, mark and list survivors](../core/src/world/lifecycle.rs), [reseat rows](../core/src/world/partition.rs), [gather routes](../core/src/model/network.rs), [record stream counts](../core/src/stream/store.rs) | Inferred indexing, conditions and local values |
| [Clear words](../compute/src/gpu/clear.rs), [count tiles](../core/src/operator/rows.rs) | Fixed choices, nested arguments and calculation methods |
| [Scan blocks and flat buffers](../compute/src/parallel/systems.rs), [accumulate ticks](../core/src/operator/prefix.rs) | Workgroup scans, loops and carry propagation |
| [Measure and pack records](../compute/src/parallel/packing.rs), [find and pack sparse strips](../compute/src/parallel/sparse.rs) | Runtime loops with local counters and specialized layouts |
| [Copy columns](../compute/src/parallel/columns.rs) | Record fields, fixed column runs and unrolled word copies |

[Inference](../macros/src/shader/infer.rs) recognizes an initial binding of the config value, direct field access, a small set of word expressions and comparisons, local assignments and conditional statements. It checks the Rust type of every referenced field and its launch argument before binding. A wrapper with its own `get` method keeps its own semantics.

For more complex kernels, mark the function with `#[shader]`, derive `ShaderInput` on its settings and mark any supporting `#[calculation]` implementation with `#[shader]`. Use `ShaderRecord` for records with named `u32` and `bool` fields. The [lowering pass](../macros/src/shader/lower.rs) supports mutable word locals, compound assignment, short-circuit conditions, word-valued branches, `while` and half-open `for` ranges. An `#[unroll]` range must be known at shader generation time. Explicit shader code must use operations the builder supports.

## Model rules and fusion

Both standalone `#[model]` functions and update methods inside `#[model]` modules can use this path without shader or hardware annotations. The [model compiler](../macros/src/model/ir/row.rs) lowers the model's existing instructions and expressions to a [typed row program](../ir/src/row.rs). The table schema supplies the column types. Each expression refers to previously defined values, so a binding such as `previous` keeps its original value across a later write.

The [GPU test](../core/src/world/launch.rs) schedules two rules over a table of firms.

```rust
#[model]
fn award(firm: &mut Firm) {
    let previous = firm.score;
    if firm.wage > 12 {
        firm.score = firm.wage * 3 + previous;
    }
    firm.wage += previous;
}

#[model]
fn settle_award(firm: &mut Firm) {
    firm.wage = firm.wage + firm.score;
}
```

The [scheduler](../compute/src/system/trace.rs) uses the program's reads, writes, conditional stores and reference paths directly. It retains the same checks for independent outputs, derived rules and sparse refresh. An update that reads its own output cannot be skipped on the assumption that its other inputs have stayed the same. When source diagnostics are enabled, the engine traces general kernel expansion.

For an existing stage, the [launch plan](../core/src/world/launch/rows.rs) requires every rule to operate on the same rows and key domain. Fusion forwards the most recent value of each cell to later rules. The compiler shares identical expressions, simplifies arithmetic identities and emits only nodes needed for the final stores. In the example, `settle_award` sees both updates from `award`. The combined shader writes each output cell once.

### Supported model operations

| Input or operation | Behavior |
| --- | --- |
| Full-width `u32` and `u64` | Arithmetic, comparisons, bitwise operations and casts. The [Naga backend](src/rows.rs) loads wide values from the two-word table layout and splits them on write. |
| Mutable locals and branches | Pure expressions can use conditional selection. An omitted branch preserves the prior value. Division and remainder require a known nonzero word divisor. |
| Indexed columns | A `#[partitioned(row, key)]` rule can write the current key and use `key.index()`. A single-row rule can access fixed keys through `At::new`. |
| Fixed reductions | Half-open literal ranges with up to 64 total iterations can accumulate a row's indexed values in locals. The compiler expands the loop before generating the shader. |
| Relationships | A standalone rule can read from a second table through a direct `Ref<T>` with `targets.at(row.target).field()`. The shader checks the target row count, including when the buffer has spare capacity. Out-of-range reads yield zero. |

A single unsupported rule or layout sends the entire stage to the general compiler before any GPU write. Examples include signed inputs, checked wide compound updates, narrow storage, shared column storage, multiple related tables, general queries, filters, claims, past values, write observers and recording. A stage that mixes fixed-key and current-key rules also uses the general compiler because both can name the same cell in a one-key table.

The world's tracking and invalidation still surround the launch. The [runtime adapter](../compute/src/system/shader/rows.rs) binds table offsets and counts at launch so a resized table can reuse the program.

## Prefix scans

The engine selects the [SIMD implementation](src/subgroup.rs) when the device reports a supported fixed subgroup width, the workgroup contains whole subgroups and a subgroup can scan all their totals. One subgroup needs no shared scratch. For larger workgroups the final thread of each subgroup writes its inclusive result, one workgroup barrier makes the partials visible, and a second scan and shuffles distribute the carry and total. The [Metal specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf) defines the SIMD operations.

The [tick scan](src/scan.rs) splits the low word into two 16-bit parts and scans those and the high word together. At up to 256 threads, each half-word sum and the carry into the middle part fit in a word. The high word wraps as in the original two-word arithmetic. At 64 threads with 32-thread subgroups this takes six shared words and one barrier. Devices without suitable subgroup support use a shared-memory scan. Both paths supply zero for positions past the input.

## Dispatch and fallback

The [Metal adapter](src/metal.rs) uses Naga's buffer access analysis and bounds checks. An out-of-range buffer read yields zero and an out-of-range store is skipped. Fixed threadgroup arrays move inside the kernel and the engine initializes scratch before any read. Buffer byte lengths and scalar words share the final Metal binding. Check this interface when upgrading Naga.

The [launcher](../compute/src/system/shader.rs) caches by workgroup width, subgroup availability and width, and fixed fields such as column layouts. Row stages also use the launch plan's ordered system keys. The pipeline key includes the generated source digest. Buffer handles, offsets and counts are runtime arguments. No timings or profiling history enter compiler selection.

Native Metal direct dispatch supports a single part, power-of-two workgroups up to 256 threads, and at most 65,535 groups. Buffers must be plain and nonempty, have matching declared and bound lengths, and fit a 32-bit byte count. Other devices, larger grids, indirect dispatch, persistent workgroups, general programs and instanced launches use the general compiler. Naga validation or translation failure selects the general compiler before submission. A driver error after submission propagates through the runtime without retrying a write.

## GPU verification

```sh
cargo gpu-test -p bad_econ_compute -p bad_econ_core -p bad_econ_world --lib -- on_gpu
cargo check --locked --workspace --all-targets
```

The comparison tests check the selected compiler on Metal and compare a direct dispatch with the same operation using one explicit partition to select the general compiler. The scan tests cover 32, 64, 128 and 256 threads, partial groups, overflow and the shared-memory fallback. The model tests cover module methods, row fusion, current-key writes, fixed-key reductions, wide values crossing the low-word boundary, dependency paths, invalid references and whole-stage fallback for signed inputs or overlapping key modes. The indexed and relationship tests restore the same opening data before forcing the reference launch.

A fresh cache from 32 focused GPU tests on the Apple M5 Pro contained 77 Metal variants across 27 entry names. Of these, 19 names came from standalone systems and eight came from model stages. The fused `subtotal` and `reconcile` test emitted three indexed word loads, a wide addition and multiplication, and a cast of the computed total for the next rule. The shader stored the two words of the total once, after both rules had run.

## Historical replay on Apple M5 Pro

These measurements predate the general compiler and runtime replacement.

The release builds used distributed wallets, one billion people in one million groups, a workgroup width of 64, four warmup days, one priming window and two measured 20-day trials. The [replay commands](../../examples/distributed-wallets.md#reproduction) reproduce the workload. Each build ran separately on the same device.

| Build | Mean ms/day | Median ms/day | Peak in use GB | Peak reserved GB |
| --- | ---: | ---: | ---: | ---: |
| Four operations at `6ae6b36e`, fresh run | 700.609 | 717.485 | 7.779 | 8.762 |
| Expanded Naga compiler at `a0a38166` | 704.999 | 722.994 | 7.759 | 8.678 |
| Shared row program | 699.147 | 716.197 | 7.759 | 8.678 |

The shared row program build averaged 5.852 ms/day less than `a0a38166` (0.83%) and was faster on 30 of 40 matched days. Its trial means were 699.438 and 698.857 ms/day, compared with 710.575 and 699.424 for `a0a38166`. Most of the difference came from the first trial. This whole-workload comparison uses separate runs and cannot isolate a specific optimization.

Both trials matched the baseline under `compare-replays`. Each read back 246,191,936 bytes and finished day 24 with state hash `f7d9260ea7118c373a13d3d0199747a6dce5aefc5d4909ff475c17eeea75a518`.

The earlier comparison of the original backend at `e616034c` with the first four Naga operations at `6ae6b36e` measured 697.155 and 700.720 ms/day respectively. The table uses a later run of `6ae6b36e` and the recorded `a0a38166` replay as the baseline for the shared program.
