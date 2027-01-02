# Naga shader generation

The engine lowers Rust systems and selected model rules to [Naga instructions](https://docs.rs/naga/30.0.1/naga/ir/enum.Statement.html), validates the module and emits Metal 3 source. CubeCL handles allocation, submission, pipeline caching and readback. Its expansion also supplies the scheduler's access information and the fallback implementation.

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

A standalone `#[model]` function taking one mutable entity can use the same compiler without any shader or hardware annotations. For example, the [GPU test](../core/src/world/launch.rs) schedules two rules over a table of firms.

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

The [launch plan](../core/src/world/launch/rows.rs) checks every rule in an existing stage before submission. The rules must visit the same table in order and touch only their own row. Each referenced column must be a plain, unpartitioned, single-key `u32` with a full-width layout. Filters, additional inputs, claims, past values, write observers and recording use the regular stage path.

The [row compiler](../compute/src/system/shader/rows.rs) loads each referenced column once per row, runs the rules in order against shared local values and stores each written column once. A conditional update starts from the original cell value. In the example, the second rule sees both updates by the first. A single unsupported rule or column sends the entire stage to CubeCL before any GPU write. The world's normal tracking and invalidation still surround the launch.

## Prefix scans

The engine selects the [SIMD implementation](src/subgroup.rs) when the device reports a supported fixed subgroup width, the workgroup contains whole subgroups and a subgroup can scan all their totals. One subgroup needs no shared scratch. For larger workgroups the final thread of each subgroup writes its inclusive result, one workgroup barrier makes the partials visible, and a second scan and shuffles distribute the carry and total. The [Metal specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf) defines the SIMD operations.

The [tick scan](src/scan.rs) splits the low word into two 16-bit parts and scans those and the high word together. At up to 256 threads, each half-word sum and the carry into the middle part fit in a word. The high word wraps as in the original two-word arithmetic. At 64 threads with 32-thread subgroups this takes six shared words and one barrier. Devices without suitable subgroup support use a shared-memory scan. Both paths supply zero for positions past the input.

## Dispatch and fallback

The [Metal adapter](src/metal.rs) uses Naga's buffer access analysis and bounds checks. An out-of-range buffer read yields zero and an out-of-range store is skipped. Fixed threadgroup arrays move inside the kernel and the engine initializes scratch before any read. Buffer byte lengths and scalar words share the final Metal binding. Check this interface when upgrading Naga.

The [launcher](../compute/src/system/shader.rs) caches by workgroup width, subgroup availability and width, and fixed fields such as column layouts. Row stages also use the launch plan's ordered system keys. The pipeline key includes the generated source digest. Buffer handles, offsets and counts are runtime arguments. No timings or profiling history enter compiler selection.

Native Metal direct dispatch supports a single part, power-of-two workgroups up to 256 threads, and at most 65,535 groups. Buffers must be plain and nonempty, have matching declared and bound lengths, and fit a 32-bit byte count. Other devices, larger grids, indirect dispatch, persistent workgroups, general programs and instanced launches use CubeCL. Naga validation or translation failure selects CubeCL before submission. A driver error after submission propagates through the runtime without retrying a write.

## GPU verification

```sh
cargo gpu-test -p bad_econ_compute -p bad_econ_core -p bad_econ_world --lib -- on_gpu
cargo check --locked --workspace --all-targets
```

The comparison tests check the selected compiler on Metal and compare a direct dispatch with the same operation using one explicit partition to select CubeCL. The scan tests cover 32, 64, 128 and 256 threads, partial groups, overflow and the shared-memory fallback. The row tests check fusion across a partial workgroup and whole-stage fallback for a signed input. A fresh Metal cache from 23 focused tests on the Apple M5 Pro contained 69 generated variants across the 19 standalone operations above and the fused example.

## Replay on Apple M5 Pro

Both release builds used distributed wallets, one billion people in one million groups, a workgroup width of 64, four warmup days, one priming window and two measured 20-day trials. The [replay commands](../../examples/distributed-wallets.md#reproduction) reproduce the workload. Each build ran separately on the same device.

| Build | Mean ms/day | Median ms/day | Peak in use GB | Peak reserved GB |
| --- | ---: | ---: | ---: | ---: |
| Four operations at `6ae6b36e`, fresh run | 700.609 | 717.485 | 7.779 | 8.762 |
| Expanded Naga compiler | 704.999 | 722.994 | 7.759 | 8.678 |

Mean latency increased by 4.390 ms/day (0.63%). The expanded compiler was faster on 20 of the 40 matched days. Its two trial means were 710.575 and 699.424 ms/day, compared with 701.076 and 700.143 for the baseline. This replay measures the whole workload. It does not isolate the cost of a particular shader.

Both trials matched the baseline under `compare-replays`. Each read back 246,191,936 bytes and finished day 24 with state hash `f7d9260ea7118c373a13d3d0199747a6dce5aefc5d4909ff475c17eeea75a518`.

The earlier comparison of CubeCL at `e616034c` with the first four Naga operations at `6ae6b36e` measured 697.155 and 700.720 ms/day respectively. The table uses a new run of `6ae6b36e` for the current comparison.
