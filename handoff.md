# Engine and GPU optimization handoff

**Start with reusable launch plans for repeated GPU work.** The engine already batches Metal commands. The next experiment is to avoid rebuilding the same argument layouts and access lists every turn. The priorities below are recommendations. The gains still need measurement.

## Starting point

- `fa47733b` added Metal batching, asynchronous retirement, staging reuse and barriers for overlapping buffer accesses. `948ac8d0` shortened the [model guide](crates/core/README.md) and [engine guide](crates/core/engine.md). Use that runtime as the next control.
- The [last comparison](examples/performance.md#native-metal-command-batching) on an Apple M5 Pro covered 80 timed days per build. Median time fell from 958.643 to **935.626 ms/day**. Mean time fell from 930.239 to **921.198 ms/day**. The two comparisons ranged from a 1.80% mean regression to a 3.69% improvement. Small changes need repeated runs.
- Local evidence is in `target/metal-runtime-fa47733b/` if available. In `results.duckdb`, runs 1 and 4 used the old runtime, 3 and 5 used the shipped runtime, and 2 was an intermediate build. `aggregate.sql` reproduces the comparison.
- The benchmark used clean commits. At handoff, the workspace also contains uncommitted scheduler, query compiler, range analysis and documentation changes. Check `git status` before editing. Keep those changes separate and use identical source and feature sets on both sides of each experiment except for the change under test.

## Remaining work in suggested order

### 1. Reuse launch plans

[Repeated pipeline steps](crates/core/src/pipeline/plan.rs) already reuse some bound systems within one execution. [KernelLauncher](crates/compute/src/kernel/launch.rs) still assembles argument and buffer vectors, and [Metal dispatch](crates/compute/src/runtime/metal/batch.rs) rebuilds access lists.

Start with a fixed sequence of systems that already qualifies for `Repetition::Recorded`. Cache the pipeline references, argument layout and access modes per binding. Patch current buffers, byte ranges, scalars and grid counts on each execution. Recompute hazards from the physical allocations, including indirect count reads. Rebuild the plan when the device, stage, layout, execution mode or instrumentation changes. Keep the dynamic path for unsupported steps.

Check that the full replay exercises the new path and that repeated launches allocate less host storage. Track retained memory so cached plans do not pin temporary buffers.

### 2. Reduce synchronization and memory traffic

- [Stream convergence](crates/core/src/pipeline/plan.rs) still requests status words. Try GPU-generated indirect counts for bounded rounds that can safely do zero work after convergence. Preserve the iteration limit, failure reporting and the first observable stopping point.
- [Metal scheduling](crates/schedule/src/levels.rs) currently uses `place_in_order`. Try grouping a bounded set of independent dispatches by dependency level with `place`. Account for read-after-write, write-after-read and write-after-write hazards on overlapping ranges. Keep snapshots, blits, external handoffs and traced launches as boundaries.
- [Metal reads](crates/compute/src/runtime/metal.rs) synchronize before copying shared memory. [Device reads](crates/compute/src/gpu/device.rs) then convert byte vectors into words. Group independent reads and try copying directly into the final destination. Pending reads must still capture the requested version.
- Investigate the rise in peak resident memory from 16.10 to 17.94 GiB. Active device allocations stayed near 3.99 GiB. Check shared mappings, live submissions and staging lifetimes separately before attributing the increase to a cache.

### 3. Extend fusion and direct Naga generation

- [Row programs](crates/ir/src/row.rs) already fuse rules, forward values and eliminate dead nodes. [Row launch eligibility](crates/core/src/world/launch/rows.rs) currently permits at most one related table. Try a second read-only relationship with proven disjoint storage. Extend [row bindings](crates/shader/src/rows.rs) and retain the general fallback for ambiguous aliases, faults or journaled writes.
- [General kernels](crates/compute/src/kernel/scope.rs) emit WGSL that [the runtime](crates/compute/src/runtime/mod.rs) parses into Naga. Lower typed arithmetic, loads and stores directly into Naga first, then add control flow, atomics, barriers and subgroup operations. Preserve bounds checks, precise math, argument layouts and diagnostics. Measure compilation separately from warmed execution.
- Once the general path has typed operations, reuse equivalent address calculations and forward loads across proven non-aliasing accesses. Eliminate dead pure operations before emission. Keep fault checks, random draws, atomics and observable writes in order. Use live-value and binding limits to avoid fusing kernels that would need excessive temporary storage.

### 4. Improve startup and backend parity

The pipeline cache holds its mutex during compilation. Use per-key initialization so independent misses can compile concurrently. Then evaluate persistent Metal binary archives with device, OS, shader, layout and compiler-option invalidation. Fall back to compilation on a miss or incompatible archive.

The [wgpu backend](crates/compute/src/runtime/portable.rs) still creates argument storage, a bind group and a submission per dispatch. Batch compatible passes and reuse argument storage with completion tracking. Native Metal results cannot establish a wgpu speedup.

## Verification

Follow [AGENTS.md](AGENTS.md). Keep GPU scheduling and lane choices inside the engine. Use static program analysis, current dimensions and device capabilities. No profile-guided optimization, timing-based selection or autotuning.

**Only test on the GPU with 1,000,000,000 people and 1,000,000 groups.** Build each revision with `cargo build --release --locked --bin bad_econ`. Use separate target directories. Run the executables sequentially with other builds idle, repeat in reverse order and give each run a unique label in the same DuckDB database.

```sh
target/release/bad_econ replay --people 1000000000 --groups 1000000 \
  --seed 40 --workgroup 64 --warmup 4 --days 20 --prime --repeat 2 \
  --database /tmp/bad-econ-handoff.duckdb --label control-1
```

Use the actual run IDs in `target/release/bad_econ compare-replays --database /tmp/bad-econ-handoff.duckdb 1 2 3 4`. Keep daily reporting enabled. Check the starting state, audit modes, phase order, events, frontier depths and final hash. The day-24 reference for `bad-econ/state/v61` is `d65d03f092be637e46c3c6359bf58b49aec7f60dcf189d6c63dfa141ab16a302`.

Report mean, median, paired days won and peak memory across all measured trials. Keep reset, compilation and final download outside daily timings. Record regressions and inconclusive results alongside gains.
