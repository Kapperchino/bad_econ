# GPU performance experiments

Install the [DuckDB CLI](https://duckdb.org/install/) and see the [query guide](diagnostics.md). Build once with `cargo build --release --locked`. Run the examples from the repository root. On Windows the executable is `target/release/bad_econ.exe`.

See [the Metal replay](metal-replay.md) for the one-billion-person comparison and daily samples.

## Replay days 5 through 24

```sh
target/release/bad_econ replay --people 1000000000 --groups 1000000 --warmup 4 --days 20 --prime --repeat 2 --save-start target/day4.json --label replay
```

This generates one billion people in one million population groups and saves the end of day 4. Choose a new filename for the checkpoint. Large JSON checkpoints can take several gigabytes. Omit `--save-start` to keep the start in memory only.

The runner keeps the GPU device, shader cache and starting state alive. Every trial rebuilds mutable simulation tables from that state. `reset_seconds` includes the copy, audit, upload and synchronization. Each daily time covers the benchmark step through GPU synchronization. Reset, warmup, final download and hashing are outside those times. The memory peaks are the largest end-of-day samples of the GPU allocator. Reserved memory can include cached allocations from earlier trials.

Generated scenarios default to two warmup days. With `--restore`, warmup defaults to zero. `--prime` runs the entire requested window once before measuring so a periodic event like a firm review also has a chance to compile its shaders. The runner checks the final state hash, day numbers, phase order, event counts and frontier depths across trials including the prime.

### Check saved replays

Use the first run ID as the reference and supply one or more other replay IDs from the same database. Replace the example IDs with those printed by your builds. This reads the existing GPU results without running the simulation again.

```sh
target/release/bad_econ compare-replays 1 2 3
```

The command checks every trial, including those in the reference. The scenario, workgroup size, arithmetic, policy table, hash version and starting state must match. It then compares days, audit modes, phase order, event counts, frontier depths and final state hashes. A mismatch exits with an error and identifies the first difference in the recorded data. Replays contain hashes at the two ends of the window. If only the final hashes differ, shorter windows can narrow the divergence to a particular day.

Device names, priming, timings and memory use may differ. This lets you check a Metal run against a Vulkan run. For timing comparisons keep the same device and cache conditions.

### Keep the process open

```sh
target/release/bad_econ replay --restore target/day4.json --interactive
```

Wait for the JSON line containing `ready`. Send a JSON object per line on standard input. For example, these requests measure day 5 and then repeat days 5 through 24 twice from the same start.

```jsonl
{"days":1}
{"days":20,"workgroup":128,"repeat":2}
```

Each successful response contains `run_id`, `median_day_ms` and `mean_day_ms` on one JSON line. Full trials are in DuckDB. An empty object uses the command defaults. A malformed request produces an `error` response and the next request can still run. With `--prime` each request gets its own priming run. Close standard input to finish.

## Compare audit intervals

```sh
target/release/bad_econ bench-ab --people 1000000000 --groups 1000000 --warmup 4 --days 20 --repeat 2 --candidate-audit-every 10 --label audits
```

Both sides start from the same day and use the same workgroup size by default when comparing intervals. The baseline uses normal daily reports. Add `--baseline-audit-every 1` to compare against strict daily checks. Each measured day records the audit mode in `benchmark_days.audit`.

| Mode | Work at the end of the day |
|---|---|
| `daily` | Recompute all totals and histograms. Check shipment slots for occupied and changed accounts. This is the default. |
| `incremental` | Check cash, public accounts, every good, population, ledger faults and occupied shipments. Reuse sums for unchanged columns and skip report statistics. |
| `full` | Recompute every total and histogram and check every shipment slot. |

Use `--audit-every N` with `run`, `benchmark`, `replay` or `profile`. An interval of 10 selects full checks on absolute days divisible by 10, including after a restore. Runs, benchmarks and replays also finish with a full check. For days 5 through 24 that means days 10, 20 and 24. A profile follows the interval even on its last day so you can measure one incremental day. Pass the option after `--` with `capture`. Interactive replay accepts `{"days":20,"audit_every":10}`.

With an interval set, `run` also reconciles on requested checkpoint days. Saving a checkpoint independently checks the downloaded state. `--trajectory` requests a report every day. Registry rebuilds and firm mergers can trigger additional observations. The Audit phase includes settlement and recovery work even when the report is skipped. Look for `check_ledgers`, `sum_accounts` and `report_histograms` in a capture to see the cost of each part.

In Rust, `Simulation::advance()` keeps the default behavior. With `advance_with(Audit::Incremental)`, `snapshot` holds the last complete report. Use `day()` for the simulation clock and `current_snapshot()` for a report from this day. The latter returns `None` when no report was collected. Use `observe()` to request a fresh report.

## Compare two configurations or builds

```sh
target/release/bad_econ bench-ab --restore target/day4.json --days 20 --repeat 2 --baseline-workgroup 64 --candidate-workgroup 128 --label widths
```

Both sides get an untimed full window. Measured rounds alternate A then B and B then A on the same device. For separate builds, save the baseline executable before rebuilding and pass its path.

```sh
target/release/bad_econ bench-ab --restore target/day4.json --days 20 --repeat 2 --baseline-bin target/baseline --candidate-bin target/release/bad_econ --label builds
```

Both builds must support `replay --database` and the saved checkpoint format. The two processes run sequentially with the same workgroup size by default. Omit either binary to use the running executable for that side. Comparisons fail if the device, scenario, arithmetic, starting state or replay checks differ.

The report includes both sets of samples. Speedups divide baseline time by candidate time, so 1.2 means the candidate runs 1.2 times as fast. Positive byte deltas mean the candidate used more memory. Keep other GPU workloads and builds idle for timing decisions.

## Measure ownership checks in isolation

```sh
cargo run --release --locked --example claim_cost
```

This writes 32 fields on each of one million GPU rows. All three kernels store the same values. The first uses the current row, the second claims each cell through a row reference, and the third reserves the entire row with one checked claim. The example checks every field before timing, rotates the launch order and reports 15 synchronized samples per method as medians. The differences include bounds checks, mark traffic and atomic instructions. The targets are uncontended.

## Native Metal command batching

The [Metal runtime](../crates/compute/src/runtime/metal.rs) submits a batch when it reaches 96 operations or 16 MiB of staged transfers. It also submits on a snapshot request, a flush or a synchronization point. If eight submissions are still in flight, the runtime waits for the oldest one. Individually timed dispatches use separate command buffers.

The [scheduler](../crates/schedule/src/levels.rs) uses Naga's access information and the byte ranges on each Metal buffer. It treats indirect workgroup counts as reads. Independent dispatches can [run concurrently](https://developer.apple.com/documentation/metal/mtldispatchtype/concurrent). When their byte ranges overlap and either dispatch writes, the runtime inserts a [buffer barrier](https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/memorybarrier(scope:)).

Synchronous reads copy directly from shared memory after synchronization. Pending reads keep a snapshot of the requested range. The runtime can reuse a staging buffer once the GPU and the caller have both finished with it. The cache holds up to 32 MiB across at most 128 buffers.

For a comparison against `ad85ac76`, build each revision in release mode. Run the following command with each executable, using a distinct label and the same database. Use the resulting IDs with `compare-replays` above.

```sh
target/release/bad_econ replay --people 1000000000 --groups 1000000 --seed 40 --workgroup 64 --warmup 4 --days 20 --prime --repeat 2 --database target/metal-runtime.duckdb --label metal-runtime
```

On the Apple M5 Pro, each process ran one priming window and two measured trials of days 5–24 with daily reports. These release builds ran sequentially. The table includes both runs of the final code and both baselines. An intermediate build is excluded.

| Release | Mean ms/day | Median ms/day | Faster paired days |
| --- | ---: | ---: | ---: |
| Baseline 1 | 922.058 | 949.443 | |
| Batched 1 | 938.630 | 932.588 | 25/40 |
| Baseline 2 | 938.420 | 968.659 | |
| Batched 2 | 903.766 | 938.084 | 40/40 |

Across 80 days per build, the median fell from 958.643 to 935.626 ms/day (2.40%). Mean time fell from 930.239 to 921.198 ms/day (0.97%). The mean change varied from a 1.80% regression to a 3.69% improvement. All trials matched on initial state, daily audits, phase order, events, frontier depths and final hash `d65d03f092be637e46c3c6359bf58b49aec7f60dcf189d6c63dfa141ab16a302`.

Peak active device allocations held at 3.99 GiB. Peak reserved bytes rose by 6.13 MiB with staging included. For the full processes, the largest resident set reported by `/usr/bin/time -l` rose from 16.10 to 17.94 GiB. The same tool's peak memory footprint rose from 14.42 to 14.54 GiB.

## Reusing Metal launch bindings

The [kernel launcher](../crates/compute/src/kernel/launch.rs) reuses vector capacity on each submitting thread. It drops the buffer handles after each launch. Each compiled Metal pipeline owns a [binding plan](../crates/compute/src/runtime/metal/bindings.rs) with space for argument words and one access slot per used buffer. The runtime patches the physical buffer addresses, byte ranges, sizes and parameters on every dispatch. Indirect grids add a read of the current count range. The scheduler still checks overlaps on every dispatch.

The billion-person replay never entered `Repetition::Recorded`. Caching the bindings on the pipeline covered the replay and preserved the existing choice between recorded and dynamic steps.

### Replay timings

The control was `0459ac87`. The candidate used the same sources with only the launch changes applied. Both used separate release builds and the replay command above on the Apple M5 Pro with daily reporting. Each process ran one prime and two measured trials of days 5–24. The table shows execution order. Each comparison pairs the same trial and day.

| Build | Mean ms/day | Median ms/day | Candidate wins |
| --- | ---: | ---: | ---: |
| Control 1 | 877.889 | 910.555 | |
| Candidate 1 | 876.619 | 908.994 | 34/40 |
| Candidate 2 | 876.570 | 908.784 | 24/40 |
| Control 2 | 877.683 | 910.612 | |
| Control combined | 877.786 | 910.555 | |
| Candidate combined | 876.595 | 908.784 | 58/80 |

The mean fell 0.14% and the median fell 0.19%. Both run orders favored the candidate by just over 1 ms/day on average. The change is small enough that more runs would be needed to establish a reliable throughput gain. All eight measured trials matched on starting state, audit modes, phase order, events, frontier depths and the day-24 hash above.

Peak active and reserved device allocations were identical at 3.99 and 6.78 GiB respectively. Peak resident set size rose from 17.957 to 17.959 GiB. Peak process memory footprint fell from 14.556 to 14.552 GiB.

### Host allocations

Separate diagnostic builds counted Rust allocation and reallocation requests during two warmed 20-day trials. They also checked the new argument bytes and access lists against the previous implementation on all 229,650 Metal dispatches, including 32,340 indirect dispatches. All matched.

| Host operation | Control allocations | Final allocations |
| --- | ---: | ---: |
| Register stage arguments | 1,942,598 | 935,964 |
| Collect argument metadata | 451,682 | 136,288 |
| Pack general kernel arguments | 547,464 | 0 |
| Prepare Metal bindings | 23,678 | 0 |

Across these operations, allocation requests fell 63.8% and requested bytes fell 60.8% (837,740,328 to 328,788,944). The 637 cached binding plans occupied 570,844 bytes for the Rust structures and their arrays, excluding allocator and OS overhead. The largest per-thread launcher retained 4,864 bytes of vector capacity.

The first version reused storage only for launches. Its mean fell 0.29% across 80 timed days, with a 0.045 ms/day regression when it ran first. It also increased metadata allocations to 594,690 across 40 diagnostic days. The final version reuses storage for metadata collection as well.

## Direct Naga generation for general kernels

The [general compiler](../crates/compute/src/kernel/lower.rs) lowers typed instructions into Naga modules. It uses Naga's constant evaluator with WGSL arithmetic rules. It generates no WGSL text. The existing specialized shader and row compilers still run when eligible.

Separate diagnostic builds timed the general kernels compiled while running the billion-person Metal replay on the Apple M5 Pro. The control was `74961e71`. The two builds compiled the same 586 general kernels in the same order, with matching argument sizes and per-binding access modes. The table sums the intervals measured on cache misses in one process per build.

| Compilation stage | WGSL control | Direct Naga |
| --- | ---: | ---: |
| Expand, build and compact Naga modules | 5.607 s | 0.247 s |
| Validate and translate to Metal | 0.382 s | 0.378 s |
| Compile Metal libraries and create pipelines | 74.591 s | 75.424 s |
| Total for these stages | 80.580 s | 76.049 s |

Module construction through compaction took 95.6% less time. Median time per module fell from 0.848 to 0.086 ms. The driver accounted for most compilation time and its cache state can vary between processes. These intervals exclude other startup work and specialized pipelines.

The initial direct compiler averaged 888.601 ms/day in a 40-day replay. Inspection of its Metal output found extra constant arithmetic and local initialization. The revised compiler folds constants and uses constant initializers outside loops. Inside a loop the initializer still runs on each iteration.

The timing comparison used the replay command above with daily reporting, one prime and two measured trials per process. The table excludes the initial implementation and diagnostic builds. It pairs the same day and trial within each run order.

| Build | Mean ms/day | Median ms/day | Direct Naga wins |
| --- | ---: | ---: | ---: |
| WGSL control 1 | 876.935 | 908.985 | |
| Direct Naga 1 | 877.935 | 908.812 | 12/40 |
| Direct Naga 2 | 878.616 | 911.738 | 8/40 |
| WGSL control 2 | 877.132 | 909.882 | |
| WGSL combined | 877.034 | 909.855 | |
| Direct Naga combined | 878.275 | 911.020 | 20/80 |

Warmed execution regressed by 0.14% on the mean and 0.13% on the median. Both builds peaked at 3.99 GiB of active and 6.78 GiB of reserved device memory to two decimal places. Peak resident set size rose from 17.89 to 17.96 GiB. Peak process memory footprint fell from 14.56 to 14.55 GiB.

All 16 trials across the eight runs matched on starting state, audit modes, phase order, events, frontier depths and the day-24 hash above. Every trial read back 247,083,112 bytes. These measurements cover native Metal only.

## Inspect submissions and kernel execution

```sh
target/release/bad_econ profile --restore target/day4.json --skip 0 --days 1 --label day-five
```

The example profiles the first day after the checkpoint. For source locations, repeat with `--sources`. Use the run ID to [query the results](diagnostics.md). To view a timeline in [Perfetto](https://ui.perfetto.dev/), export to a new file with `target/release/bad_econ export-timeline 5 target/day5.json`, substituting your run ID.

- `profiles.claim_peak_bytes` and `profiles.claim_systems` give the size in bytes and system names of the largest ownership mark reservation for the world, including setup and skipped days. It is empty when the world has never reserved marks. The allocator can retain other memory in addition to that buffer.
- `queue_calls` measures host intervals for submit, barrier encoding, flush, read, write and sync. These can overlap. Barrier counts cover explicit buffer transitions or memory barriers issued by the backend. Their host times measure encoding. GPU stalls require a native trace.
- Transfer bytes count logical operations through the simulation device. Hardware memory traffic can differ, especially on unified memory.
- `gpu_places` groups host time, GPU time and idle time by simulation scope. For the periodic firm review, look under `firm_review` to separate reading firms, finding mergers, collecting connections, settlement, patch preparation and commit. Parent scopes include their children.
- `gpu_batches` covers timed work with at least one tagged operation. A stream submission can contain only writes. The profiler's own timestamp collection is excluded from the stream submission count. Completion observation can lag GPU completion.
- Check `lost_batches`, `host_timed_batches` and `clock_uncertainty_ns` first. A batch clock of `host_estimate` means device timestamps were unavailable. The overall busy time joins gaps up to 5 microseconds. Multiple kernels can share a pass, so adding per-system busy times can double count it. `exclusive_ns` isolates time spent running alone.
- Profiling changes command encoding and adds measurement overhead. Use replay or A/B results to judge throughput.

## Add a native profiler

Use a new directory for native artifacts. Arguments after `--` go to `profile`. The adapters wrap the entire process, including setup and skipped days. DuckDB records the invocation in `captures` alongside the profile. Use `--dry-run` before the separator to print the invocation without creating files.

```sh
target/release/bad_econ capture --tool nsight --directory target/vulkan -- --restore target/day4.json --skip 0
target/release/bad_econ capture --tool instruments --directory target/metal -- --restore target/day4.json --skip 0
```

The Vulkan adapter uses [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) with `nsys profile --trace=vulkan`. On supported systems, add `--tool-arg=--gpu-metrics-devices=0` to sample GPU 0. The Metal adapter uses [xcrun xctrace](https://keith.github.io/xcode-man-pages/xctrace.1.html) with Metal System Trace. Use `--template` to supply a different Instruments template name or file. Hardware metrics such as occupancy, register usage and bandwidth depend on the device and profiler. The portable report leaves those to native tools.

For another profiler, use `--tool custom --program PATH` and repeat `--tool-arg` for each argument. For example, `'--tool-arg=--output={dir}/native'` expands the capture directory. The runner appends the simulation executable and its arguments directly without invoking a shell. The profiler must wait for the simulation to finish and propagate failures.
