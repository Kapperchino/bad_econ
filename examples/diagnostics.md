# Query simulation runs in DuckDB

Install the [DuckDB CLI](https://duckdb.org/install/) on your PATH. The commands below use DuckDB 2.0.1. Run them from the repository root.

```sh
cargo build --locked --release --bin bad_econ
target/release/bad_econ profile --people 10000 --groups 1000 --skip 1 --label warm
target/release/bad_econ replay --people 10000 --groups 1000 --days 3 --prime --label baseline
duckdb -readonly target/diagnostics.duckdb
```

Each measurement prints its numeric run ID. Use `--database PATH` to select a file for a command or set `BAD_ECON_DATABASE` for the whole session, including examples. The command-line path takes precedence. Labels may repeat. IDs identify runs within one database. Close the DuckDB shell before starting another writer.

```sql
SELECT run_id, captured_at, kind, label, device FROM run_summary ORDER BY run_id DESC LIMIT 10;
SELECT run_id, command FROM runs ORDER BY run_id DESC LIMIT 1;
SHOW TABLES;
```

Tables appear on first use. A run, its full report in `run_documents.payload` and its queryable rows commit together after measurement. A failed transaction leaves no partial report. Checkpoints and scenario files remain independent of the database.

## Account for GPU time

```sql
SELECT run_id, elapsed_ns / 1e6 AS elapsed_ms, single_pass_ns / 1e6 AS single_ms,
       shared_pass_ns / 1e6 AS shared_ms, concurrent_ns / 1e6 AS concurrent_ms,
       bridged_ns / 1e6 AS short_gaps_ms, idle_ns / 1e6 AS idle_ms
FROM gpu_time ORDER BY run_id DESC;

SELECT * FROM gpu_work ORDER BY run_id DESC;

SELECT system, launches, exclusive_ns / 1e6 AS alone_ms, busy_ns / 1e6 AS busy_ms
FROM gpu_systems WHERE run_id = (SELECT max(run_id) FROM profiles)
ORDER BY exclusive_ns DESC LIMIT 10;
```

The five components in the first query add up to elapsed time. A single active pass contributes to either single-operation or shared time. Multiple active passes contribute once to concurrent time. Busy time also includes gaps bridged by the profiler, up to five microseconds. The second query separates counted dispatches from writes, copies and dispatches without a known group count. Unnamed dispatches are a subset of counted dispatches. In the third query, busy time can belong to several systems. Check `profiles.lost_batches`, `host_timed_batches` and `clock_uncertainty_ns` before interpreting small differences.

Use `gpu_places` for phases, `queue_calls` for host activity, and `gpu_batches`, `gpu_passes` and `gpu_launches` for submission details. The raw `gpu_launches` rows include write and copy operations. Use `gpu_work` for counts. Join operations to passes on `(run_id, batch_id, pass_id)`. A shared pass has one duration for all its operations. For native profiling, `capture` records the tool invocation in `captures` and leaves the native trace in its requested directory.

## Inspect incremental work

The standard profile records `incremental_work` for rule refreshes, index lookups and checked reductions. Each decision has a day, subject, action and reason. A range selection has a zero-based `range_start`. The profiler reads counters in a batch after the timed trace. A normal simulation run does not perform this diagnostic readback.

```sql
SELECT day, subject, action, reason, unit, population, selected, range_start, visited, avoided
FROM incremental_work
WHERE run_id = (SELECT max(run_id) FROM profiles)
ORDER BY decision;

SELECT system, unit, decisions, hits, rebuilds, visited, avoided,
       busy_ns / 1e6 AS busy_ms, exclusive_ns / 1e6 AS alone_ms
FROM incremental_costs
WHERE run_id = (SELECT max(run_id) FROM profiles)
ORDER BY busy_ns DESC NULLS LAST;
```

`selected` counts changed rows or dirty blocks when a counter is available. A larger `visited` for a refresh indicates dense traversal. A hit visits zero entries. The `difference` action counts output groups and `reorder` reports changed keys. A repaired index still checks all input keys, so it records the full population as visited. An audit measures blocks. Keep units separate. Avoided entries are relative to doing each decision from scratch, so repeated hits can include the same table many times.

The cost view groups decisions by run and system before joining `gpu_systems`. The time covers all launches of that system in the trace. A multi-pass algorithm can also use other systems, such as `propagate`, `compare_keys`, `rank_digits` or `sum_partials`. Fused or skipped rules can have no matching standalone timing. Use `gpu_time` for elapsed totals because systems can share a pass.

## Inspect generated code

Add `--sources` to `profile` for static operation counts before backend optimization. Each variant can run many times. These counts do not measure elapsed time.

```sql
SELECT system, variant, location, operations, global_loads, global_stores
FROM source_lines WHERE run_id = (SELECT max(run_id) FROM source_lines)
ORDER BY operations DESC LIMIT 10;
```

The same `--sources` run records one row per system, rule or expanded helper in `compiler_functions`. The pair `(run_id, variant)` identifies the source variant. These queries show the largest functions by live values, which systems use random draws and which systems read a column another system can write.

```sql
SELECT system, function_name, blocks, definitions, merges, uses, peak_live,
       escapes, aliases, boundaries
FROM compiler_functions
WHERE run_id = (SELECT max(run_id) FROM compiler_functions)
ORDER BY peak_live DESC LIMIT 10;

SELECT DISTINCT system, function_name FROM compiler_effects
WHERE run_id = (SELECT max(run_id) FROM compiler_functions) AND effect = 'random';

SELECT DISTINCT writer, column_name, reader FROM compiler_dependencies
WHERE run_id = (SELECT max(run_id) FROM compiler_columns)
  AND writer <> reader ORDER BY writer, column_name, reader LIMIT 20;
```

Use `compiler_functions.inputs` and `outputs` for source paths such as `self.total`. The `ranges`, `collections`, `conflicts` and `boundaries` lists describe the compiler's inferences. `compiler_columns` records the resolved columns per system variant, including index and filter dependencies. `compiler_dependencies` pairs writers and readers that share a column in the same run. A pair shows a possible data dependency across cached variants. Use the execution plan for schedule order and `gpu_launches` for operations that actually ran. When combining function and source-line counts, aggregate each table by run and variant before joining. Each variant can contain several functions and several source lines.

Use `compiler_plans` for estimated live 32-bit words, helpers resolved in source analysis and the iterator and storage decisions recorded on each rule. Join to `compiler_functions` by run, variant, system and function name. The peak is an estimate of pressure, and a resolved helper can still read columns or report faults.

```sql
SELECT system, function_name, peak_live, peak_words, resolved, optimizations
FROM compiler_plans JOIN compiler_functions USING (run_id, variant, system, function_name)
WHERE run_id = (SELECT max(run_id) FROM compiler_plans)
ORDER BY peak_words DESC LIMIT 15;

SELECT system, function_name, unnest(optimizations) AS decision
FROM compiler_plans WHERE run_id = (SELECT max(run_id) FROM compiler_plans);
```

The `compiler_storage` table covers the expanded GPU program for each variant. Use it to check whether an optimization removes temporary storage across helper calls.

```sql
SELECT system, variant, local_array_words, peak_value_words
FROM compiler_storage
WHERE run_id = (SELECT max(run_id) FROM compiler_storage)
ORDER BY local_array_words DESC, peak_value_words DESC LIMIT 20;
```

Both columns use 32-bit words. `local_array_words` adds the declared sizes of fixed local arrays, including arrays on separate branches. `peak_value_words` estimates the largest set of temporary results held at once. It counts each sized operation result from its definition to the last use in a traversal of the expanded program, excluding constants and pointers. It omits block arguments and does not model loop back edges or backend scheduling. The figures measure different aspects of the program. Keep them separate. Hardware register allocation and spills depend on the backend. Measure elapsed time in a separate run with source collection disabled.

For a specific peak, use `compiler_live_values`. Each row groups temporary values by the source location that produced them. The sum of `words` across origins equals `peak_value_words` for that variant. A missing peak location means that expansion supplied no source position for that operation. Values without their own position use the system definition.

```sql
SELECT system, variant, peak_location, origin, words
FROM compiler_live_values
WHERE run_id = (SELECT max(run_id) FROM compiler_live_values)
  AND system = 'deliver_baskets'
ORDER BY variant, words DESC;
```

Use the same source profile to inspect backend rewrites with `SELECT * FROM compiler_folds ORDER BY run_id DESC`. Counts cover compilations since process startup, including setup and skipped days. A shader loaded from the disk cache needs no compiler passes and contributes zero rewrites. The counters describe backend transformations. Several passes can rewrite the same expression. Use `source_lines` for the input to those passes and `gpu_time` for measured time.

| `optimization` | What one rewrite means |
| --- | --- |
| `zero_high_word`, `word_projection` | The high word is zero or the original word is already available. |
| `power_of_two_division`, `power_of_two_remainder` | A shift or mask replaces an unsigned division or remainder. |
| `bounded_arithmetic` | A calculation can use 32-bit operands and widen the result. |
| `constant_from_bounds`, `redundant_operation` | The range proves the result is a constant or one of the inputs. |
| `reused_quotient` | A preceding division by a known nonzero divisor supplies the quotient for a remainder. |
| `record_projection` | A field read can use the value passed to its constructor. |
| `unchanged_local_store` | A thread would have stored an unchanged value back into the same element of a private array. |
| `private_arrays_analyzed` | One fixed local array passed the private access checks. This counts candidates. |
| `private_words_reused` | A new array reused one 32-bit word of an earlier array's storage. This adds the sizes of reused arrays across compilations. |
| `private_load_forwarded` | A recent store supplied the value of a read from the same element. |
| `private_load_delayed` | A private load moved closer to its single use. |
| `private_store_dead` | An overwrite or the absence of any read made a store unnecessary. |
| `commuted_integer_expression` | Reversing the operands of a commutative integer operation finds an existing result. |
| `common_branch_integer` | Both arms share an unsigned expression moved before the branch. |
| `branch_and_continuation_integer` | An expression needed in a branch and later in its parent block moves before the branch. |
| `loop_invariant_integer` | A loop can use an unsigned result computed before entry. |

## Measure active Metal lanes

Use the system names from `gpu_systems`. On macOS, this captures lane counts during one day after ten warmup days.

```sh
target/release/bad_econ profile --people 1000000000 --groups 1000000 --skip 10 --days 1 --audit-every 10 --lanes deliver_baskets,find_customers --label lane-visits
```

The Metal backend instruments the selected dispatches only during the profile window. It compiles a separate pipeline from the generated shader. If Metal preloaded the shader before capture began, the profiler retrieves the source from the device cache and verifies its hash. With the compilation cache disabled, the backend retains the source in memory. Compilation and GPU counters affect the timings. Run the same command without `--lanes` for performance comparisons.

`gpu_lanes` has per-launch counts with the launch tag, location and shader. `gpu_lane_sites` combines visits to the same site across launches. A visit counts the lanes executing that statement and one visit by their SIMD group. Each iteration of a loop body counts separately. A site that no group visited has a null percentage. The percentage describes the lanes reaching that site. It cannot tell you how much time that code took or how busy the whole GPU was.

```sql
SELECT system, shader, line, kind, lines, lane_visits, group_visits,
       round(active_percent, 1) AS active_pct
FROM gpu_lane_sites
WHERE run_id = (SELECT max(run_id) FROM gpu_lanes)
ORDER BY group_visits DESC LIMIT 20;

SELECT system, kind, sum(active) AS lane_visits, sum(visits) AS group_visits,
       round(100.0 * sum(active) / nullif(sum(visits * width), 0), 1) AS active_pct
FROM gpu_lanes WHERE run_id = (SELECT max(run_id) FROM gpu_lanes)
GROUP BY system, kind ORDER BY system, kind;
```

Each shader gets at most 128 sites. The entry comes first, followed by blocks with logarithms, loop bodies, then the largest remaining branches. `line` and `lines` identify the starting line and span in the original generated Metal source. `logs` counts direct log operations in the block prefix. Match sites only within the same shader version. The probe needs a free Metal buffer slot at index 30.

Use `calculation_costs` for branch and loop counts by site. For a loop, `evaluations` counts lanes arriving at the header. Each such arrival executes zero, one or at least two iterations. For an `if`, `rejected` counts arrivals that skipped the body. Unavailable counters are null. The raw counters for each dispatch are in `gpu_calculations`.

```sql
SELECT system, shader, line, kind, evaluations, lane_visits,
       empty_loops, single_loops, longer_loops, rejected,
       division_sites_visited, statement_sites_visited
FROM calculation_costs
WHERE run_id = (SELECT max(run_id) FROM gpu_calculations)
  AND evaluations > 0
ORDER BY lane_visits DESC LIMIT 20;
```

The last two estimates multiply lane visits by the number of division or remainder operators and statement terminators in the straight-line prefix before the first brace. They describe generated source. Hardware instructions, register spills and execution time require separate measurements. Sites can nest, so adding all the counts does not give the number of rows or the duration of a dispatch.

## Tune workload packing

```sh
target/release/bad_econ bench-ab --tune-packing --people 1000000000 --groups 1000000 --baseline-audit-every 10 --warmup 4 --days 20 --repeat 2 --label checkout-order
```

The baseline warmup discovers eligible rules and ranks them by the estimated work per row times the number of source rows across filter builds. The candidate groups rows for the highest scoring rule. Both arms start from the same checkpoint with the same workgroup width and audit cadence. The comparison primes both arms, alternates their order and checks event counts, phase order, frontier depths and final state. Timing includes classification and packing.

```sql
SELECT run_id, system, selected, device, workgroup, median_speedup, mean_speedup
FROM packing_plans ORDER BY run_id DESC;

SELECT run_id, arm, trial, round(avg(milliseconds), 3) AS mean_ms
FROM benchmark_days WHERE run_id = (SELECT max(run_id) FROM packing_plans)
GROUP BY run_id, arm, trial ORDER BY trial, arm;
```

`ByCount` requires at least two pairs, a lower total time in every pair and speedup ratios of at least 1.01 for both median and mean day time. Otherwise the choice is `Original`. To apply a recorded choice, set `PLAN` to that comparison's run ID. The device, starting state, scenario and workgroup must match.

```sh
target/release/bad_econ replay --packing-plan "$PLAN" --people 1000000000 --groups 1000000 --audit-every 10 --warmup 4 --days 20 --prime
```

For a controlled experiment, `profile` and `replay` also accept `--partition-by-count deliver_baskets`. Compare `rank_workloads`, `pack_workloads` and the consuming rule in `gpu_systems`. You can combine that option with `--lanes` when investigating divergence. Ordinary runs keep their original row order.

## Compare runs

Replace the IDs below with the IDs printed by your commands.

```sh
target/release/bad_econ compare-replays 2 3
target/release/bad_econ debug --contents --timed --label watched
target/release/bad_econ compare 4 5
target/release/bad_econ export-timeline 4 target/watched.json
target/release/bad_econ parity --against 6
```

Both debug runs need `--contents` for fingerprint comparisons. Use `debug_events`, `debug_faults`, `debug_writes` and `recordings` for fault analysis. Both debug and profile runs populate `timeline` with named tracks and nanosecond offsets. Export to a new file to view a run in [Perfetto](https://ui.perfetto.dev/).

```sql
SELECT run_id, day, phase, stage, system, event, fault, first_row, occurrences
FROM debug_faults ORDER BY run_id DESC, event_id LIMIT 20;

SELECT run_id, sample, arm, audit, count(*) AS days, median(milliseconds) AS median_ms
FROM benchmark_days GROUP BY ALL ORDER BY run_id DESC, sample, arm, audit;

SELECT run_id, sample, arm, phase, avg(milliseconds) AS mean_ms, sum(events) AS events
FROM benchmark_phases GROUP BY ALL ORDER BY run_id DESC, mean_ms DESC;
```

Use `benchmarks` for summaries, `benchmark_trials` for hashes and readback bytes, `benchmark_systems` for launch metering and `comparisons` for A/B speedups. Include `run_id, sample, arm, trial, day` when joining phases to days. See [GPU performance experiments](performance.md) for the timing boundaries.

## Other measurements

| Producer | Query |
| --- | --- |
| `decisions` | `FROM shared_by(money_band)` or `FROM firms_shared_by(trade)`. Each result includes its own run ID. |
| `parity` | `parity_plans`, `parity_gaps` and `parity_distributions` |
| `run --trajectory --network` | `SELECT run_id, stream, day, sample FROM run_samples`. Pass numeric IDs to `compression_error --reference 7 --grouped 8` or `network_ab --baseline 7 --candidate 8`. |
| `inspect_economy` example | `SELECT run_id, day, sample FROM run_samples WHERE stream = 'inspection'` for cohorts, industries and observations. |
| `run --label example` | `run_phases` for the final day and `run_documents` for the complete observation. An ordinary unsampled run only records when given a label or database. |
| `explain-schedule` | `schedule_lines` ordered by `run_id, line` |
| GPU benchmark examples | `throughput` holds individual samples in milliseconds per operation or simulation step. |
| GPU test runner | `test_timings`, `test_output` and `test_logs`. The latest passing duration per test guides shard balancing. |

Other simulations can use `bad_econ_diagnostics::Database::default()` directly. Call `record(Report::Steps, &profile)` for a `world::Profile` or `trace(Report::Profile, &profile.submissions(device), &profile.timeline())` for a `DayProfile`. Query `profiled_steps` for the first form and the GPU tables above for the second.
