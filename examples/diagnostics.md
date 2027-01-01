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

Use the same source profile to inspect backend rewrites with `SELECT * FROM compiler_folds ORDER BY run_id DESC`. Counts cover compilations since process startup, including setup and skipped days. A shader loaded from the disk cache needs no compiler passes and contributes zero rewrites. The counters describe backend transformations. Several passes can rewrite the same expression. Use `source_lines` for the input to those passes and `gpu_time` for measured time.

| `optimization` | What one rewrite means |
| --- | --- |
| `zero_high_word`, `word_projection` | The high word is zero or the original word is already available. |
| `power_of_two_division`, `power_of_two_remainder` | A shift or mask replaces an unsigned division or remainder. |
| `bounded_arithmetic` | A calculation can use 32-bit operands and widen the result. |
| `constant_from_bounds`, `redundant_operation` | The range proves the result is a constant or one of the inputs. |
| `reused_quotient` | A preceding division by a known nonzero divisor supplies the quotient for a remainder. |
| `record_projection` | A field read can use the value passed to its constructor. |
| `commuted_integer_expression` | Reversing the operands of a commutative integer operation finds an existing result. |
| `common_branch_integer` | Both arms share an unsigned expression moved before the branch. |
| `branch_and_continuation_integer` | An expression needed in a branch and later in its parent block moves before the branch. |
| `loop_invariant_integer` | A loop can use an unsigned result computed before entry. |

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
