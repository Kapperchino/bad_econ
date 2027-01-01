# Metal replay at one billion people

Commands use the current [DuckDB workflow](diagnostics.md). For comparisons, set `BASELINE`, `PREVIOUS` and `CURRENT` to the corresponding numeric replay IDs. The measurements below retain their historical revisions.

The Apple M5 Pro has 20 GPU cores and 64 GB of unified system memory. These release runs used Metal, workgroups of 64, one million population groups and 41,666 firm rows. Four warmup days preceded measurements of days 5–24. Most comparisons use two measured trials per build. The window includes both scheduled reviews and full audits on days 10, 20 and 24. All other days ran incremental conservation checks.

## Static query widths and private storage

These measurements use the working tree based on `c441c4fa`, including the pending compiler and scheduler edits on both sides. The [query planner](../crates/compute/src/system/query.rs) uses source lengths, operation costs, independent row counts and device capabilities. No benchmark record or timing enters dispatch decisions.

We ran the releases sequentially in both orders, with one priming window and two measured trials per process. The table excludes an earlier baseline that overlapped a build. Each row represents 40 timed days. Startup, resetting the simulation and priming are outside the day timings.

| Run order | Release | Trial 1 mean ms/day | Trial 2 mean ms/day | Median ms/day | Mean ms/day |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Control | 696.864 | 691.905 | 708.010 | 694.384 |
| 2 | Updated | 688.822 | 688.644 | 707.087 | 688.733 |
| 3 | Updated | 686.673 | 686.962 | 705.271 | 686.818 |
| 4 | Control | 703.836 | 702.805 | 728.084 | 703.320 |

Across 80 days per build the mean fell from 698.852 to 687.776 ms/day. The median fell from 717.488 to 706.322 ms/day. Pairing the same trial number and day in adjacent releases, the update was faster on 36 of 40 days in the first comparison and 40 of 40 in the second. Its mean saving was 0.81% in the first comparison and 2.35% in the second, or 1.59% overall. The control means differed by 8.936 ms/day. This variation limits the precision of the estimate. The comparisons measure all changes together.

All eight trials agreed on the starting state, audit cadence, phase order, event counts, frontier depths and final state hash `f7d9260ea7118c373a13d3d0199747a6dce5aefc5d4909ff475c17eeea75a518`. Each read back 246,191,936 bytes. Peak reserved memory was 8,253,994,784 bytes for both builds.

### Short reductions

A separate GPU model ran a filtered 64-bit sum over 1,000,003 independent rows. The row index plus the current day determines which residue class modulo three to exclude. Each surviving item contributes its index plus the row and day, multiplied by 4,294,967,297. A literal upper bound enables width selection. The comparison uses the same bound expressed as an addition, which leaves the rule on the default full SIMD group. Both models use the updated checked arithmetic. The execution plans confirmed each width.

Each measurement covers eight simulated days including device synchronization. After each batch the benchmark read and checked every row outside the timed interval. The order alternated across 14 pairs in each of three processes per length. Dropping the first two pairs per process leaves 36 batches per method and length. Times are median milliseconds per day.

| Items per row | Selected lanes | Full SIMD group | Selected width | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 2 | 0.9878 | 0.1402 | 7.05× |
| 16 | 4 | 0.9881 | 0.2398 | 4.12× |
| 27 | 8 | 0.9985 | 0.4612 | 2.17× |
| 63 | 16 | 1.3974 | 0.9512 | 1.47× |
| 97 | 32 | 1.8117 | 1.8111 | 1.00× |

Related work includes [Apple MLX dispatch](https://github.com/ml-explore/mlx/blob/dc57a4699930bb992b7add01b652207a27971dea/mlx/backend/metal/primitives.cpp#L81-L102) for short reductions, [Futhark incremental flattening](https://futhark-lang.org/publications/ppopp19.pdf) for nested parallelism and [CUB logical warps](https://github.com/NVIDIA/cccl/blob/main/cub/cub/warp/warp_reduce.cuh#L48-L105) for sharing a hardware group among independent reductions.

The [GPU tests](../crates/core/src/model/tests/engine.rs) also check partial launches, wide totals and stable winners. [Compute tests](../crates/compute/src/system/group.rs) check carries and overflow independently in each logical group.

### Wallet experiments

Two scratch versions of the million-wallet [savings delivery](../crates/world/examples/wealth_cost.rs) matched all 221 million output words against their respective controls. We reset the purses outside each measurement and alternated the launch order for 20 pairs per experiment. Deferring moves until after choosing the pair to merge took 63.49 ms against 48.46 ms for direct insertion. Splitting the candidate scan between two lanes while duplicating the other work and limiting settlement to one lane took 96.61 ms against 47.80 ms. Both measurements are medians including GPU synchronization. The production wallet path keeps its existing order and single-lane implementation.

## Streaming collections and cooperative search

The [query compiler](../crates/macros/src/model/query/scan.rs) shares eligible calculations across reductions. Weighted allocations can share a cumulative count. The [fuel search](../crates/markets/src/households/consumption.rs) now asks for the best eligible sample with `min_by`. The engine distributes those positions across the available lanes. The rule still checks both fuels, affordability, distance and the earlier offer on a tie.

| Release | Trial 1 mean ms/day | Trial 2 mean ms/day | Median ms/day | Mean ms/day |
| --- | ---: | ---: | ---: | ---: |
| Control `503ed46e` | 702.660 | 702.938 | 724.200 | 702.799 |
| Streaming collections and cooperative search | 689.460 | 689.726 | 708.762 | 689.593 |
| Repeated control `503ed46e` | 699.816 | 699.377 | 721.049 | 699.597 |

The new build was faster on 40 of 40 days paired by trial and day with the first control. It saved 13.205 ms/day on average (1.88%), with a fastest day of 549.146 ms. The purchase phase fell from 407.550 to 394.251 ms/day. Work payment rose from 72.613 to 74.568 ms/day and was slower on every paired day. Against the repeated control the new build saved 10.003 ms/day (1.43%) and was faster on 38 of 40 paired days. The repeated control averaged 406.597 ms/day for purchases and 72.422 ms/day for work payment. Both controls used the same executable. All three replays ran with builds and other tests idle.

### Day 11 GPU work

Separate profiles with source collection enabled measured the following times. Both used the same audit schedule and workgroup size. No batch was lost or timed on the host. Inclusive time includes work that overlapped other dispatches. Exclusive time counts intervals attributed to just that system.

| System | Launches | Control inclusive ms | Updated inclusive ms | Control exclusive ms | Updated exclusive ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| `deliver_baskets` | 12 | 102.463 | 92.454 | 94.763 | 85.621 |
| `find_customers` | 20 | 58.330 | 53.537 | 57.694 | 52.919 |

In the [instrumented profiles](diagnostics.md#measure-active-metal-lanes), the fuel search shader had 5,120,000 lane entries in both builds. The main search loop went from 287,030,144 lane visits to 20,480,000. Each lane now took four turns through the loop. The mask lookup loop went from 293,177,984 visits to 21,076,540. These counts reflect sample positions and mask lookups. They include repeated visits by a lane. Timings above exclude the lane probes.

The 275 sampled `for` sites in basket delivery saw the same 40,122,419 arrivals and 181,491,825 lane visits in both builds. A separate million-wallet run verified every row. Its savings-only delivery measurement was 47.96 ms compared with 47.58 ms on the control. The updated wallet run overlapped a build, so the full replay is the timing comparison.

A development profile with a cold shader cache recorded 1,066 private arrays analyzed, 3,634 words reused, 947 delayed loads, 70 dead stores and four forwarded loads. These are compilation totals across shaders. The final warmed source profile reused cached shaders. Pre-optimization peak live words stayed at 64 for delivery and 116 for customer search. No hardware register or spill count was measured.

### Verification

The 369 selected GPU library tests and 11 integration cases passed. Saved trajectories matched for 12 household days and 30 grouped-firm days. Both measured trials matched the first control on starting state, audit modes, phase order, event counts, frontier depths and final state hash `f7d9260ea7118c373a13d3d0199747a6dce5aefc5d4909ff475c17eeea75a518`. Each trial read back 246,191,936 bytes.

## Shared indexes and incremental model rules

The compiler recognizes [derived amounts and eligibility](../crates/core/README.md#following-changes-through-a-model) and [shared ranking queries](../crates/core/README.md#ranking-and-grouping). The engine also tracks changes through required references, reuses clean audit blocks and exposes its decisions in [DuckDB](diagnostics.md#inspect-incremental-work).

### Full economy

All 366 selected GPU library tests and 11 integration cases passed. Saved trajectories matched on each of 12 household days and 30 grouped-firm days. Each timed replay trial read back 246,191,936 bytes and produced the same final state hash as the control.

| Release | Trial 1 mean ms/day | Trial 2 mean ms/day | Median ms/day | Mean ms/day |
| --- | ---: | ---: | ---: | ---: |
| Earlier control `356c697b` | 701.403 | 701.182 | 723.326 | 701.292 |
| Shared indexes and incremental model rules | 702.660 | 702.938 | 724.200 | 702.799 |
| Repeated control `356c697b` | 700.962 | 700.886 | 723.558 | 700.924 |

The updated build averaged 1.875 ms/day slower than the repeated control (0.27%). It was faster on 14 of the 40 paired days. The fastest updated day took 555.071 ms. Both controls used the same executable. Each replay ran with other builds and tests idle. The shared index improvements below did not produce a speedup for the full economy.

A separate day-11 profile recorded 189 index hits and five rebuilds. Reusing the same index several times counts as several hits. The profile contained no incremental ranking queries. The largest exclusive GPU costs were `deliver_baskets` at 94.763 ms and `find_customers` at 57.694 ms. The full trace took 616.608 ms, including 451.250 ms of single-operation passes, 141.751 ms of shared passes, 0.732 ms of concurrent passes, 2.246 ms of short gaps and 20.629 ms idle. The trace lost no batches.

### Shared ranking

A separate model selected the cheapest eligible bid from 16,384 bids with tied prices. One bid became unavailable each day. A direct `price` key used the shared index. An equivalent `price ^ 0u32` expression used the exhaustive traversal. The benchmark checked both execution plans and verified the winner and score for every consumer after each four-day batch. After two warmup batches the paths alternated order for ten measured batches. These medians include the readback of results.

| Consumers | Scan ms/day | Shared ranking ms/day | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 0.224 | 0.086 | 2.62× |
| 4,096 | 0.515 | 0.098 | 5.23× |

### Stable order after a key change

The GPU benchmark compared the order returned by the adaptive path with a fresh radix sort of one million required keys across 41,666 possible owners. Every row ID matched. Each median covers ten timed batches of twelve operations with the keys already on the GPU. The measurement excludes key loading and rebuilding the range table.

| Changed keys | Adaptive ms | Full radix ms |
| ---: | ---: | ---: |
| 1 | 0.149 | 0.377 |
| 8 | 0.144 | 0.368 |
| 9 | 0.393 | 0.369 |
| 1,000,000 | 0.394 | 0.369 |

After eight changes the adaptive path switches to radix sorting and pays for the preceding key comparison and dispatch selection. The dense cases cost about 7% more on this workload. At 43,330 rows the sparse path was 1.43–1.53× faster, and the dense cases cost about 11% more.

## Incremental updates and compiler planning

Both builds ran one untimed window and two timed windows in sequence, with other builds and GPU tests idle.

| Release | Trial 1 mean ms/day | Trial 2 mean ms/day | Median ms/day | Mean ms/day |
| --- | ---: | ---: | ---: | ---: |
| Control `6467dd54` | 702.810 | 702.616 | 723.622 | 702.713 |
| Incremental updates and compiler planning | 701.403 | 701.182 | 723.326 | 701.292 |

The updated build was faster on 30 of the 40 paired days. The mean difference was 1.421 ms/day (0.20%), with a paired median of 0.814 ms. The earlier control measurement was 701.828 ms/day. The small difference leaves the economy near 700 ms/day. The fastest updated day took 554.882 ms.

Both trials matched the control and the earlier replay, including the final state hash. Readback stayed at 246,191,936 bytes per trial. All 361 GPU library tests and 11 selected integration cases passed. The archived household and grouped-firm trajectories matched on all 42 days.

### A million meters

The [metering example](../crates/core/examples/metering.rs) compares one edit per day with a full recount. Both paths verified every network total. Each median covers six 12-day batches after four warmup days and includes reading back the totals.

| Edit | Earlier incremental ms/day | Updated incremental ms/day | Updated recount ms/day |
| --- | ---: | ---: | ---: |
| Change a reading | 0.074 | 0.067 | 182.207 |
| Change a reading and transfer the meter | 0.079 | 0.082 | 187.986 |

Both versions already updated groups by difference. Timings moved in opposite directions by a few microseconds. The consistent saving is memory. For one million source rows, a journal shrank from 8,000,016 to 4,125,016 bytes. Only 125,016 bytes need clearing on a full reset. The [contribution cache](../crates/core/README.md#following-changes-through-a-model) now uses 4 MB per million members for counts, 8 MB for one-word sums and 12 MB for wide sums. The example uses wide sums.

### When to skip scoring

In a synthetic search, each of 16,384 rows considered ranks 0 through 1,023. The exact score added a nonnegative eight-bit penalty to the rank. The penalty took 24 iterations of integer arithmetic. Using the rank as the lower bound in `min_by_bounded` reduced median time per day from 0.343 to 0.180 ms. The two methods alternated order across eight timed batches of four days after two warmup batches. Every selected index and score agreed.

In the [million-wallet benchmark](../crates/world/examples/wealth_cost.rs), the original delivery calculation took 48.049 ms. Stopping comparisons after a zero loss took 48.494 ms, testing a three-component bound took 48.974 ms and branching around zero-valued inputs took 48.724 ms. Each median covers seven samples. All wallets passed verification. We kept the original household scoring calculation.

### Generated code

In the [collection test](../crates/core/src/model/tests/engine.rs), the compiler removed two loads and two stores from the emitted Metal code for a one-field edit to a three-field record. The compiler retained the stores that restored a snapshot after an intervening write to a possibly overlapping slot. The production economy already uses explicit field edits. On day 11, the source profile recorded zero additional stores removed, 306 compiled variants, 24,192 declared local array words and the same maximum of 132 estimated live words. These estimates do not measure hardware register allocation.

## Partial group updates and temporary storage

We tested [group realignment](../crates/core/engine.md#updating-a-range-of-groups) and field-by-field ranked record operations against `d85a91c5`. A realignment scans the membership counts, finds the range whose boundaries moved and redistributes only the cohort records in that range. It still writes the cash distribution. A purchase that changes what a band owns can require a write even when membership stays fixed.

### Full simulation

Both releases completed one untimed 20-day window before measurement. The machine ran the releases sequentially with no builds, tests or other simulation runs active. The first control attempt overlapped compilation and we excluded it. We used unprimed and intermediate runs only for correctness checks.

| Release | Trial 1 mean ms/day | Trial 2 mean ms/day | Median ms/day | Mean ms/day |
| --- | ---: | ---: | ---: | ---: |
| Control `d85a91c5` | 712.492 | 710.399 | 733.575 | 711.446 |
| Partial group updates and field-by-field addition | 701.364 | 702.292 | 723.577 | 701.828 |

All 40 pairs matched by trial and day were faster. Mean time fell by 9.618 ms/day (1.35%), with a median paired saving of 9.600 ms. Against the previous 709.055 ms/day measurement of the control, the mean saving was 7.227 ms/day (1.02%). The fastest updated day took 554.499 ms. The two releases matched on initial state, audit schedule, phase order, events, frontier depths and final state hash. Readback stayed at 246,191,936 bytes per trial.

| Phase | Control ms/day | Updated ms/day |
| --- | ---: | ---: |
| Purchases | 411.882 | 407.740 |
| Work payment | 76.599 | 72.392 |
| Audit | 113.021 | 112.422 |
| Commitment | 54.983 | 54.660 |
| Observation | 32.190 | 31.876 |
| Other phases and time outside the phase intervals | 22.771 | 22.738 |
| Total | 711.446 | 701.828 |

The final build passed 360 GPU library tests and 11 integration cases. A separate comparison against the archived GPU results for the two [historical fixture differences](#exact-allocation-and-ordered-iterators) matched every daily state and snapshot hash across 12 household days and 30 grouped-firm days.

### GPU time

In separate 20-day profiles, GPU busy time fell from 684.591 to 675.094 ms/day and idle time went from 36.963 to 37.086 ms/day. Both profiles recorded 114,650 dispatches and 501,168,187 known workgroups. Neither lost a batch or relied on host timing.

| Matched launches running alone in both profiles | Launches | Control ms/day | Updated ms/day |
| --- | ---: | ---: | ---: |
| `deliver_baskets` | 240 | 124.386 | 123.343 |
| `find_customers` | 335 | 55.998 | 55.879 |
| `settle_wallet` | 40 | 25.426 | 23.655 |
| `bank_crew_pay` | 20 | 21.454 | 20.563 |
| `pay_households` | 20 | 18.846 | 17.610 |
| `assess_households` | 20 | 18.096 | 16.244 |
| `collect_household_rent` | 20 | 17.056 | 15.922 |

We paired launches by system, location and position within that location, then checked their workgroup counts. The raw exclusive time for delivery rose from 124.809 to 126.379 ms/day. It included 241 launches in the control and 245 in the update. Of the 247 delivery launches, 240 ran alone in both profiles. Time in passes containing delivery, including shared passes, fell from 128.639 to 127.629 ms/day. These profiles show the combined effect of the changes. They cannot attribute a timing difference to register allocation.

### Compiler measurements

Both the control and the updated engine used the same [storage counters](diagnostics.md) in separate day 11 source profiles. Each captured 306 variants of 198 systems. Across those variants, declared local arrays fell from 32,928 to 24,192 words (26.5%). Expanded operations went from 2,669,824 to 2,649,277. Both versions had 23,142 global load sites and 8,108 global store sites. A shorter loop can execute a store fewer times without changing the number of sites.

| System | Largest local array total before | After | Peak live words before | After |
| --- | ---: | ---: | ---: | ---: |
| `deliver_baskets` | 2,256 | 1,616 | 78 | 64 |
| `move_people` | 4,744 | 3,464 | 83 | 61 |
| `bank_crew_pay` | 2,184 | 1,544 | 54 | 37 |
| `take_home` | 3,040 | 2,400 | 109 | 96 |
| `settle_wallet` | 2,160 | 1,392 | 37 | 38 |
| `collect_household_rent` | 2,224 | 1,136 | 55 | 55 |
| `pay_households` | 2,128 | 1,136 | 46 | 46 |

Each column takes its own maximum over the system's variants. The counts describe the expanded program before backend optimization. The array total includes allocations in different branches. Live words estimate the simultaneous storage of intermediate values. Hardware register allocation and spilling remain unknown on this device.

In an intermediate build, changing shifts and removing temporary arrays left all four delivery peaks unchanged. At the peak, 48 words came from reading two full cohorts to merge their fields. Adding the second slot directly into the first reduced the estimates from 78, 77, 77 and 77 words to 56, 55, 55 and 64. The largest estimate anywhere in the workload remained 132 words.

### Moving one person between adjacent bands

The [wealth benchmark](../crates/world/examples/wealth_cost.rs) now includes the `realign` case. Run `cargo gpu-wealth` for a quick check or use `cargo run --locked --release -p bad_econ_world --example wealth_cost -- 64` for the release build. It prepares seven funded bands per wallet and moves one person across the boundary between the third and fourth. The result checks each funded band's membership and bread. The distribution of funds can change independently, so the wallet still saves its cash layers.

For the comparison we ran the same isolated realignment case on both revisions, then the existing delivery case on both revisions. Each case used a million wallets and seven synchronized samples per invocation. We ran the control, the update, the update again and the control again. Each table entry is the median of 14 samples.

| GPU workload | Control ms | Updated ms | Reduction |
| --- | ---: | ---: | ---: |
| Realign two adjacent bands | 4.847 | 1.860 | 61.6% |
| Deliver a purchase from savings | 48.287 | 47.913 | 0.8% |

Every row passed verification in each invocation. After combining the two workloads in the example, a separate release run measured 1.865 ms for realignment and 47.771 ms for delivery and verified all one million wallets. The first case changes two cohort records in every wallet. Delivery can split, reorder and merge many of the records, so it offers less opportunity to limit writes.

## Partial updates and incremental scheduling

We compared `cf34780a` with the [record and scheduling changes](../crates/core/engine.md#record-updates-and-incremental-execution). Each release ran a complete priming window before the two timed trials. Both executables used the same starting state, seed 42, workgroup size 64 and audit schedule. Builds and GPU tests were idle during these timings.

| Release | First trial mean ms/day | Second trial mean ms/day | Median ms/day | Mean ms/day |
| --- | ---: | ---: | ---: | ---: |
| Fresh control `cf34780a` | 714.058 | 713.939 | 736.966 | 713.999 |
| Partial updates and incremental scheduling | 709.215 | 708.895 | 732.336 | 709.055 |

The updated build was faster on all 40 days paired by trial and day. The mean saving was 4.944 ms/day (0.69%) and the median paired saving was 3.982 ms. The difference between the two overall medians was 4.630 ms. Against the earlier 710.730 ms/day result for the same control executable, 36 of 40 days were faster with a mean saving of 1.675 ms/day (0.24%). The fastest new day took 559.421 ms. All four trials in the table matched the reference on audit modes, phase order, event counts, frontier depths and final state hash. Each read back 246,191,936 bytes.

| Mean elapsed time | Control ms/day | Updated ms/day |
| --- | ---: | ---: |
| Purchases | 413.198 | 410.771 |
| Audit | 114.027 | 113.020 |
| Work payment | 76.563 | 76.283 |
| Commitment | 55.019 | 54.346 |
| Observation | 32.166 | 31.946 |
| All other phases | 1.303 | 1.274 |
| Outside the recorded phase intervals | 21.723 | 21.414 |
| Total | 713.999 | 709.055 |

Individual entries are rounded. In a separate 20-day timing profile, GPU busy time fell from 685.129 to 684.591 ms/day and idle time fell from 37.442 to 36.963 ms/day compared with the earlier profile of `cf34780a`. Neither profile lost a batch or used host-based timing. The engine skipped 182 one-workgroup launches on empty tables, taking the dispatch count from 114,832 to 114,650. The nine affected rules handled machines, stocks, strikes and maintenance. The other systems kept their launch and workgroup counts. Exclusive GPU time for `deliver_baskets` went from 125.571 to 124.809 ms/day and `find_customers` went from 57.436 to 56.620 ms/day.

We also tried keeping an indirection array for ranked records so insertion could shift slot numbers. In an isolated run it took 778.668 ms/day by mean. We removed that version. An intermediate build with a dynamic settlement loop and extra arithmetic branches took 720.040 ms/day. The final build keeps fixed loop bounds and guards writes using the larger of the old and new occupied lengths. Several changes landed together, so the replay measures their combined effect.

All 359 selected GPU library tests and 11 integration cases passed. We also compared the two [trajectories with pre-existing fixture differences](#exact-allocation-and-ordered-iterators) against the daily results previously captured for `49326797` and verified on `cf34780a`. The state and snapshot hashes matched on every day of both scenarios. The stored fixtures remain unchanged.

### Moving a meter between networks

We built the same [metering example](../crates/core/examples/metering.rs) with both engine revisions. Run it with `cargo run --release --locked -p bad_econ_core --example metering`. The example uses one million meters, half active. One reading changes per day. In the transfer case that meter also joins a second network, starting from an empty second network. Each measurement is the median of six 12-day batches after four warmup days. The example alternates inferred execution with an explicit recount and checks the expected totals after each batch.

| Median ms/day | Updated build | Control `cf34780a` | Updated build repeated |
| --- | ---: | ---: | ---: |
| Reading only, inferred | 0.079 | 0.066 | 0.074 |
| Reading only, daily recount | 182.741 | 181.764 | 183.011 |
| Reading and transfer, inferred | 0.083 | 188.119 | 0.079 |
| Reading and transfer, daily recount | 187.931 | 187.940 | 188.223 |

The control rebuilt the group result when the relationship changed. The updated engine keeps the previous owner and contribution and updates both group totals directly. This costs four extra bytes per source row in the contribution cache. The reading-only workload was already incremental and its measured median rose slightly. These results depend on one edit per day and two large groups. The full economy has many more simultaneous changes.

## Exact allocation and ordered iterators

We compared `49326797` with the [allocation changes](../crates/core/engine.md#exact-weighted-allocation) on the full days 5–24 window. The [household rules](../crates/world/src/purses/cohorts.rs) now pass several amounts to one iterator when they all use the same population weights. The engine evaluates the weight once per entry and keeps independent rounding for each amount.

Two separate `profile --sources` runs recorded 308 variants of 198 systems each. These are expanded operations before backend optimization. Loop counts, branches and code removed by later passes affect the work the GPU actually executes.

| Expanded operations | Control | New | Reduction |
| --- | ---: | ---: | ---: |
| All systems | 3,395,469 | 2,795,360 | 17.7% |
| Eight systems with the most exclusive GPU time in the control | 1,361,377 | 1,060,538 | 22.1% |
| `deliver_baskets` | 481,148 | 353,544 | 26.5% |
| `find_customers` | 260,323 | 223,114 | 14.3% |
| `settle_wallet` | 68,353 | 50,647 | 25.9% |
| `bank_crew_pay` | 99,767 | 73,950 | 25.9% |

The eight systems also include `move_people`, `pay_households`, `assess_households` and `collect_household_rent`. Their 3,731 load sites and 2,362 store sites were unchanged. The source captures differed by one `pack_blocks` dispatch. We measured performance separately with source recording disabled.

In two separate timing profiles, every system matched on dispatch and workgroup counts. Both runs recorded 114,832 dispatches and 501,168,369 workgroups. Neither lost a batch or used host timing. GPU busy time fell from 688.46 to 685.13 ms/day, and idle time was nearly unchanged at 37.48 and 37.44 ms/day. Passes containing `deliver_baskets` took 129.06 and 129.34 ms/day. Passes containing `find_customers` took 62.85 and 61.87 ms/day. These pass timings can include other systems. The large reduction in generated operations for delivery produced no measurable saving in that rule.

For end-to-end timing we primed each build with the full window, then measured two trials. The first and repeat controls used the same executable. Both the final build and the repeat control ran after compilation finished.

| Release replay | First trial mean ms/day | Second trial mean ms/day | Median ms/day | Mean ms/day |
| --- | ---: | ---: | ---: | ---: |
| First control `49326797` | 727.274 | 713.984 | 745.778 | 720.629 |
| Exact allocation and ordered iterators | 710.923 | 710.538 | 735.246 | 710.730 |
| Repeat control `49326797` | 713.935 | 714.074 | 736.132 | 714.004 |

The first control varied by 13.29 ms/day between trials. Against the more stable repeat control, the new build was faster on 38 of 40 days paired by trial and day. The mean saving was 3.274 ms/day (0.46%). The median paired saving was 3.005 ms, while the two overall medians differed by 0.886 ms. The largest mean savings came from audits (1.775 ms/day) and purchases (0.886 ms/day). Purchases still took 412.508 ms/day on average, 58% of the total. The fastest day took 561.502 ms.

All six trials in the table, two earlier reference trials and four intermediate trials matched on starting state, audit modes, phase order, event counts, frontier depths and final state hash `f7d9260ea7118c373a13d3d0199747a6dce5aefc5d4909ff475c17eeea75a518`. Each read back 246,191,936 bytes. We excluded intermediate builds from the timing comparison. One ran alongside compilation.

Two [GPU trajectory tests](../tests/golden.rs) disagreed with their stored fixtures on day 1 on both `49326797` and the new build. Comparing the builds directly, every daily state hash and snapshot hash matched across the 12 days of `industrial-households` and the 30 days of `industrial-grouped-firms`. We left the fixtures unchanged.

## Grouping active rows by count

Basket delivery already visits a packed list of parcels. On the warmed eleventh day it launched 12 times with 31,324 workgroups. Four generated Metal shaders accounted for those launches. We compared the original order with two ways to group admitted rows by parcel quantity. Both kept the original row IDs and used the existing indirect dispatch.

The [lane counters](diagnostics.md#measure-active-metal-lanes) recorded 512 distinct sites across the four shaders. Each site saw the same number of active lane visits in all three runs. The number of SIMD groups that reached the site could change. The following percentages weight sites by their group visits.

| Sampled site | Original order | Whole-table grouping | Grouping within 256 rows |
| --- | ---: | ---: | ---: |
| Entry | 100.00% | 100.00% | 100.00% |
| `for` body | 49.23% | 55.15% | 49.93% |
| `while` body | 23.94% | 26.12% | 24.07% |
| `if` body | 57.69% | 64.46% | 58.04% |

In separate uninstrumented runs, whole-table grouping increased the time of GPU passes containing delivery from 104.73 to 128.71 ms. Grouping within each block changed it from 103.47 to 111.97 ms against a fresh control. These figures include shared passes. The 12 launches kept the same individual workgroup counts.

Ranking and packing for the block-local version took 0.41 and 0.36 ms respectively. The larger change occurred while executing the delivery rule itself. For the 11 launches that ran alone in a pass in both profiles, delivery took 95.90 ms in the original order and 103.86 ms after grouping. Timestamps cannot identify a particular memory stall or register spill. Higher lane utilization at these sites was a poor predictor of overall speed.

The [paired comparison](diagnostics.md#tune-workload-packing) picked `deliver_baskets` as the most expensive eligible rule by estimated work. We primed both orders, then ran two pairs of 20-day trials with the order reversed in the second pair. Timings include the cost of packing.

| Row order | First trial mean ms/day | Second trial mean ms/day | Median ms/day | Mean ms/day |
| --- | ---: | ---: | ---: | ---: |
| Original | 716.659 | 715.531 | 737.335 | 716.095 |
| Grouped within 256 rows | 725.418 | 725.980 | 747.329 | 725.699 |

Grouping added 9.994 ms to the median day and 9.604 ms to the mean. The purchase phase alone rose from 414.177 to 424.531 ms on average. The original order was faster on 38 of 40 paired days and in both trial totals, so the tuner recorded `Original` in DuckDB. All four trials agreed on phase order, event counts, frontier depths and the final state hash. Each read back 246,191,936 bytes. Replaying the saved choice matched the reference over the same 20 days. Only the block-local experiment remains available.

After updating the profiler to support preloaded shaders, we replayed the saved choice on the rebuilt release. An unprimed run took 737.294 ms/day by median and 826.417 ms/day by mean. Day 17 took 2,909.963 ms, including 2,624.05 ms in purchasing. After priming the full window, two more trials measured 737.913 ms/day by median and 714.161 ms/day by mean across 40 days. Day 17 took 755.811 and 757.091 ms. The spike did not recur and its cause remains unknown. All three trials matched the reference.

## Shared compiler analysis

We measured `7588e08e` and the new compiler with the same seed, workgroup size, audit cadence and priming window. Each row covers two 20-day trials. Between the two comparisons we extended the analysis of helper locals and reused the same statement representation for sparse dependencies. The second comparison used the final build and reversed the run order.

| Order | Build | Median ms/day | Mean ms/day |
| ---: | --- | ---: | ---: |
| 1 | Control `7588e08e` | 770.888 | 746.259 |
| 2 | Initial compiler build | 755.388 | 733.878 |
| 3 | Final compiler build | 737.362 | 714.627 |
| 4 | Control `7588e08e` | 741.833 | 718.344 |

The initial compiler build was faster on 29 of 40 paired days. The final build was faster on 38 of 40, with a median paired saving of 4.162 ms. The difference between the final build and the second control medians was 4.471 ms (0.60%). The two control runs differed by 29.055 ms, so the size of the gain is uncertain. The fastest day on the final build took 565.355 ms. The 500 ms target remains open.

All eight trials agreed on audit modes, phase order, event counts, frontier depths and final state hash `f7d9260ea7118c373a13d3d0199747a6dce5aefc5d4909ff475c17eeea75a518`. Each trial read back 246,191,936 bytes.

A separate day 11 profile of the final build took 622.970 ms. Single-operation passes used 455.871 ms, shared passes 146.449 ms, concurrent work 0.722 ms, bridged gaps 2.293 ms and idle time 17.635 ms. The profile recorded 5,777 dispatches (three unnamed), 332 writes and 293 copies. No batches were lost or timed by the host. The largest exclusive GPU times were 93.80 ms for `deliver_baskets` and 58.89 ms for `find_customers`.

A separate day 11 run with `--sources` recorded 21,234 backend rewrites in [DuckDB](diagnostics.md). The existing unsigned integer pass accounted for 5,266. The new passes accounted for the remaining 15,968.

| Transformation | Rewrites |
| --- | ---: |
| Constant proven by bounds | 12,665 |
| Operation replaced by an input | 2,673 |
| Arithmetic narrowed to 32 bits | 298 |
| Quotient reused for a remainder | 205 |
| Field taken directly from its constructor | 83 |
| Integer expression reused with operands reversed | 44 |

The compiler saw 3,274,123 operations, 23,140 global load sites and 8,108 global store sites across 306 variants before backend optimization. These counts and the rewrite totals matched across two source profiles. The counts include setup and warmup. A rewrite inside a loop may affect many executions, while a rewrite on a branch that is never taken saves no GPU time.

## Ordinary filters on a sparse workload

The [metering example](../crates/core/examples/metering.rs) sums active readings using an ordinary filter on a typed reference.

```rust
self.total = meters
    .iter()
    .filter(|meter| meter.network.row() == self.index() && meter.active)
    .map(|meter| meter.units)
    .sum::<u64>();
```

We built this same example against `7588e08e` and the shared compiler analysis. Each build ran six alternating 12-day batches for each strategy after four warmup days. All one million meters belonged to one network, half were active and one reading changed per day. Each batch included one readback and checked the result.

| Compiler | Automatic execution, median ms/day | Forced daily recount, median ms/day |
| --- | ---: | ---: |
| `7588e08e` | 191.912 | 190.816 |
| Shared analysis | 0.070 | 184.632 |

Recognizing the relationship before scheduling makes the incremental sum available to the ordinary filter. Automatic execution ranged from 0.054 to 0.089 ms/day over the six batches with shared analysis. The previous compiler could already maintain the sum when the author used `related` explicitly. This comparison measures the effect of recognizing the same opportunity in an iterator expression. The full economy has many more edits and a different mix of operations.

## Unsigned arithmetic and model compilation

The [compiler pass](../vendor/cubecl-opt/src/passes/unsigned.rs) works on typed operations after the compiler has expanded helpers. A separate day 11 run with `--sources` counted 2,290 redundant word extractions, 752 zero high words, 1,374 divisions by powers of two and 850 remainders by powers of two. These are compiler rewrites during setup, warmup and profiling. The pre-optimization workload still contained 3,274,123 operations across 306 variants.

We ran each release binary twice and reversed the order for the second comparison. Each invocation included one priming window and two measured trials. Each row below covers 40 days. Use the [DuckDB guide](diagnostics.md) to query individual trials.

| Order | Build | Median ms/day | Mean ms/day |
| ---: | --- | ---: | ---: |
| 1 | Control `3b5ea729` | 764.78 | 745.11 |
| 2 | Compiler | 793.25 | 780.20 |
| 3 | Compiler | 764.66 | 736.69 |
| 4 | Control `3b5ea729` | 765.99 | 737.72 |

Across all 80 measured days per build, the control median was 765.04 ms and the compiler median was 780.66 ms. The means were 741.42 and 758.45 ms. The first compiler trial averaged 822.10 ms. Its other three trials averaged 736–739 ms. The compiler was faster on 43 of 80 paired days, with a median paired saving of 0.82 ms. The measurements include all trials and show no reliable end-to-end speedup.

All eight trials matched on starting and final state, audit modes, phase order, event counts and frontier depths. Each trial read back 246,191,936 bytes. Separate warm profiles took 637.90 ms for the control and 639.47 ms for the compiler on day 11. Both recorded 5,777 dispatches including three unnamed dispatches, 332 writes and 293 copies. Neither profile lost a batch or needed host timing.

## Compiler and incremental execution

The [engine coverage guide](../crates/core/engine.md) describes the optimizations and their fallbacks. This comparison used one primed 20-day replay per build. The new run was faster on all 20 paired days. The median fell by 18.41 ms (2.43%) and the mean by 15.18 ms (2.06%). The fastest measured day took 566.81 ms, so the 500 ms target remains open.

| Build | Median ms/day | Mean ms/day | Peak GPU bytes in use | Day 11 GPU busy ms | Day 11 system launches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference `743d886e` | 758.33 | 735.68 | 7,329,078,176 | 645.31 | 5,775 |
| Compiler and incremental execution | 739.91 | 720.50 | 7,329,079,200 | 607.49 | 5,774 |

Starting state, daily audit modes, phase events, frontier depths and readback volume (246,191,936 bytes) matched. Both runs finished with state hash `f7d9260ea7118c373a13d3d0199747a6dce5aefc5d4909ff475c17eeea75a518`.

The separate day 11 profile took 626.58 ms, including 607.49 ms busy and 19.09 ms idle. The strided column and partial reductions used 1,000 workgroups combined, down from 9,153. These two reductions together took less than 0.1 ms in both profiles. The larger differences were in rules with unchanged workgroup counts. For example, `deliver_baskets` took 102.33 ms and `find_customers` took 59.60 ms. One trial per build cannot establish how much of that timing change came from the compiler.

Across the full replay, provision purchases averaged 417.29 ms/day and auditing averaged 115.87 ms/day. These phase times include multiple systems and host activity. The day 11 system times are part of those phases.

A second day 11 profile with `--sources` recorded 306 cached variants of 198 named systems at 9,353 source locations. The four `deliver_baskets` variants contained 50,939–107,553 expanded operations each. The largest single attribution was 44,353 operations at [the call to spread.sell](../crates/world/src/purses.rs#L411). The eleven `find_customers` variants contained 13,759–44,028 operations each, including [proportional shares](../crates/world/src/purses/cohorts.rs#L43) and [affordability checks](../crates/world/src/purses/cohorts.rs#L526). These are static counts before backend optimization. Dynamic execution depends on loop counts and branches. Some low-level launches, including `seek_stall`, have timing data only.

The separate [metering example](../crates/core/examples/metering.rs) used one million meters in one group, half active, with one change per day. Over six alternating batches of 12 days, inferred changes took a median 0.070 ms/day and an explicit daily recount took 190.453 ms/day. Each batch verified the total. This compares two execution strategies on the same build. The economy changes many more rows and cannot expect the same savings.

## Named rule dependencies

The [rule tracer](../crates/compute/src/system/trace.rs) can reuse an unchanged result and follow changed inputs through required references. This comparison used one primed 20-day replay per build with the same initial state. Daily audits, event counts, frontier depths, readback volume (246,191,936 bytes) and final state hash matched.

| Build | Median ms/day | Mean ms/day | Peak GPU bytes in use | Day 11 GPU busy ms | Day 11 system launches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference `5567ff53` | 756.49 | 730.31 | 7,329,076,128 | 653.18 | 5,775 |
| With named rule dependencies | 758.33 | 735.68 | 7,329,078,176 | 645.31 | 5,775 |

The economy replay showed no speedup. Day 11 used the same number of launches and workgroups for every system. The market rewrote the inputs to `mask_shop_prices` before each of its 13 calls. A separate check of that rule on 40,000 shops skipped 80 consecutive calls with unchanged prices and refreshed the masks after a price upload. The main shopping costs on day 11 were still `deliver_baskets` (110.70 ms) and `find_customers` (61.31 ms). Delivery changes household balances and clears parcel units. Customer searches take different market settings across calls.

## Inferred row ownership

The [execution tracer](../crates/compute/src/system/declared.rs) follows row indices through helpers and nested control flow. In `finish_work`, each worker updates its own crew and purse, so the engine can omit ownership marks for those tables. In `take_home`, read-only visits share a table with updates. The compiler found a common cell written on each update path and deferred the row claim until the first write. These changes required no edits to the economy rules.

| Build | Peak ownership marks through day 11 | Largest reservation | Peak GPU bytes in use during replay | Median ms/day | Mean ms/day |
| --- | ---: | --- | ---: | ---: | ---: |
| Reference `1b9e4fb5` | 654,703,616 | `take_home` | 7,991,776,160 | 774.99 | 748.56 |
| With nested ownership analysis | 142,796,608 | `deliver_bookings` | 7,329,076,128 | 756.49 | 730.31 |

Each build ran one primed 20-day trial using the [replay command below](#collection-queries-and-audit-timing). The revised build was faster on 19 of 20 paired days. Both runs matched on starting state, daily audit schedule, phase event counts, frontier depths, readback volume and final state hash. The ownership buffer shrank by 78%. Total memory in use also includes other allocations, whose peaks can occur on different days.

To measure the ownership reservation separately, run the following command and inspect `claim_peak` in the resulting file.

```sh
target/release/bad_econ profile --people 1000000000 --groups 1000000 --audit-every 10 --skip 10 --days 1 --label ownership
```

## Iterator migration

The [query compiler](../crates/macros/src/model/query.rs) chooses how to traverse a collection and combines compatible reductions. [Order counting](../crates/markets/src/settlement/evidence.rs) uses two queries over one sparse list. [Household checkout](../crates/markets/src/market/posting.rs) uses ordered allocations to share purchases, split bills and collect payments. The [irrigation example](../crates/core/examples/irrigation.rs) uses the same allocation method.

Using the [replay and trace commands below](#collection-queries-and-audit-timing), a primed trial of 20 days took 746.47 ms/day at the median and 725.63 ms/day on average. The reference at `62ee9755` measured 745.61 and 724.37 ms/day respectively. The starting state, events, frontier depths, audit days and final state hash matched. Both builds read back 246,191,936 bytes. The timings show no material change in end-to-end speed.

Separate traces of days 16 and 17 measured the following GPU costs in ms/day. The intermediate build used a subgroup for sparse list scans. The final compiler selects a workgroup for these scans. A second experiment gave every terminal its own search group, even when the terminal had stayed in place. That added 4,101,556 workgroups across the two days. Computing the nearest station in the field assignment keeps the lookup on the writing row. The final trace and reference both recorded 11,581 compute dispatches and 49,038,251 workgroups. A timed pass can include several operations, so the per-system costs overlap.

| Operation | Reference | Intermediate | Final |
| --- | ---: | ---: | ---: |
| Count orders | 0.32 | 2.48 | 0.33 |
| Locate nearest stations | 0.70 | 0.71 | 0.66 |
| Find household demand | 61.20 | 61.89 | 61.74 |
| Divide purchases | 11.99 | 12.20 | 12.00 |
| Share savings | 2.32 | 2.47 | 2.44 |
| Collect shared payments | 0.74 | 1.10 | 1.09 |
| Ship exports | 1.03 | 1.39 | 1.22 |
| Deliver baskets | 158.66 | 158.93 | 158.69 |
| All GPU busy time | 752.05 | 757.73 | 754.01 |

## Collection queries and audit timing

[Price comparisons](../crates/markets/src/market/rivals.rs) and [household spending power](../crates/markets/src/market/purses.rs) now use [collection queries](../crates/core/README.md#searching-and-summarizing-collections). The engine generates the lane assignments and reductions. It also generates temporary storage for [household bands](../crates/world/src/purses/cohorts.rs) and chooses the storage for [shortest paths](../crates/core/src/graph.rs).

Each build ran one primed 20-day trial. The starting state, phase events, frontier depths, audit schedule and final state hash matched. Each trial read back 246,191,936 bytes. The final build includes the shared profiling API and compile-time checks for group sizes.

| Build | Median ms/day | Mean ms/day | Peak bytes in use |
| --- | ---: | ---: | ---: |
| Reference `e0822def` | 758.16 | 737.24 | 7,488,460,704 |
| Initial query planner | 744.40 | 723.84 | 7,488,460,704 |
| Final query planner | 745.61 | 724.37 | 7,488,460,192 |

Separate traces of days 16 and 17 show 11,581 compute dispatches and 49,038,251 workgroups in both the reference and initial query planner builds. GPU busy time rose from 746.12 to 755.71 ms/day. The measurements do not establish an end-to-end speedup. Delivery alone used 159.37 ms/day in the second trace.

The second trace took 780.16 ms/day including 24.45 ms/day of GPU idle time. The following rows split elapsed time by phase using the top-level entries in `places`. The remaining busy time is the difference between total GPU busy time and the sum of those entries. Passes labeled only with the day account for 14.55 ms/day, almost entirely in `pack_blocks` and writes batched with it. Some passes span multiple phases.

| Source | ms/day |
| --- | ---: |
| Provision purchase | 477.58 |
| Work payment | 84.07 |
| Audit | 67.31 |
| Commitment | 31.66 |
| Opening | 24.64 |
| Observation | 24.23 |
| Physical close | 19.42 |
| Accounts decisions | 5.87 |
| Proposal | 4.98 |
| Remaining GPU busy time | 15.96 |
| GPU idle time | 24.45 |
| Total before rounding | 780.16 |

The audit phase includes the enterprise registry. These are GPU times per day on two incremental audit days. Host work overlaps GPU work. The parent row includes its children.

| Scope | GPU ms/day |
| --- | ---: |
| Entire audit phase | 67.31 |
| Search workplaces | 11.64 |
| Settle household groups | 23.12 |
| Match household groups | 25.66 |
| Propose enterprises | 2.25 |
| Allocate households | 0.29 |
| Read registry changes | 0.10 |
| Check ledgers | 2.52 |
| Sum accounts | 2.08 |

An experiment stored a permutation of household bands to avoid copying fields on insertion and removal. Delivery rose from 154.17 to 209.92 ms/day and payroll banking from 23.32 to 37.18 ms/day in that comparison. The generated layout keeps the fields in rank order.

To reproduce the two measurements, run the following commands for each release build and keep the output files separate.

```sh
target/release/bad_econ replay --people 1000000000 --groups 1000000 --warmup 4 --days 20 --audit-every 10 --repeat 1 --workgroup 64 --prime --label queries-replay
target/release/bad_econ profile --people 1000000000 --groups 1000000 --skip 15 --days 2 --audit-every 10 --workgroup 64 --label queries-trace
```

## Automatic kernel splitting

[Payroll](../crates/markets/src/settlement/payroll.rs) and [wallet settlement](../crates/world/src/purses.rs) each declare one row system. Previously each rule built and packed its own list. The [compiler](../crates/macros/src/system/split.rs) generates a preparation pass and a second pass for qualifying rows. Payroll saves the original row, amount received and shortfall. Wallet settlement saves the original row, household size, cash and unit price. The GPU launches the second pass from the packed count.

The [planner](../crates/core/src/filter.rs) checks that preparation writes only to the current row and that other rows cannot observe or change those values across the split. Preparation may report arithmetic faults. The planner requires at least 1,024 estimated operations for the full rule and at least twice the work of preparation. A pure filter uses the [stricter cutoff below](#automatic-row-packing). The engine reruns preparation on every call, including calls that produce no qualifying rows.

Both trials matched the original Metal baseline and the [earlier automatic row packing run](#automatic-row-packing) at `f1da98ad`. The starting state, daily events, frontier depths, audit schedule and final state hash matched. Both versions read back 246,191,936 bytes per trial. The earlier version already packed payroll and wallet settlement by hand.

| One billion people | Hand-packed payroll and wallets | Generated passes |
| --- | ---: | ---: |
| Trial 1 median (ms/day) | 735.56 | 737.77 |
| Trial 2 median (ms/day) | 739.28 | 737.34 |
| Overall median (ms/day) | 735.83 | 737.34 |
| Overall mean (ms/day) | 718.24 | 717.78 |
| Peak memory in use (GB) | 7.468 | 7.488 |
| Peak memory reserved (GB) | 8.413 | 8.413 |

The median rose 0.21% and the mean fell 0.06%. These measurements show no clear change in end-to-end speed. Carrying intermediate values on the GPU increased peak memory in use by 20.17 MB.

Both warm profiles of days 16 and 17 recorded 11,581 compute dispatches. The table counts workgroups over both days. The timings are per day and exclude the shared ranking and packing kernels.

| Operation | Previous groups | Generated groups | Previous ms/day | Generated ms/day |
| --- | ---: | ---: | ---: | ---: |
| Prepare payroll | 31,250 | 31,250 | 0.70 | 0.71 |
| Apply wages | 11,888 | 11,888 | 23.33 | 23.41 |
| Prepare wallets | 65,108 | 62,500 | 2.60 | 2.89 |
| Settle wallets | 42,833 | 42,833 | 31.54 | 30.86 |

Wallet preparation visits one million purses per call. The old rule started from 1,041,666 actors. The smaller input saved 2,608 workgroups in preparation, 652 in ranking and 2,608 in packing over four calls. Every other dispatch matched by location, system and workgroup count after renaming the two preparation passes. GPU busy time stayed nearly flat at 744.96 and 745.00 ms/day. Including idle time, the two profiles took 774.12 and 773.90 ms/day.

### Reusing adjacent scores

Two experiments reused scores for unchanged neighbors when a household gained or merged a savings band. The [million-wallet benchmark](../crates/world/examples/wealth_cost.rs) verified every row. Recomputing the scores took 49.4 ms for delivery. Caching individual scores took 58.5 ms. Recomputing neighborhoods around the inserted and merged bands took 51.1 ms. The release keeps the original scan.

## Automatic row packing

Both 20-day trials matched the hand-packed version at `a07625bf` and the original Metal baseline. The starting state, daily events, frontier depths, audit schedule and final hash `f7d9260ea7118c373a13d3d0199747a6dce5aefc5d4909ff475c17eeea75a518` all matched.

| One billion people | Hand-packed | Automatic |
| --- | ---: | ---: |
| Trial 1 median (ms/day) | 746.97 | 735.56 |
| Trial 2 median (ms/day) | 753.04 | 739.28 |
| Overall median (ms/day) | 750.73 | 735.83 |
| Overall mean (ms/day) | 736.26 | 718.24 |
| Peak memory in use (GB) | 7.468 | 7.468 |
| Peak memory reserved (GB) | 8.413 | 8.413 |

The automatic run was faster on all 40 paired days. These captures were taken at different times. The workgroup counts below show how much of the manual optimization the engine preserved. The timing difference also includes variation between runs.

The [checkout rules](../crates/markets/src/market/posting.rs) and [household rules](../crates/enterprise/src/regrouping.rs) now use ordinary `#[system]` functions with a single outer `if`. The engine generates the selection pass, packs qualifying row IDs in table order and launches the body using the count on the GPU. The packed version omits the original condition. A write to a column used in the condition invalidates the cached selection.

The [macro](../crates/macros/src/system/guard.rs) looks for conditions on a row and read-only table views. The [planner](../crates/core/src/filter.rs) compares the [CubeCL operations](../crates/compute/src/system/trace.rs) emitted during shader expansion, once the configuration is available. It considers packing when the whole rule has at least 1,024 operations and at least four times as many as the selection pass. The condition must read at least two columns of the source table or read a source column the rule writes. These are cost estimates. The measured build counted each loop body once unless it was unrolled. The planner now multiplies by the number of iterations for constant, nonnegative ranges with a positive step. It still counts a body once for unknown bounds.

The engine keeps the inline condition when the trace is incomplete, the condition can write or report a fault, or the work depends on physical lanes or synchronization. Rules with stream outputs, tallies, gifts or spatial searches also stay on their existing paths. The [two-pass planner](#automatic-kernel-splitting) handles row updates that must run before the condition.

| Days 16 and 17 | Full table workgroups | Hand-packed workgroups | Automatic workgroups |
| --- | ---: | ---: | ---: |
| `deliver_baskets` | 406,925 | 90,470 | 90,470 |
| `check_savings` | 227,878 | 35,575 | 35,575 |
| `weigh_divisions` | 32,554 | 10,214 | 10,214 |
| `move_people` | 32,554 | 887 | 887 |

The full-table column counts the workgroups that checked the condition. The other columns count the workgroups that ran the body. Both versions pay for selection and packing. The automatic version initializes each stream flag in its owning row when every slot is covered. Partial launches and empty tables retain the separate clear.

### Warm GPU profile with automatic packing

The warm profile contained 11,581 compute dispatches, down from 11,585 at `a07625bf`. After matching each generated selection pass to its original kernel, we found four fewer `overwrite_words` launches. All other counts matched by location, system and workgroup count. Independent launches sometimes changed order.

The GPU was busy for 744.96 ms/day. The table assigns each interval once. Named systems include only their time running alone. Shared passes include every interval when different systems overlapped. Totals use unrounded measurements.

| Days 16 and 17 (ms/day) | Hand-packed | Automatic |
| --- | ---: | ---: |
| deliver_baskets | 161.34 | 154.00 |
| find_crowds | 56.30 | 54.66 |
| settle_wallet | 32.19 | 31.54 |
| bank_crew_pay | 25.11 | 23.33 |
| collect_household_rent | 23.43 | 22.63 |
| pay_households | 22.83 | 22.24 |
| move_people | 21.17 | 20.33 |
| weigh_divisions | 5.67 | 5.68 |
| check_savings | 4.44 | 4.47 |
| Other systems running alone | 292.62 | 281.05 |
| Shared passes | 121.52 | 122.82 |
| Short gaps | 2.20 | 2.21 |
| GPU idle | 29.26 | 29.16 |
| Elapsed | 798.09 | 774.12 |

### Reproduce automatic row packing

Save the hand-packed replay from `a07625bf` with label `metal-matching`. For the automatic row packing results, use `f1da98ad`. For the kernel splitting results, repeat the commands on the current revision with a new run label. Run the profile command twice and compare the second capture with the earlier warm profile.

```sh
cargo build --release --locked --bin bad_econ
target/release/bad_econ replay --people 1000000000 --groups 1000000 --warmup 4 --days 20 --audit-every 10 --repeat 2 --workgroup 64 --prime --label metal-automatic
target/release/bad_econ compare-replays "$PREVIOUS" "$CURRENT"
target/release/bad_econ profile --people 1000000000 --groups 1000000 --skip 15 --days 2 --audit-every 10 --workgroup 64 --label automatic-profile
```

## Household matching

The median fell from **765.30 to 750.73 ms/day**. The largest saving came from the `Audit` phase, which also plans how households merge and split. The GPU spent 24.72 ms/day less on those decisions in the separate profile of days 16 and 17.

| One billion people | `0cfd99da` | Updated |
| --- | ---: | ---: |
| Trial 1 median (ms/day) | 765.30 | 746.97 |
| Trial 2 median (ms/day) | 765.31 | 753.04 |
| Overall median (ms/day) | 765.30 | 750.73 |
| Overall mean (ms/day) | 742.27 | 736.26 |
| Audit mean (ms/day) | 140.00 | 118.15 |
| Peak memory in use (GB) | 7.468 | 7.468 |
| Peak memory reserved (GB) | 8.310 | 8.413 |

The updated release was faster on 30 of 40 paired days. Both trials matched the original Metal starting state, daily events, frontier depths, audit schedule and day-24 hash `f7d9260ea7118c373a13d3d0199747a6dce5aefc5d4909ff475c17eeea75a518`.

### Which mergers need a full forecast?

[Household loss](../crates/enterprise/src/regrouping.rs) starts with a measure of living conditions. Adding work disruption, shopping differences, travel and displaced grain can only increase that score. This gives the GPU a lower bound before it forecasts both households' work and shopping.

[The transfer plan](../crates/core/src/groups/matching.rs) calculates how many ranked pairs it can use. On merge days it needs the cheapest mergers. On split days it compares split benefits with merger costs after using spare places. For a required count of `k`, the GPU sorts a copy of the lower bounds and chooses the rank at position `floor(2.5 × k)`, counting from one and capped at the number of pairs. If `k` is zero, it skips full scoring.

The GPU packs every pair at or below that rank in its original order and keeps its original random draw. It computes full scores for those pairs. If at least `k` scores qualify, every excluded pair ranks strictly after the required prefix. Ties retain their original order. If the bound included every pair, the complete scores are already available. Otherwise, if too few qualify, the GPU scores the original list in full. The multiplier affects speed only.

The first version at `e96fdcb7` used a fixed cutoff of 2,048. Its primed replay measured 740.54 ms/day median and 720.75 ms/day mean. In a separate diagnostic build, GPU counters on the original scoring kernel showed that this cutoff covered days 5–24 but would have forced a second scoring pass on 17 of the next 36 days. On day 59 the first sufficient cutoff in steps of 32 was 3,648. At the first sufficient cutoff each day, the largest ratio of candidate count to required count was about 2.31. The 2.5 multiplier leaves some margin.

| Measured GPU work | Day 16 | Day 17 |
| --- | ---: | ---: |
| Compatible pairs | 262,050 | 253,242 |
| Full forecasts | 70,867 | 78,097 |
| Forecasts skipped | 191,183 | 175,145 |
| Scores needed by transfer plan | 28,347 | 31,239 |

In the updated diagnostic build, the GPU evaluated 1,530,842 of 5,150,647 compatible pairs on days 5–24, skipping 70.3% of full forecasts. It never used the fallback on days 5–60. It retained 14 extra pairs tied at the shortlist boundary. Day 32 ran twice with identical branch counts and appears once in these totals. On day 17, 30,364 of the 31,239 proposed splits were worthwhile. The 114,686 day-labeled dispatches through day 24 matched the uninstrumented profile by location, system and workgroup count. Another 208 dispatches belonged to firm reviews. Timings below come from uninstrumented builds.

The original split scorer entered its expensive branch for 322,079 rows on day 16 and 331,568 on day 17. The new version packs those rows before scoring. The two dispatches used 10,214 workgroups in total, down from 32,554. The sorter skips the split ranking on merge days.

A separate experiment split settlement into a preparation pass and a pass over changed wallets. The first pass still had to align jobs and supplies for households whose cash and population matched. It took 15.10 ms/day and the second pass took 8.94 ms/day. The two-day profile rose from 774.20 to 783.54 ms/day, so the release keeps one settlement pass.

### GPU time in the audit phase

The release profile covers days 16 and 17 with incremental checks. The first five rows cover separate sets of passes, including concurrent work and any associated list packing or sorting. The ledger pass includes ring checks and cohort counts. The full replay above includes host time and full audits.

| GPU passes (ms/day) | Previous | Updated |
| --- | ---: | ---: |
| Staffing and splits | 30.87 | 23.92 |
| Sort and match | 10.39 | 9.27 |
| Rank and allocate | 32.59 | 15.94 |
| Ledger pass | 2.48 | 2.53 |
| Other audit passes | 17.47 | 17.48 |
| Total audit passes | 93.80 | 69.14 |

### Complete warm profile

The GPU was busy for 768.83 ms/day and idle for 29.26 ms/day. This table assigns each time interval once across all 11,585 compute dispatches. A kernel that always overlaps other work has zero exclusive time. For example, the pass containing `settle_households` took 16.37 ms/day including concurrent work. The audit table above covers part of this same timeline. Totals use unrounded measurements.

| Time (ms/day) | Previous | Updated |
| --- | ---: | ---: |
| deliver_baskets | 154.28 | 161.34 |
| find_crowds | 55.56 | 56.30 |
| settle_wallet | 31.66 | 32.19 |
| bank_crew_pay | 23.40 | 25.11 |
| rank_mergers | 31.95 | 12.47 |
| estimate_mergers | 0.00 | 2.40 |
| shortlist | 0.00 | 0.02 |
| choose_mergers | 0.00 | 0.02 |
| weigh_divisions | 14.27 | 5.67 |
| settle_households | 15.15 | 0.00 |
| Other systems running alone | 334.52 | 349.59 |
| Shared passes | 108.52 | 121.52 |
| Short gaps | 2.19 | 2.20 |
| GPU idle | 29.23 | 29.26 |
| Elapsed | 800.71 | 798.09 |

All 115 selected GPU library cases and 41 integration cases passed on Metal. The merger tests include an empty quota, original random draws, equal full scores with different lower bounds and a fallback where the winning pair starts outside the shortlist. The integration cases include 30 days of household moves with conservation checks and rollback after arithmetic faults. The GPU wealth benchmark also verified all one million rows.

### Full 20-day GPU timeline

A separate profile of days 5–24 recorded 114,894 compute dispatches. The GPU was busy for 711.61 ms/day. The rows below count overlapping intervals once. The profile includes submission tracing and full audits on days 10 and 20. The replay also forces a full audit on day 24. The primed replay above is the performance benchmark.

| GPU activity | ms/day |
| --- | ---: |
| deliver_baskets | 139.63 |
| find_crowds | 55.83 |
| settle_wallet | 26.64 |
| bank_crew_pay | 22.04 |
| move_people | 21.60 |
| pay_households | 19.31 |
| assess_households | 18.94 |
| collect_household_rent | 17.30 |
| Other systems running alone | 263.91 |
| Shared passes | 124.21 |
| Short gaps | 2.20 |
| GPU idle | 39.06 |
| Elapsed | 750.68 |

The repeat profiles used the two release binaries back to back. Each row shows a separate measurement. The ranking row includes the extra sort and packing passes. The elapsed times vary across runs, including on the same binary.

| Days 5–24 (ms/day) | Fixed first | Adaptive first | Fixed repeat | Adaptive repeat |
| --- | ---: | ---: | ---: | ---: |
| Rank and allocate | 18.70 | 16.37 | 19.34 | 16.44 |
| All group decisions | 49.13 | 47.66 | 50.88 | 48.15 |
| Delivery including shared passes | 135.63 | 141.18 | 141.60 | 142.84 |
| Elapsed | 731.36 | 748.07 | 749.90 | 750.68 |

The fixed cutoff had the lower median in the primed replay. The adaptive cutoff reduced the time spent ranking pairs in both sets of profiles and avoided 17 full ranking passes that the fixed cutoff would have required after day 24. These measurements do not establish an end-to-end speedup over the fixed version. In the primed replay the unmodified shopping phase averaged 431.84 ms/day with adaptive ranking and 421.08 with fixed ranking.

### Reproduce the matching comparison

Use the saved primed replay from `0cfd99da` with label `metal-savings`. Run the profile twice and use the second capture to exclude cold shader compilation.

```sh
cargo build --release --locked --bin bad_econ
target/release/bad_econ replay --people 1000000000 --groups 1000000 --warmup 4 --days 20 --audit-every 10 --repeat 2 --workgroup 64 --prime --label metal-matching
target/release/bad_econ compare-replays "$BASELINE" "$PREVIOUS" "$CURRENT"
target/release/bad_econ profile --people 1000000000 --groups 1000000 --skip 15 --days 2 --audit-every 10 --workgroup 64 --label matching-profile
target/release/bad_econ profile --people 1000000000 --groups 1000000 --skip 4 --days 20 --audit-every 10 --workgroup 64 --label matching-window
```

## Savings checks and labor decisions

The median fell from **780.86 to 765.30 ms/day** and the mean from **757.44 to 742.27 ms/day**. All 40 paired days were faster than the original measurements at `e22fe5ea`. The largest mean savings came from `Commitment` (8.87 ms/day) and `ProvisionPurchase` (5.94 ms/day).

| One billion people | Previous release | Previous release repeated | Updated |
| --- | ---: | ---: | ---: |
| Trial 1 median (ms/day) | 780.71 | 840.20 | 765.30 |
| Trial 2 median (ms/day) | 781.28 | 780.56 | 765.31 |
| Overall median (ms/day) | 780.86 | 800.39 | 765.30 |
| Overall mean (ms/day) | 757.44 | 793.23 | 742.27 |
| Commitment mean (ms/day) | 60.90 | 63.03 | 52.03 |
| ProvisionPurchase mean (ms/day) | 426.30 | 446.33 | 420.36 |
| Peak memory in use (GB) | 7.394 | 7.468 | 7.468 |
| Peak memory reserved (GB) | 8.310 | 8.310 | 8.310 |

The repeat shows how much timing varied between runs. The comparison uses the original pair of trials, which had similar medians. Both updated trials matched the original day-4 state, daily events, frontier depths, audit days and final state hash `f7d9260ea7118c373a13d3d0199747a6dce5aefc5d4909ff475c17eeea75a518`. Full audits ran on days 10, 20 and 24. Daily checks and rollback remain enabled.

### Paying for pooled purchases

For [grouped savings purchases](../crates/markets/src/market/posting.rs), the first pass records the price, original random draws and the number of units each buyer can afford before checking savings. A packed list brings buyers with positive quantities together for the wealth calculation. The next pass divides the purchases in the original seat order. It includes buyers who can receive goods through pooled funding even when they cannot pay directly. The final list includes only actual deliveries.

The compiler selects the quoting or allocation work for each shader. The plan only schedules the extra passes for grouped savings purchases. Income-funded purchases and individual shoppers keep their existing paths. The final delivery calculation still reads each household's current wallet.

| Pooled purchase split on days 16 and 17 | Previous ms/day | Updated ms/day |
| --- | ---: | ---: |
| Initial grouped calculation | 26.09 | 11.95 |
| List, rank, scan and pack candidates | 0.00 | 0.78 |
| Check savings | 0.00 | 4.57 |
| Allocate funded and shared units | 0.00 | 2.35 |
| Total | 26.09 | 19.66 |

### Deciding who stays on strike

The [labor kernel](../crates/labor/src/workers.rs) reads the current crew capacity as it advances through seats, including contracts created during a walkout. It skips the two wealth scans that estimate how many workers can keep striking when nobody intends to walk out or strike pay covers today's food cost. The strike fund and contract updates share the same test for a walkout or breakaway. The pass containing `take_crews_sides` went from 15.18 to 5.48 ms/day including overlapping work.

### What the GPU executed

Across days 16 and 17, the release profile recorded 11,511 compute dispatches across 558 generated Metal shaders, up from 11,427 across 556. A separate diagnostic build counted active lanes and group visits using the [shader probes described below](#inside-the-kernels). The diagnostic dispatches matched the release profile by location, system and workgroup count. All timings come from uninstrumented builds.

| Work over both days | Previous | Updated |
| --- | ---: | ---: |
| Eligible savings quotes | 2,276,335 | 2,276,335 |
| SIMD groups processing those quotes | 308,451 | 71,142 |
| Active lanes at that check | 23.06% | 99.99% |
| Seats scanned for labor decisions | 48,000,000 | 8,722,220 |
| Staffed seats reaching the decision | 1,349,742 | 1,349,742 |
| Wallet checks for strike endurance | 1,349,742 | 1,412 |
| Wealth-band visits across both strike cost thresholds | 18,647,584 | 19,464 |
| Delivered parcels | 5,789,246 | 5,789,246 |
| Living-standard measurements during delivery | 171,729,080 | 171,729,080 |

The remaining 706 strike endurance checks per day average 3.18% active lanes at that branch. The low percentage reflects how rarely workers now need the calculation. The labor pass is faster because it avoids almost all of those checks.

### Warm profile with savings checks

The release profile covers days 16 and 17. The GPU was busy for 771.48 ms/day and idle for 29.23. The following table assigns each interval to a single system or to shared work. The preceding step totals include overlap and should be read separately. All scan and packing kernels are in the other systems or shared rows here. Totals use unrounded times.

| Time (ms/day) | Previous | Updated |
| --- | ---: | ---: |
| deliver_baskets | 146.75 | 154.28 |
| find_crowds | 55.61 | 55.56 |
| rank_mergers | 31.89 | 31.95 |
| settle_wallet | 31.54 | 31.66 |
| bank_crew_pay | 23.38 | 23.40 |
| divide_hauls | 26.09 | 11.95 |
| check_savings | 0.00 | 4.42 |
| share_savings | 0.00 | 2.35 |
| take_crews_sides | 7.71 | 5.48 |
| Other systems running alone | 346.98 | 339.73 |
| Shared passes | 114.38 | 108.52 |
| Short gaps | 2.17 | 2.19 |
| GPU idle | 28.05 | 29.23 |
| Elapsed | 814.54 | 800.71 |

Delivery appears higher in the exclusive column because 6.90 ms/day previously overlapped other work. Including overlaps, delivery went from 153.65 to 154.28 ms/day. It remains the largest single GPU cost. Three other experiments used the million-wallet `cargo gpu-wealth` benchmark. Choosing the conversion width once per merge scan took 53.32 ms, combining insertion and removal moves took 66.70 ms and a narrow proportional split took 56.79 ms. The reference took 49.61 ms. The release keeps the previous band storage and arithmetic.

All 114 selected GPU library tests and 38 integration cases passed. The savings test checks 512 quotes by passing the original price and draw to a second kernel. Other cases cover grouped purchases, strike funds, hunger, checkpoint replay and rollback after arithmetic faults.

### Reproduce the comparison

Use the previous primed replay from `e22fe5ea` with label `metal-payroll`. Run the profile twice and use the second capture after shader compilation.

```sh
cargo build --release --locked --bin bad_econ
target/release/bad_econ replay --people 1000000000 --groups 1000000 --warmup 4 --days 20 --audit-every 10 --repeat 2 --workgroup 64 --prime --label metal-savings
target/release/bad_econ compare-replays "$BASELINE" "$PREVIOUS" "$CURRENT"
target/release/bad_econ profile --people 1000000000 --groups 1000000 --skip 15 --days 2 --audit-every 10 --workgroup 64 --label savings-profile
cargo test --release --locked -p bad_econ_world --lib -- savings_quotes_reuse_food_reserves_with_new_prices_and_draws_on_gpu
cargo test --release --locked --test integration -- groups::people_who_shop_together groups::unions_fight groups::a_strike_fund
```

## Packed crew payments and GPU work

The median fell from **805.95 to 780.86 ms/day**. All 40 paired days were faster than at `9fd7932d`. The mean saving was 24.50 ms/day, of which 24.37 ms/day came from the work payment phase. Both trials matched the original Metal starting state, daily events, frontier depths, audit schedule and day-24 hash `f7d9260ea7118c373a13d3d0199747a6dce5aefc5d4909ff475c17eeea75a518`.

| Replay | Before | Packed payroll |
| --- | ---: | ---: |
| Trial 1 median (ms/day) | 805.91 | 780.71 |
| Trial 2 median (ms/day) | 805.96 | 781.28 |
| Overall median (ms/day) | 805.95 | 780.86 |
| Overall mean (ms/day) | 781.94 | 757.44 |
| WorkPayment mean (ms/day) | 99.79 | 75.42 |
| ProvisionPurchase mean (ms/day) | 426.61 | 426.30 |
| Audit mean (ms/day) | 140.05 | 140.29 |
| Peak memory in use (GB) | 7.468 | 7.394 |
| Peak memory reserved (GB) | 8.275 | 8.310 |

### Why packing helps payroll

This version of [crew payroll](../crates/markets/src/settlement/payroll.rs) settled every seat and cleared the amounts owed. It listed one credit for each crew that received money. The list carried the worker's unique reference and shortfall through packing. The [wallet draw](../crates/world/src/purses.rs) used that worker's row to preserve the random sequence. The engine now [generates both passes](#automatic-kernel-splitting).

On days 16 and 17, 760,722 of 2,000,000 crew rows received money. They were spread across 61,204 of 62,500 groups of 32 lanes. Packing reduced the number of groups entering the wallet code to 23,774. Listing and packing together cost 0.88 ms/day. Applying credits cost 23.38 ms/day. The entire step fell from **49.63 to 24.26 ms/day**. All 114 selected GPU library tests and 24 integration tests passed. The GPU test `packed_pay_keeps_each_workers_credit_and_shortfall_on_gpu` puts one paid worker in every 64 rows, with a second employer unable to pay.

| Payroll operation | Visits over two days | Active lanes before | Active lanes after |
| --- | ---: | ---: | ---: |
| Apply a credit | 760,722 | 38.84% | 99.99% |
| Split workers into paid cohorts | 2,998,705 | 16.74% | 31.30% |
| Compare neighboring wealth bands | 9,504,096 | 10.04% | 17.44% |

### Inside the kernels

The warm profile recorded 11,427 compute launches across 556 generated Metal shaders over the two days. A separate diagnostic build counted visits at selected branches and loop bodies in the generated shaders. The probes covered 102 launches across 11 systems before packing and 40 launches across five systems after packing. Both captures included payroll and delivery. It summed the active lanes with `simd_sum(1u)` and counted one group with `simd_is_first()` at each visit. Active lane percentages divide lane visits by 32 times group visits at that site. These local counts cannot establish whole-GPU utilization, memory traffic, spills or machine instruction counts. The public Metal counter sets on this device exposed timestamps only.

Each diagnostic run matched the corresponding uninstrumented compute launches by location, system and workgroup count. All times here come from normal release builds. Counts below are daily averages. Inner loops can run many times in one invocation.

- **Basket delivery** launched 2,895,040 lanes for 2,894,623 parcels per day. The profiler's 26,041,650 nominal rows over both days describe the unpacked capacity. The parcel guard was already 99.99% full. Restocking took 87.86 ms/day, savings purchases 65.63 and other purchases 0.15. Together they occupied 153.65 ms/day including 6.90 ms shared with writes.
- **Wealth bands** split buyers according to what they could afford and what they received. Each time the wallet exceeded the seven funded bands, [the merge scan](../crates/world/src/purses/cohorts.rs) measured eight bands and compared seven neighboring pairs. The 10.73 million scans per day involved 85.86 million measurements, 75.13 million comparisons and about 515.19 million logarithm expressions in the shader source. Only 0.054% of measurements used the wide conversion. The measurement branches averaged 46.0% active lanes. In the largest restock shader, moving records during insertion and removal averaged 25.7% and 27.2%. A test that moved indices instead of records raised the million-wallet delivery benchmark from 49.45 to 67.62 ms, so the release retains the original record moves.
- **Shopping** visited 16 million potential group members per day in `find_crowds` at 63.6% active lanes. The pooled purchase split visited 8.04 million seats. Rechecking savings eligibility used 23.1% of the lanes at that branch.
- **Merger ranking** scored 257,646 actual pairs per day from a capacity of 1,041,666 rows. The active portion was contiguous and used 99.99% of the lanes reaching the score calculation.
- **Labor** scanned 24 million seats per day in the part of `take_crews_sides` that can change contracts. Only 674,871 reached the staffed and hired branch. The passes on either side of this loop saw different seat capacities. A fixed bound taken before the loop could miss new contracts.
- **Rail routing** checked 178.91 million destination stations per day with 89.6% active lanes. The inner loop considered 29.58 million track segments at 10.5% active lanes. The entire route kernel took about 9.15 ms/day.

### Warm profile with packed payroll

Days 16 and 17 contain incremental audits. The full replay above also covers the two review days and all three full audits. The warm profile recorded 786.49 ms/day busy and 28.05 ms/day idle. Each named system below counts only time when it ran alone. Shared passes appear once. The other systems row includes the scan and packing kernels. Totals use unrounded times.

| Time (ms/day) | Before | Packed payroll |
| --- | ---: | ---: |
| `deliver_baskets` | 146.98 | 146.75 |
| `find_crowds` | 55.70 | 55.61 |
| `rank_mergers` | 32.01 | 31.89 |
| `settle_wallet` | 31.43 | 31.54 |
| `divide_hauls` | 26.03 | 26.09 |
| `bank_crew_pay` | 49.63 | 23.38 |
| `list_crew_pay` | 0.00 | 0.70 |
| `collect_household_rent` | 22.42 | 22.42 |
| `pay_households` | 22.21 | 22.34 |
| `move_people` | 20.29 | 20.12 |
| Other systems running alone | 292.72 | 289.12 |
| Shared passes | 110.55 | 114.38 |
| Short gaps | 2.18 | 2.17 |
| GPU idle | 28.49 | 28.05 |
| Elapsed | 840.64 | 814.54 |

### Reproduce the payroll comparison

Save the primed replay from `9fd7932d` with label `metal-payout`. Run the profile command twice and keep the second recording to exclude cold shader compilation. The standard profiler records timing and launch counts. The shader site counts above came from a separate instrumented build.

```sh
cargo build --release --locked --bin bad_econ
target/release/bad_econ replay --people 1000000000 --groups 1000000 --warmup 4 --days 20 --audit-every 10 --repeat 2 --workgroup 64 --prime --label metal-payroll
target/release/bad_econ compare-replays "$BASELINE" "$PREVIOUS" "$CURRENT"
target/release/bad_econ profile --people 1000000000 --groups 1000000 --skip 15 --days 2 --audit-every 10 --workgroup 64 --label payroll-profile
cargo test --release --locked -p bad_econ_markets --lib -- packed_pay_keeps_each_workers_credit_and_shortfall_on_gpu
```

## Wallet settlement and grouped purchases

The replay median went from **808.37 to 805.95 ms/day**. The mean went from **784.93 to 781.94 ms/day**. The seven wallet systems were active for 311.50 ms/day in the warm profile, down from 314.48. Of that time, 6.95 ms/day overlapped a GPU write. The table below assigns that interval to shared passes, leaving 304.55 ms/day attributable solely to wallet work.

When a wallet has too many wealth bands, the GPU compares neighboring bands to decide which two to merge. It now reads the occupied layers directly. If cash, bread, coal, wood, income and arrears all fit in 32 bits, it converts those values to floating point from 32-bit integers. Larger holdings use the existing 64-bit conversion. Stored balances and the merge formula stay the same.

Settlement reuses balances across consecutive calculations and sums the bands again after operations that can change the balance. When dividing a pooled purchase, the shader compiler selects the funding rule for the market. Individual shoppers still consult the funding rule for each item. In trials, storing extra purchase details between kernels increased overall time, so each delivery still uses its current wallet and original random draws.

| Measured replay | Previous | Latest |
| --- | ---: | ---: |
| Trial 1 median (ms/day) | 808.23 | 805.91 |
| Trial 2 median (ms/day) | 808.76 | 805.96 |
| Overall median (ms/day) | 808.37 | 805.95 |
| Overall mean (ms/day) | 784.93 | 781.94 |
| ProvisionPurchase mean (ms/day) | 429.91 | 426.61 |
| Peak memory in use (GB) | 7.468 | 7.468 |
| Peak memory reserved (GB) | 8.310 | 8.275 |

36 of 40 paired days were faster. Both trials matched the original Metal replay in starting state, daily events, frontier depths, audit schedule and day-24 hash. The 105 selected GPU library tests and 22 integration tests passed. The tests cover conversions across the 32-bit boundary, grouped purchases, crew wages, recovery from failed transactions and comparisons of incremental and full audits.

The warm profile covers days 16 and 17. GPU busy time went from 816.08 to 812.15 ms/day. Including overlaps, the basket delivery kernel went from 156.61 to 153.93 ms/day. Each individual system below counts only time when it ran alone. Overlaps appear once under shared passes. Totals use unrounded times.

| Warm profile (ms/day) | Previous | Latest |
| --- | ---: | ---: |
| `deliver_baskets` | 156.61 | 146.98 |
| `find_crowds` | 55.66 | 55.70 |
| `bank_crew_pay` | 50.27 | 49.63 |
| `rank_mergers` | 31.92 | 32.01 |
| `settle_wallet` | 31.71 | 31.43 |
| `divide_hauls` | 26.86 | 26.03 |
| `collect_household_rent` | 22.45 | 22.42 |
| `pay_households` | 22.32 | 22.21 |
| `assess_households` | 15.92 | 16.70 |
| `settle_households` | 15.20 | 15.18 |
| Other systems running alone | 279.06 | 281.13 |
| Shared passes | 105.94 | 110.55 |
| Short gaps | 2.15 | 2.18 |
| GPU idle | 25.57 | 28.49 |
| Elapsed | 841.64 | 840.64 |

### Reproduce the wallet settlement comparison

Use the primed replay from `e3465902` with label `metal-live`. Run the profile command twice and use the second measurement after shader compilation.

```sh
cargo build --release --locked --bin bad_econ
target/release/bad_econ replay --people 1000000000 --groups 1000000 --warmup 4 --days 20 --audit-every 10 --repeat 2 --workgroup 64 --prime --label metal-payout
target/release/bad_econ compare-replays "$BASELINE" "$PREVIOUS" "$CURRENT"
target/release/bad_econ profile --people 1000000000 --groups 1000000 --skip 15 --days 2 --audit-every 10 --workgroup 64 --label payout-profile
```

## Rail route search and column access

The warmed `draw_carrier_routes` kernel fell from **18.67 to 9.14 ms/day** (51.0% less time). On day 16 it took 8.85 ms, down from 18.19 ms. On day 17 it took 9.43 ms, down from 19.15 ms. These totals include both route launches on each day.

After checking which carriers need new routes, the engine records the current operating track counts once. The route search uses those counts throughout the pass. The shader compiler allocates one slot per station assigned to a lane, up to eight slots. Each lane tracks pending and settled stations in two bit masks. It compares only pending candidates, skips edges to settled destinations and writes each destination once. Searches that need more slots use the existing table algorithm.

For systems with a complete access trace, the engine keeps the layout of each column the shader reads, writes or uses to form an address. Forming an address alone creates no data dependency. Raw access and incomplete traces keep their broader layouts. This reduces launch metadata while preserving buffer offsets and persistent storage. The timings below include both changes.

| Measured replay | Previous | Latest |
| --- | ---: | ---: |
| Trial 1 median (ms/day) | 817.21 | 808.23 |
| Trial 2 median (ms/day) | 818.39 | 808.76 |
| Overall median (ms/day) | 818.39 | 808.37 |
| Overall mean (ms/day) | 793.79 | 784.93 |
| ProvisionPurchase mean (ms/day) | 437.25 | 429.91 |
| Peak memory in use (GB) | 7.468 | 7.468 |
| Peak memory reserved (GB) | 8.310 | 8.310 |

39 of 40 paired days were faster. Both trials matched the original Metal replay in starting state, daily events, frontier depths, audit schedule and day-24 hash. The 417 selected GPU library tests and 22 integration tests passed. They include a comparison of every route field against the table algorithm on a 65-station network, parallel tracks with equal costs, private access rights, and column selection with and without an optional table.

The separate warm profile covers days 16 and 17. GPU busy time fell from 826.92 to 816.08 ms/day. Individual systems below include only intervals when they ran alone. Overlaps count once under shared passes. Short gaps cover up to five microseconds each. Totals use unrounded times.

| Warm profile (ms/day) | Previous | Latest |
| --- | ---: | ---: |
| `deliver_baskets` | 157.11 | 156.61 |
| `find_crowds` | 55.62 | 55.66 |
| `bank_crew_pay` | 50.42 | 50.27 |
| `rank_mergers` | 32.09 | 31.92 |
| `settle_wallet` | 31.84 | 31.71 |
| `draw_carrier_routes` | 18.67 | 9.14 |
| Other systems running alone | 367.23 | 372.67 |
| Shared passes | 111.79 | 105.94 |
| Short gaps | 2.17 | 2.15 |
| GPU idle | 25.31 | 25.57 |
| Elapsed | 852.23 | 841.64 |

### Reproduce the rail comparison

Use the primed replay from `afdeb861` with label `metal-transitions`. Run the profile command twice and use the second measurement after shader compilation.

```sh
cargo build --release --locked --bin bad_econ
target/release/bad_econ replay --people 1000000000 --groups 1000000 --warmup 4 --days 20 --audit-every 10 --repeat 2 --workgroup 64 --prime --label metal-live
target/release/bad_econ compare-replays "$BASELINE" "$PREVIOUS" "$CURRENT"
target/release/bad_econ profile --people 1000000000 --groups 1000000 --skip 15 --days 2 --audit-every 10 --workgroup 64 --label live-profile
```

## Household relief assessment

The assessment kernel took **15.93 ms/day**, down **1.69 ms/day (9.6%)** from 17.62 in the warm profile. Day 16 went from 17.75 to 16.06 ms and day 17 from 17.49 to 15.80 ms. Both measurements cover the assessment kernel running alone.

Assessment now settles the wallet once and uses the resulting membership and bread balances to calculate relief. The shader compiler selects the grouped or ungrouped code from the available tables. Households with several members use the band calculation and skip a second estimate for the whole household. Empty bands contribute no bread. The payment pass still reconciles the current wallet and uses its own random draw.

| Measured replay | Previous | With relief change |
| --- | ---: | ---: |
| Trial 1 median (ms/day) | 819.51 | 817.21 |
| Trial 2 median (ms/day) | 819.40 | 818.39 |
| Overall median (ms/day) | 819.40 | 818.39 |
| Overall mean (ms/day) | 795.13 | 793.79 |
| WorkPayment mean (ms/day) | 101.58 | 100.00 |
| Peak memory in use (GB) | 7.468 | 7.468 |

33 of the 40 paired daily measurements were faster. Both trials matched the original Metal run in starting state, event counts, frontier depths, audit schedule and final hash. All 80 selected GPU library tests and 10 GPU integration tests passed.

The separate profile averaged 852.23 ms/day on days 16 and 17. GPU work took 826.92 ms/day and idle time took 25.31 ms/day. The corresponding previous times were 827.86 and 26.68 ms/day. Other kernels and overlapping passes vary between runs.

### Reproduce the relief comparison

Use the primed replay from `b7dca074` with label `metal-scans`.

```sh
cargo build --release --locked --bin bad_econ
target/release/bad_econ replay --people 1000000000 --groups 1000000 --warmup 4 --days 20 --audit-every 10 --repeat 2 --workgroup 64 --prime --label metal-transitions
target/release/bad_econ compare-replays "$BASELINE" "$PREVIOUS" "$CURRENT"
target/release/bad_econ profile --people 1000000000 --groups 1000000 --skip 15 --days 2 --audit-every 10 --workgroup 64 --label bands-profile
```

## Compile-time GPU specialization

The median fell from **825.51 to 819.40 ms/day** and the mean from **800.29 to 795.13 ms/day**. All 40 measured days ran faster than the corresponding day in the previous build. The median is still 319.40 ms above the 500 ms milestone.

Both trials matched the original Metal replay and the wallet initialization build in starting state, daily events, frontier depths, audit schedule and final state hash. All 79 selected GPU tests passed on Metal. The new test checks that each group starts at zero and that 64-bit carries agree with the shared-memory path, including at the maximum lane value. Three GPU integration tests also passed, covering pooled shopping, rollback and recovery.

| Release measurement | Wallet initialization | Specialized kernels |
| --- | ---: | ---: |
| Trial 1 median (ms/day) | 825.93 | 819.51 |
| Trial 2 median (ms/day) | 825.51 | 819.40 |
| Mean on review days (ms/day) | 997.90 | 992.14 |
| Mean on other days (ms/day) | 778.33 | 773.24 |
| Peak in use (GB) | 7.468 | 7.468 |
| Peak reserved (GB) | 8.310 | 8.310 |

The engine selects a native prefix sum for supported 32-bit workgroup tallies when compiling the shader. Other types and devices retain the shared-memory implementation. Each radix pass uses the zeroed array that CubeCL supplies for its digit counts.

Within a fixed 32-lane group, the engine uses the GPU's inclusive prefix sum for 32-bit counts. To sum the 64-bit weights of preceding lanes it splits each weight into 27, 27 and 10 bits. Even 32 copies of the largest 27-bit value sum to less than 2³². The shader computes an exclusive prefix for each piece and combines the results at their original bit positions. Checked totals still report overflow. In the generated Metal source for the three splits in `divide_hauls`, nine native exclusive scans replaced 30 lane shuffles. These counts describe the generated source. Actual instruction counts depend on the Metal compiler.

The compiler expands the eight band writes for purchases and wages. Other wallet operations retain a loop. Expanding these writes for every operation increased the time spent on rent and public benefits in the preliminary profile.

### Daily wall time

These are means over the 40 measured days, in milliseconds per day. Positive savings indicate a faster build. The outside time includes firm reviews. Totals and changes use unrounded measurements.

| Phase | Previous | Latest | Saved |
| --- | ---: | ---: | ---: |
| ProvisionPurchase | 439.97 | 437.50 | +2.47 |
| Audit | 140.55 | 140.48 | +0.07 |
| WorkPayment | 101.89 | 101.58 | +0.31 |
| Commitment | 62.59 | 60.71 | +1.89 |
| Observation | 32.17 | 31.91 | +0.27 |
| Outside phase timers | 21.55 | 21.40 | +0.15 |
| Proposal | 0.42 | 0.41 | +0.01 |
| PhysicalClose | 0.39 | 0.39 | <0.01 |
| Opening | 0.39 | 0.38 | <0.01 |
| AccountsDecisions | 0.37 | 0.38 | -0.01 |
| **Daily wall clock** | 800.29 | 795.13 | +5.16 |

### GPU time by type of work

The separate warm profile covers days 16 and 17. Each interval contributes once. Time is in milliseconds per day.

| Work | Previous | Latest | Saved |
| --- | ---: | ---: | ---: |
| Wallet systems | 317.67 | 316.48 | +1.19 |
| Sort, scan and list operations | 33.43 | 30.16 | +3.26 |
| Other individual systems | 387.55 | 383.65 | +3.89 |
| Other shared passes | 93.22 | 95.41 | -2.19 |
| Short gaps | 2.15 | 2.16 | <0.01 |
| GPU idle | 25.26 | 26.68 | -1.41 |
| Elapsed | 859.28 | 854.54 | +4.74 |

The wallet group covers delivery, wage deposits, wallet settlement, household settlement, rent collection, benefit assessment and public payments. It includes all the work those seven systems perform. The sorting group covers key generation, radix ranking and scattering, prefix scans, list packing and row gathering. Intervals shared entirely within one group stay in that group. Other overlaps appear under other shared passes. Short gaps are at most five microseconds.

Within these totals, `rank_digits` running alone changed from 11.37 to 9.34 ms/day, `divide_hauls` from 27.81 to 27.04 and `deliver_baskets` from 158.24 to 156.60. The Metal System Trace on this machine did not expose register spills or occupancy for this workload.

### Reproduce the specialization comparison

Save the previous release replay with label `metal-wallets`. Run the profile after the primed replay so the shader cache is warm.

```sh
cargo build --release --locked --bin bad_econ
target/release/bad_econ replay --people 1000000000 --groups 1000000 --warmup 4 --days 20 --audit-every 10 --repeat 2 --workgroup 64 --prime --label metal-scans
target/release/bad_econ compare-replays "$BASELINE" "$PREVIOUS" "$CURRENT"
target/release/bad_econ profile --people 1000000000 --groups 1000000 --skip 15 --days 2 --audit-every 10 --workgroup 64 --label scans
```

## Wallet initialization

Removing two redundant clearing loops cut the median from **854.10 to 825.51 ms/day** (3.3%). Every measured day ran faster than the same day in the corresponding previous trial. Savings ranged from 13.13 to 38.52 ms and averaged **26.71 ms/day**. The 500 ms milestone still requires a 39.4% reduction in the median.

CubeCL initializes local arrays to zero when it creates them. The wealth and household routines also wrote zero into each slot in a loop. Both routines now use the initial values directly. The change preserves the number of wealth bands, the order of purchases and the audit schedule.

| Release measurement | Selective firm reviews | Wallet initialization |
| --- | ---: | ---: |
| Trial 1 median (ms/day) | 852.79 | 825.93 |
| Trial 2 median (ms/day) | 855.27 | 825.51 |
| Overall median (ms/day) | 854.10 | 825.51 |
| Overall mean (ms/day) | 826.99 | 800.29 |
| Mean on review days (ms/day) | 1,026.02 | 997.90 |
| Mean on the other 36 days (ms/day) | 804.88 | 778.33 |
| Peak in use (GB) | 7.488 | 7.468 |
| Peak reserved (GB) | 8.310 | 8.310 |

Both trials matched the original Metal baseline and the firm review build in initial state, audit mode, phase events, frontier depths and final state hash. All 39 selected GPU tests passed. The sparse wallet test restored populated balances, replaced them with empty bands and checked that every saved word was zero.

### Mean wall time across both trials

Each row shows milliseconds per simulated day. Positive savings mean the new build ran faster. The time outside the phase timers includes scheduled firm reviews. The totals use unrounded samples.

| Phase | Previous | Latest | Saved |
| --- | ---: | ---: | ---: |
| ProvisionPurchase | 458.69 | 439.97 | +18.72 |
| Audit | 142.62 | 140.55 | +2.07 |
| WorkPayment | 107.05 | 101.89 | +5.16 |
| Commitment | 62.65 | 62.59 | +0.06 |
| Observation | 32.68 | 32.17 | +0.51 |
| Outside phase timers | 21.69 | 21.55 | +0.14 |
| Proposal | 0.43 | 0.42 | +0.01 |
| PhysicalClose | 0.40 | 0.39 | +0.01 |
| Opening | 0.40 | 0.39 | +0.01 |
| AccountsDecisions | 0.39 | 0.37 | +0.02 |
| **Daily wall clock** | 826.99 | 800.29 | +26.71 |

### GPU measurements on days 16 and 17

These two days were profiled separately with warm shader caches. Times are in milliseconds per day. Each interval counts once, with overlapping work under shared passes. Short gaps of at most five microseconds count toward GPU busy time.

| System or interval | Previous | Latest | Saved |
| --- | ---: | ---: | ---: |
| deliver_baskets | 177.34 | 158.24 | +19.09 |
| bank_crew_pay | 55.03 | 50.30 | +4.73 |
| find_crowds | 55.83 | 55.72 | +0.11 |
| rank_mergers | 33.22 | 31.92 | +1.30 |
| settle_wallet | 31.99 | 31.54 | +0.45 |
| divide_hauls | 27.95 | 27.81 | +0.14 |
| Other individual systems | 367.51 | 376.20 | -8.70 |
| Shared passes | 110.63 | 100.13 | +10.50 |
| Short gaps | 2.15 | 2.15 | -0.01 |
| GPU idle | 25.55 | 25.26 | +0.29 |
| **Elapsed** | 887.18 | 859.28 | +27.90 |

The two-day profile measured **19.09 ms/day** less in basket delivery and **4.73 ms/day** less in crew wage deposits. The delivery benchmark with one million wallets went from 52.23 to 50.94 ms. It exercises a single purchase per household. The replay includes purchases across multiple markets and days.

### Reproduce the wallet comparison

Keep the firm review release replay with label `metal-review`. Run the profile after the primed replay to use the warmed shaders.

```sh
cargo gpu-wealth
cargo build --release --locked --bin bad_econ
target/release/bad_econ replay --people 1000000000 --groups 1000000 --warmup 4 --days 20 --audit-every 10 --repeat 2 --workgroup 64 --prime --label metal-wallets
target/release/bad_econ compare-replays "$BASELINE" "$PREVIOUS" "$CURRENT"
target/release/bad_econ profile --people 1000000000 --groups 1000000 --skip 15 --days 2 --audit-every 10 --workgroup 64 --label wallets
```

## Firm reviews

The mean across 40 days went from **840.27 to 826.99 ms/day**. Firm reviews run every tenth day. Their effect is easiest to see on days 10 and 20. The median across all days changed from 853.35 to 854.10 ms/day. The 500 ms milestone and the longer-term goal of 100 ms/day remain open.

| Release measurement | Household shopping | Selective firm reviews |
| --- | ---: | ---: |
| Trial 1 median (ms/day) | 853.56 | 852.79 |
| Trial 2 median (ms/day) | 853.35 | 855.27 |
| Overall median (ms/day) | 853.35 | 854.10 |
| Mean on day 10 (ms) | 1,080.18 | 944.27 |
| Mean on day 20 (ms) | 1,238.59 | 1,107.77 |
| Mean on review days (ms/day) | 1,159.39 | 1,026.02 |
| Mean on the other 36 days (ms/day) | 804.82 | 804.88 |
| Overall mean (ms/day) | 840.27 | 826.99 |
| Peak in use (GB) | 7.696 | 7.488 |
| Peak reserved (GB) | 8.612 | 8.310 |

GPU readback over each 20-day window fell from 359.75 MB to 246.19 MB. The mean on review days fell by 133.37 ms. Ordinary days changed by +0.06 ms on average.

The review reads the fields needed to choose mergers across all firms. Once those decisions are made, it fetches the full ledger only for affected sites. The original site identities determine which rows receive changes. Independent markets can choose mergers concurrently, and their results retain the original market order. The engine compares changed blocks of balances before preparing GPU updates.

### Time within the day-10 review

These wall times come from separate warmed day-10 profiles. The review runs after the daily phase timers stop. Daily replay times above already include the review and its checks. The enclosing timer includes setup between steps.

| Review step | Previous ms | Latest ms |
| --- | ---: | ---: |
| Read firm data | 103.79 | 37.79 |
| Choose mergers | 48.01 | 23.82 |
| Read full accounts for selected firms | Included in first step | 10.53 |
| Read connections | 6.88 | 3.56 |
| Settle firms | 80.66 | 43.94 |
| Prepare updates | 40.80 | 21.44 |
| Commit updates and check results | 81.95 | 82.23 |
| **Review time** | **362.59** | **224.03** |

Both Metal trials matched the original baseline and the household shopping release in starting state, audit mode, per-phase event counts, frontier depths and final state hash. All five selected registry tests passed on Metal. The review test compared all account fields for affected firms against a complete download, exercised a balance above 32 bits and checked the result against a full registry rebuild. The other tests covered group changes, births, migration, registry indexes and rollback.

### Reproduce the review comparison

Keep the previous replay with label `metal-shopping`. Run the release on an otherwise idle GPU. Run the profile twice after a shader change so the second capture uses the warm cache.

```sh
cargo build --release --locked --bin bad_econ
target/release/bad_econ replay --people 1000000000 --groups 1000000 --warmup 4 --days 20 --audit-every 10 --repeat 2 --workgroup 64 --prime --label metal-review
target/release/bad_econ compare-replays "$BASELINE" "$PREVIOUS" "$CURRENT"
target/release/bad_econ profile --people 1000000000 --groups 1000000 --skip 9 --days 1 --audit-every 10 --workgroup 64 --label day-10
```

## Household performance

This earlier comparison covers the household shopping release before the firm review changes.

The median fell from **881.43 to 853.35 ms/day** across 40 measured days per build (3.2% less time). The mean fell from 899.97 to 840.27 ms/day (6.6% less time). The fastest day took 661.59 ms. The 500 ms milestone still needs a 41.4% cut in the median. The longer-term goal is under 100 ms/day.

| Release build | Trial 1 median (ms) | Trial 2 median (ms) | Median (ms) | Peak in use (GB) | Peak reserved (GB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before household changes | 1,374.64 | 1,371.40 | 1,374.64 | 8.030 | 9.005 |
| First household optimizations | 1,089.29 | 1,089.36 | 1,089.29 | 8.159 | 9.073 |
| Compact balances and shorter crew scans | 918.84 | 919.47 | 918.84 | 7.849 | 9.543 |
| Reused wealth curves and fewer fuel quotes | 881.43 | 881.29 | 881.43 | 7.849 | 9.543 |
| Household shopping and initial capacity | 853.56 | 853.35 | 853.35 | 7.696 | 8.612 |

### Shopping and checkpoint costs

| Mean time (ms) | Previous | Latest |
| --- | ---: | ---: |
| Day 5 after restoring the checkpoint | 1,670.16 | 691.72 |
| Of which outside phase timers | 1,030.30 | 0.01 |
| Days 6–24 | 859.44 | 848.09 |
| All measured days | 899.97 | 840.27 |

A diagnostic replay showed three storage shortages on the first day after restoring the day-4 checkpoint. Extra crew contracts needed 6,013 slots, a savings balance exceeded 32 bits and the shared `Actor::Occasional` partition requested 953,347 slots. The engine rewinds to the last audited state when storage grows. Phase timers cover the successful attempt. The wall clock includes retries and the scheduled reviews on days 10 and 20.

For scenarios averaging at least 256 people per group, savings balances start at 64 bits. The allocator budgets for all rows in the `Actor::Occasional` partition and extra contracts for one in 16 groups at startup or one in 128 at checkpoint restore. These sizing estimates come from the Metal trace. Normal growth and rollback still apply when demand exceeds the estimates.

Household shopping now records which wealth bands have enough bread when it sets the shopping allowance. The mask replaces a redundant household count. Each price quote still uses the current price, spending goal and original random draw. Delivery recalculates affordability against the current wallet. It handles all nonbuyers in a single merge step per band. Wallets requiring a debit or a population adjustment are processed together with their original household draws.

An eight-lane delivery experiment took 94.52 ms for one million synthetic households. Parallel sorting took 101.20 ms. The original single-lane version took 55.59 ms and the combined merge path took 52.24 ms. The workgroup sweep from 32 to 256 threads changed the original result by less than 0.4 ms. The release keeps one lane per household and workgroups of 64.

### Earlier household changes

The GPU keeps all eight wealth bands inline for scenarios averaging at least 64 people per population row. Smaller groups use a sparse overflow pool. The first household changes also stop allocation iterations at a fixed point, specialize staple deliveries and carry the original random draw through regrouping.

For large households the GPU initially stores bread, coal, wood, arrears and accumulated hardship days in 32-bit columns. An overflow rewinds the simulation, widens the affected column and retries the day. The redistribution kernel reads each source band once and splits it across consecutive destination bands. Integer division handles the common one-word dividend without a switch. Crew scans can stop after four slots when the row has no extra contracts. A union chapter update reserves the row once for all seven fields.

When a household makes a payment or receives benefits, the GPU computes the wealth curve for each band once and reuses it to find the payment or benefit per person. Affordability checks that only need a headcount skip splitting the money. Households skip pricing fuel they have already ruled out. Delivery uses the same loop for buyers receiving the regular quantity and those receiving one extra unit.

During the earlier wealth-curve work the fastest experimental build measured 877.11 ms/day. Two further experiments measured 881.39 ms/day with a shared fractional multiplier and 881.99 ms/day with a separate bread shortage calculation. Neither showed a clear improvement. The wealth-curve row uses the rebuilt release with both experiments removed.

### Time across the entire replay

These means cover all 40 measured days. Each interval contributes once, with rounding to two decimal places. The time outside the phase timers includes retries, reviews and synchronization.

| Phase | Mean ms/day |
| --- | ---: |
| ProvisionPurchase | 458.93 |
| Audit | 142.45 |
| WorkPayment | 107.05 |
| Commitment | 62.43 |
| Outside phase timers | 34.99 |
| Observation | 32.85 |
| Proposal | 0.42 |
| PhysicalClose | 0.40 |
| Opening | 0.40 |
| AccountsDecisions | 0.37 |
| **Daily wall clock** | **840.27** |

Trial 2 medians were 486.36 ms for ProvisionPurchase, 142.35 ms for Audit and 110.66 ms for WorkPayment. The median outside ProvisionPurchase was 353.99 ms/day. Phase medians generally occur on different days.

### GPU time on days 16 and 17

Each column averages two profiled days in milliseconds per day. Every interval between consecutive GPU pass boundaries counts once. When several systems were active, the entire interval goes under shared passes. Short gaps of up to five microseconds count toward GPU busy time. Both days ran incremental checks. The 40-day comparison above also covers review days and full audits.

| System | Previous | Latest |
| --- | ---: | ---: |
| deliver_baskets | 177.55 | 177.35 |
| bank_crew_pay | 54.59 | 55.10 |
| find_crowds | 60.71 | 50.41 |
| rank_mergers | 33.15 | 33.09 |
| settle_wallet | 42.28 | 31.94 |
| divide_hauls | 25.43 | 27.80 |
| pay_households | 22.89 | 22.91 |
| collect_household_rent | 22.66 | 22.87 |
| move_people | 20.37 | 20.28 |
| draw_carrier_routes | 18.84 | 18.76 |
| assess_households | 19.04 | 17.94 |
| seek_stall | 15.35 | 16.09 |
| settle_households | 15.66 | 15.58 |
| take_crews_sides | 14.90 | 15.25 |
| choose_carriers | 15.96 | 14.49 |
| weigh_divisions | 14.29 | 14.34 |
| age_cohorts | 12.48 | 12.48 |
| rank_digits | 11.39 | 11.38 |
| pack_blocks | 9.25 | 9.94 |
| seek_openings | 8.74 | 8.74 |
| balance_wallets | 0.00 | 2.62 |
| Other single-system passes | 146.36 | 148.87 |
| Shared passes | 108.86 | 111.25 |
| Short gaps | 2.14 | 2.18 |
| **GPU busy** | 872.89 | 861.66 |
| GPU idle | 21.01 | 26.10 |
| **Elapsed** | 893.91 | 887.76 |

The five largest systems running alone took 347.895 ms/day. The other systems running alone took 400.340 ms/day. Shared passes took 111.250 ms/day, short gaps 2.178 ms/day and idle time 26.098 ms/day. Together they account for **887.761 ms/day** before rounding. The remaining 513.769 ms/day of GPU busy time includes passes where these systems overlapped with other systems.

The two wallet passes used 34.57 ms/day combined, down from 42.28 ms/day. Packing the list of wallets also takes time. Packing operations across all systems appear in the GPU totals above. Shopper searches running alone fell from 60.71 to 50.41 ms/day. Counting the intervals when other systems were also active, search time fell from 66.59 to 61.37 ms/day. Those overlapping intervals already appear under shared passes. The faster synthetic delivery result did not produce a clear reduction in basket delivery time in the full simulation.

#### GPU work outside the five largest entries

This table splits the remaining **513.769 ms/day** of busy time by phase. Each interval is counted once. If passes overlap across phases, their time appears under multiple phases. Passes shared within one phase stay in that phase even if a top-five system was active.

| Phase | Mean ms/day |
| --- | ---: |
| Provision purchase | 253.921 |
| Audit | 62.472 |
| Work payment | 60.483 |
| Observation | 33.491 |
| Commitment | 32.455 |
| Opening | 24.213 |
| Physical close | 19.394 |
| Between phases | 14.248 |
| Accounts decisions | 5.801 |
| Proposal | 3.482 |
| Short gaps | 2.178 |
| Multiple phases | 1.630 |
| **Other GPU work** | **513.769** |

### Reproduce the household comparison

Run `cargo gpu-wealth` to check a million synthetic households after an edit. The command warms up the GPU and takes seven synchronized samples of each calculation. It checks buyer counts against a full split of each wealth band, verifies the amount spent and checks that people and holdings survive delivery. On this Mac the command took 12.78 seconds with a 6.02-second incremental build, then 4.00 seconds on a warm rerun.

The release comparison below uses the complete simulation. Keep the reference runs labeled `baseline` and `metal-households` and run each build separately.

```sh
cargo build --release --locked --bin bad_econ
target/release/bad_econ replay --people 1000000000 --groups 1000000 --warmup 4 --days 20 --audit-every 10 --repeat 2 --workgroup 64 --prime --label metal-shopping
target/release/bad_econ compare-replays "$BASELINE" "$PREVIOUS" "$CURRENT"
target/release/bad_econ profile --people 1000000000 --groups 1000000 --skip 15 --days 2 --audit-every 10 --workgroup 64 --label shopping
```

## Earlier ownership comparison

Each build ran separately with a full untimed window to warm the shader cache. Each regenerated its own starting state. No other benchmark or GPU test ran alongside the measured trials. Memory figures use decimal GB and the largest end-of-day allocator sample across both trials. Daily medians include all 40 samples.

| Build | Trial 1 median (ms) | Trial 2 median (ms) | Median (ms) | Peak in use (GB) | Peak reserved (GB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline `78d3f82a` | 1,375.82 | 1,348.40 | 1,368.53 | 7.654 | 8.678 |
| Original guards `4b25eefc` | 1,563.01 | 1,557.63 | 1,561.84 | 9.316 | 10.354 |
| Revised checks | 1,374.64 | 1,371.40 | 1,374.64 | 8.030 | 9.005 |

The original guards added 193.31 ms/day and 1.661 GB in use. The revised build saved 187.20 ms/day (12.0%) and 1.286 GB against the original guards. It remained 6.11 ms/day above the baseline. These differences include all code changes between the builds. Per-instruction atomic latency cannot be inferred from them.

### Second-trial phase medians

| Build | ProvisionPurchase (ms) | Audit (ms) | WorkPayment (ms) |
| --- | ---: | ---: | ---: |
| Baseline `78d3f82a` | 741.35 | 245.54 | 211.23 |
| Original guards `4b25eefc` | 840.73 | 265.16 | 229.77 |
| Revised checks | 731.88 | 241.04 | 200.85 |

## Earlier day-5 profiles

On day 5, ProvisionPurchase used 517.35 ms of GPU time with the original guards and 465.71 ms with the revised checks. Basket delivery was the largest kernel in the first profile. Packed consumers now use the dispatch count published by the GPU when the workgroup width matches and no output listing needs initialization. This reduced the 11 basket delivery launches from 179,047 to 25,862 workgroups.

The table gives GPU busy milliseconds from four separate day-5 profiles. No batches were lost or timed by the host. Passes can overlap, so these figures should not be added. The first revision includes the shared invoice reduction, packed dispatch and whole-wallet reservations. Regrouping adds whole-row claims for household transfers, their crews and purchasing actors. Revised checks also reserve whole rows for contract renewal and the recipient of crew wages.

| System | Original guards | First revision | Regrouping | Revised checks |
| --- | ---: | ---: | ---: | ---: |
| `deliver_baskets` | 165.95 | 134.44 | 128.31 | 128.42 |
| `find_crowds` | 115.87 | 113.97 | 113.41 | 113.74 |
| `divide_hauls` | 37.85 | 34.12 | 33.55 | 33.15 |
| `settle_wallet` | 38.80 | 33.39 | 33.24 | 33.23 |
| `bank_crew_pay` | 81.08 | 73.96 | 73.64 | 73.13 |
| `move_people` | 31.05 | 27.11 | 22.73 | 22.97 |
| `finish_work` | 28.73 | 27.90 | 27.65 | 23.45 |
| `record_sales` | 2.08 | 1.82 | 2.64 | 1.66 |

The largest ownership mark reservation through day 5 was 578,467,224 bytes for `move_people` before the regrouping change. Regrouping brought this to 181,152,000 bytes for `finish_work`. The final profile reported 126,302,720 bytes for `ship_exports`. These figures cover the live mark buffer, including warmup. The full-window allocator peak also includes temporary buffers, tables, sparse partitions and rollback storage.

Before the regrouping change, a primed replay measured 1,391.95 ms/day and 9.047 GB in use. After regrouping and before changing contract renewal and payroll, the same replay measured 1,380.28 ms/day and 7.816 GB in use. The final change cut the median another 5.64 ms/day while peak memory in use rose by 0.214 GB. Both versions peaked on day 13. The day-5 mark buffer shrank by 54.85 MB, so its size alone cannot explain this increase. Small timing differences can reflect run-to-run variation.

### Cost of uncontended claims

The [ownership benchmark](claim_cost.rs) wrote the same 32 fields on one million rows with a 64-thread workgroup. It verified every value and rotated the three kernels over 15 synchronized samples per method. Direct writes took 0.556 ms median, per-cell claims took 1.563 ms and whole-row claims took 0.585 ms. Each claim includes bounds checks and the atomic acquisition loop. The whole-row path acquired one million marks compared with 32 million on the per-cell path. Competing writes, mixed access and different column keys have separate correctness tests.

## Cross-checks

The household shopping build passed 86 selected GPU library tests and 10 integration tests on Metal. These include a comparison of repriced orders with full recalculation for 512 wallets, initial memory estimates for large groups, growth of sparse tables, pooled purchases, rent arrears, the 63-day woodland scenario and rollback after an audit failure.

Both trials matched the previous release and the original Metal baseline on day number, audit mode, phase order, event counts, frontier depths and final state hash. The measured starting state, arithmetic profile and policy table also matched. Only Commitment and WorkPayment reported nonzero events or frontier depth. The two phase pairs below give the shared values for every measured trial.

| Identifier | Value |
| --- | --- |
| Scenario | `a548bbcd17b373bd480a818d38d774c5825c95d5d83b857980764d27f25943f3` |
| State hash version | `bad-econ/state/CubekV2/v60` |
| Metal day 4 | `7b8238a4ec815f156a2a92a014b1f40bad00bf4f986f2b769e9907e2017f6a81` |
| Metal day 24 | `f7d9260ea7118c373a13d3d0199747a6dce5aefc5d4909ff475c17eeea75a518` |
| Vulkan day 24 (RTX 5090 reference run) | `c97d995fcdee6d5dbc1d838574b4824b05e0dd8fd24e8ca87bf65e913a0df6f7` |

The Vulkan day-24 hash differs even for the unchanged Metal baseline. The reference does not include the Vulkan day-4 hash. Comparing `start.state_hash`, `start.scenario_hash` and `start.state_hash_version` from that replay would establish whether the runs already differ at the start of the measured window.

## Daily samples for each revision

The two reference columns record the prescribed command without `--prime` on an early revision, before adding checks on pooled estimates and mixed column selections. Its median was 1,414.02 ms and peak in use was 9.047 GB. The revised checks and all four household builds used primed windows. The shopping, review and wallet columns come from separate replays with no concurrent builds or GPU tests.

| Day | Audit | Reference 1 (ms) | Reference 2 (ms) | Revised 1 (ms) | Revised 2 (ms) | Households 1 (ms) | Households 2 (ms) | Compact 1 (ms) | Compact 2 (ms) | Curves 1 (ms) | Curves 2 (ms) | Shopping 1 (ms) | Shopping 2 (ms) | Review 1 (ms) | Review 2 (ms) | Wallets 1 (ms) | Wallets 2 (ms) | Commitment events | Depth | WorkPayment events | Depth |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | incremental | 2,237.46 | 2,241.06 | 2,199.42 | 2,196.49 | 1,818.31 | 1,816.96 | 1,724.79 | 1,725.85 | 1,672.33 | 1,667.99 | 689.50 | 693.94 | 687.31 | 702.90 | 674.18 | 675.16 | 411,566 | 143 | 320,226 | 170 |
| 6 | incremental | 1,064.32 | 1,065.49 | 1,051.78 | 1,052.81 | 848.42 | 847.95 | 707.60 | 708.10 | 681.83 | 682.12 | 661.59 | 661.59 | 662.25 | 663.17 | 645.44 | 644.44 | 412,377 | 188 | 316,610 | 194 |
| 7 | incremental | 2,347.08 | 1,058.48 | 1,049.15 | 1,047.73 | 844.29 | 847.71 | 698.61 | 699.13 | 673.14 | 673.23 | 664.48 | 663.19 | 663.31 | 662.09 | 643.85 | 641.77 | 425,476 | 193 | 316,812 | 204 |
| 8 | incremental | 1,087.97 | 1,069.38 | 1,054.23 | 1,052.93 | 850.30 | 846.38 | 705.90 | 704.64 | 678.91 | 676.54 | 668.73 | 668.94 | 669.69 | 669.84 | 649.43 | 647.97 | 454,255 | 208 | 343,991 | 210 |
| 9 | incremental | 1,067.48 | 1,066.89 | 1,065.98 | 1,056.51 | 851.18 | 851.36 | 702.68 | 704.17 | 676.46 | 677.19 | 668.96 | 669.98 | 668.03 | 670.99 | 646.78 | 646.80 | 459,935 | 210 | 342,459 | 241 |
| 10 | full | 1,599.51 | 1,494.85 | 1,476.81 | 1,474.44 | 1,259.76 | 1,265.92 | 1,114.18 | 1,113.59 | 1,083.00 | 1,086.08 | 1,080.31 | 1,080.06 | 934.83 | 953.71 | 916.90 | 915.19 | 471,688 | 248 | 359,355 | 268 |
| 11 | incremental | 1,155.69 | 1,152.03 | 1,146.96 | 1,144.09 | 912.10 | 913.03 | 754.24 | 755.40 | 727.84 | 729.94 | 714.15 | 711.55 | 710.35 | 715.42 | 690.02 | 690.34 | 471,673 | 267 | 355,530 | 292 |
| 12 | incremental | 1,304.03 | 1,308.47 | 1,289.34 | 1,292.10 | 1,020.65 | 1,020.36 | 859.13 | 859.35 | 826.15 | 826.48 | 814.18 | 813.82 | 815.47 | 812.80 | 785.09 | 784.79 | 489,670 | 303 | 371,631 | 373 |
| 13 | incremental | 1,257.27 | 1,259.27 | 1,242.26 | 1,245.44 | 989.69 | 991.07 | 831.24 | 831.89 | 798.22 | 799.14 | 789.01 | 787.84 | 788.77 | 790.18 | 761.84 | 762.15 | 506,695 | 372 | 396,238 | 396 |
| 14 | incremental | 1,342.99 | 1,335.15 | 1,317.79 | 1,318.89 | 1,052.90 | 1,052.88 | 889.00 | 889.38 | 854.63 | 853.77 | 841.33 | 842.39 | 841.61 | 844.24 | 813.72 | 814.15 | 549,781 | 413 | 444,456 | 437 |
| 15 | incremental | 1,330.78 | 1,328.38 | 1,308.62 | 1,311.54 | 1,045.30 | 1,046.97 | 877.20 | 877.54 | 841.47 | 842.23 | 827.39 | 827.42 | 827.02 | 828.17 | 797.06 | 798.58 | 563,893 | 435 | 474,661 | 439 |
| 16 | incremental | 1,372.24 | 1,373.04 | 1,361.75 | 1,353.35 | 1,082.39 | 1,081.39 | 914.28 | 914.26 | 877.92 | 876.51 | 865.78 | 864.31 | 863.97 | 866.30 | 838.14 | 836.87 | 605,176 | 452 | 517,908 | 406 |
| 17 | incremental | 1,527.13 | 1,410.73 | 1,387.53 | 1,389.46 | 1,096.19 | 1,097.34 | 923.40 | 924.69 | 884.95 | 886.06 | 874.40 | 874.79 | 875.37 | 873.93 | 845.46 | 845.42 | 603,554 | 451 | 529,919 | 442 |
| 18 | incremental | 1,436.46 | 1,437.06 | 1,418.78 | 1,418.74 | 1,125.40 | 1,125.05 | 951.86 | 951.86 | 911.48 | 910.94 | 898.79 | 898.64 | 899.30 | 898.59 | 867.10 | 866.71 | 617,212 | 447 | 536,527 | 432 |
| 19 | incremental | 1,438.68 | 1,438.37 | 1,428.33 | 1,422.35 | 1,126.08 | 1,127.65 | 949.42 | 949.55 | 910.70 | 909.28 | 898.59 | 898.80 | 898.22 | 900.25 | 866.05 | 869.66 | 619,809 | 433 | 546,871 | 575 |
| 20 | full | 1,783.13 | 1,779.44 | 1,749.89 | 1,752.05 | 1,457.73 | 1,462.77 | 1,289.50 | 1,287.40 | 1,247.64 | 1,247.37 | 1,238.81 | 1,238.37 | 1,107.00 | 1,108.54 | 1,078.26 | 1,081.24 | 653,810 | 596 | 581,087 | 623 |
| 21 | incremental | 1,434.40 | 1,417.30 | 1,402.81 | 1,403.50 | 1,106.70 | 1,108.50 | 934.18 | 936.30 | 898.59 | 896.53 | 887.36 | 886.63 | 881.42 | 880.30 | 851.77 | 853.82 | 659,051 | 620 | 598,445 | 611 |
| 22 | incremental | 1,438.55 | 1,450.92 | 1,422.34 | 1,422.25 | 1,124.42 | 1,126.16 | 953.16 | 951.67 | 910.36 | 912.62 | 900.33 | 900.43 | 900.59 | 899.33 | 869.13 | 870.37 | 694,842 | 507 | 627,818 | 623 |
| 23 | incremental | 1,437.99 | 1,440.41 | 1,430.54 | 1,424.70 | 1,123.02 | 1,122.89 | 950.54 | 950.57 | 911.10 | 908.64 | 898.14 | 898.35 | 897.69 | 898.37 | 869.60 | 869.10 | 710,533 | 625 | 638,479 | 655 |
| 24 | full | 1,468.42 | 1,467.65 | 1,450.62 | 1,454.99 | 1,149.63 | 1,149.08 | 976.73 | 976.75 | 934.95 | 934.54 | 924.01 | 924.11 | 924.48 | 924.00 | 893.41 | 893.76 | 738,782 | 661 | 661,462 | 666 |

## Reproduce the earlier ownership comparison

Build each revision separately, keep other GPU work idle and give each run a distinct label. The replay and profile commands work for the baseline and guarded builds too. The ownership benchmark and the replay comparison require the revised code.

```sh
cargo build --release --locked --bin bad_econ
target/release/bad_econ replay --people 1000000000 --groups 1000000 --warmup 4 --days 20 --audit-every 10 --repeat 2 --workgroup 64 --prime --label metal-verified
cargo run --release --locked --example claim_cost
target/release/bad_econ profile --people 1000000000 --groups 1000000 --skip 4 --days 1 --audit-every 10 --workgroup 64 --label crew-profile
```

Once the reference and guarded runs have been recorded, [compare the saved trials](performance.md#check-saved-replays) with the current executable.

```sh
target/release/bad_econ compare-replays "$BASELINE" "$PREVIOUS" "$CURRENT"
```
