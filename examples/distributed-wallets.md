# Ranked savings settlement

The [checkout rule](../crates/markets/src/market/posting.rs) uses scalar settlement by default. Enable `bad_econ_markets/distributed-wallets` to use [ranked records](../crates/core/README.md#sharing-work-across-ranked-records) for eligible savings purchases. The remaining parcels go through the same scalar settlement. Both implementations run on the GPU.

## How the model describes a purchase

1. `#[filter(pending_delivery)]` selects parcels with a nonzero delivery. A `Ranks<Band>` parameter tells the engine which set of records belongs to each purchase. The model defines eight household bands. Position zero holds the people without cash, and the other positions hold funded ranks.
2. The [wallet calculation](../crates/world/src/purses/cohorts/distributed.rs) uses `sum`, `total` and `allocate` to count buyers and divide food reserves and claims. Differences of cumulative shares preserve integer rounding.
3. Each band can yield a waiting group, ordinary buyers and buyers who receive an extra unit. Both settlement paths use [the same delivery calculation](../crates/world/src/purses/cohorts.rs). The model supplies the pieces in order through `Portions`. The `RankedItem` implementation on `Holding` defines which pieces are present, how they sort, how to measure the loss of a merge and how to combine two holdings.
4. The engine returns a compacted record for each position. The wallet stores those records, and the rule uses `once` to clear each successfully delivered parcel.

## How the engine runs the rule

The [compiler](../crates/macros/src/model/external.rs) chooses the smallest supported execution width that covers the ranked key. The simulator supplies the number of bands through `Band`. On the tested Metal GPU, the engine assigns eight adjacent lanes to each selected row. At workgroup size 64, eight rows fit into a workgroup. The [runtime](../crates/core/src/operator/rows.rs) derives an indirect dispatch from the packed count and leaves the original count intact for scalar consumers.

The [ranked collection](../crates/core/src/groups/ranks.rs) first checks which pieces are present. Eight bands with three possible pieces each need 24 bits. The engine visits the set bits in order and transfers only those pieces. It handles larger collections in consecutive windows of up to 32 bits. If a single input supplies more than 32 pieces, the engine uses an ordered iterator. When the device uses a wider group, the engine gives spare participants zero weight.

The [sorter](../crates/core/src/groups/ranks/sorted.rs) keeps position zero separate. It inserts funded entries in stable order by updating their ranks while leaving existing records in place. Four bits per rank identify the storage slot. When the funded positions overflow, each entry computes its living standards once for that round. Adjacent entries compare those measurements, and a minimum reduction selects the lowest loss. Ties favor the earlier rank. The winning pair combines and frees one slot for reuse. The compiler shares a source address across nested fields during record transfers and preserves both halves of every 64-bit value.

## Eligibility and fallback

The rule checks the current wallet before writing. Membership must line up with the cash table, funded slots must be contiguous, and empty slots must have zero cash. Hunger and cold records must be empty. Population, planned quantities and price must fit in a 32-bit word. The rule checks the bitwise OR of each band’s cash, bread, coal, wood, income and arrears against `floor((u32::MAX - units) / 8)`. This conservative check bounds each column even if all eight bands merge and one receives the entire delivery. The ordinary settlement pass handles any rejected wallet with its original draws and quantity.

No recorded measurements, profiling data or training inputs affect these decisions.

## Correctness checks

The [mixed-wallet test](../crates/world/src/purses/cohorts/tests/distributed.rs) checks which wallets the ranked rule accepts, then compares every persisted field against scalar settlement after each of three passes over 8,195 rows. Cases include tied ranks, uneven deliveries, empty and partial wallets, four goods, zero units, hardship, inconsistent membership, stale balances and word boundaries.

The [engine tests](../crates/core/src/world/tests.rs) run a filtered rule twice over 1,003 rows to check empty, sparse, partial and dense selections, including invalidation after a write. They also exchange records across a 64-thread workgroup, check both halves of a 64-bit amount, exercise a tie between multiple minimum costs and verify a three-rank allocation at two execution widths.

The [ranked collection tests](../crates/core/src/groups/ranks/tests.rs) check 73 batches at each of six capacities (2, 7, 8, 10, 11 and 16). They compare the GPU result with a stable insertion and merge calculation, including empty batches, tied costs, multiple presence windows, and payloads that use the highest bit of a 64-bit word. Allocation cases include zero totals and weights whose sum exceeds 32 bits.

## Measurements on an Apple M5 Pro

### One million wallets

The focused benchmark uses one million aligned wallets with seven funded ranks and purchases of clothes. It excludes parcel selection and fallback. The baseline is the engine API migration at `0e21a50c`. Both builds used the same dependencies and release settings. The benchmark ran the baseline, the optimized build twice and the baseline again. Each process compared all 221 million wallet words, then took 20 pairs of samples with alternating launch order. All four comparisons matched.

| Build | Scalar median | Ranked median | Ranked wins |
| --- | ---: | ---: | ---: |
| Engine API migration | 50.868 ms | 69.885 ms | 0 of 40 |
| Packed ranks and shared measurements | 50.854 ms | 50.065 ms | 40 of 40 |

Packing ranks, skipping empty transfers, reusing merge measurements and simplifying allocation cut the ranked median by **19.820 ms (28.36%)**. The optimized ranked median was 1.55% lower than the scalar median in the same build.

### Full economy

The full replay represents one billion people in one million groups. Each build used Rust 1.97.1 in release mode, Metal and 64 threads per workgroup. After four warmup days and a priming window, each build ran two measured trials of days 5–24. The table lists builds in execution order. The scalar and optimized ranked builds share the same sources and differ by the `distributed-wallets` feature.

| Settlement | Trial 1 mean ms/day | Trial 2 mean ms/day | Mean ms/day | Median ms/day | Peak in use GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scalar | 693.475 | 693.785 | 693.630 | 712.281 | 7.329 |
| Ranked before packing | 709.466 | 709.877 | 709.672 | 729.372 | 7.725 |
| Ranked after packing | 697.544 | 696.766 | 697.155 | 716.763 | 7.725 |

The optimized build beat the first ranked build on all 40 matched days, saving **12.517 ms/day (1.76%)** on average. The full replay includes parcel selection and scalar fallback. The optimized ranked path took 3.525 ms/day (0.51%) longer than scalar and used 396.3 MB more peak memory. Scalar settlement remains the default. Timings are specific to this device and workload.

The six trials in the table and eight historical trials matched on starting state, audit schedule, phase order, event counts, frontier depths and final state. Each trial read back 246,191,936 bytes. The day-24 state hash was `f7d9260ea7118c373a13d3d0199747a6dce5aefc5d4909ff475c17eeea75a518`.

## Before the migration

The earlier hand-written implementation used an admission bit mask, packed slot metadata and explicit lane shuffles. Its focused medians were 47.769 ms scalar and 37.255 ms tiled. In the full replay that version averaged 689.534 ms/day scalar and 688.791 ms/day tiled. The source, compiler and generated GPU code have since changed. Use the measurements from `0e21a50c` above to isolate the effect of the engine optimizations.

## Reproduction

The focused benchmark uses the same one million aligned wallets for both kernels. The comparison resets wallets outside the timed interval, synchronizes the device, alternates launch order for 20 pairs, and compares the full wallet table after warmup. The regular wealth benchmark follows. The paired samples appear at the start of the output.

```sh
cargo run --locked --release -p bad_econ_world --example wealth_cost -- 64 --compare-wallets
cargo gpu-test -p bad_econ_world --lib -- distributed_savings_match
cargo gpu-core -- filtered_tiles records_cross_planes ranked_keys_split ranked_compaction
```

Run the two economy builds separately on an idle GPU. Set `SCALAR` and `RANKED` to the run IDs printed by the two replays. To reproduce the earlier ranked results, run the focused benchmark and the feature-enabled replay from a separate checkout of `0e21a50c`.

```sh
cargo build --locked --release --bin bad_econ -p bad_econ -p bad_econ_markets
target/release/bad_econ replay --people 1000000000 --groups 1000000 --warmup 4 --days 20 --audit-every 10 --repeat 2 --workgroup 64 --prime --label scalar
cargo build --locked --release --bin bad_econ -p bad_econ -p bad_econ_markets --features bad_econ_markets/distributed-wallets
target/release/bad_econ replay --people 1000000000 --groups 1000000 --warmup 4 --days 20 --audit-every 10 --repeat 2 --workgroup 64 --prime --label ranked
target/release/bad_econ compare-replays "$SCALAR" "$RANKED"
```

## Background

[Apple's M5 GPU guidance](https://developer.apple.com/videos/play/tech-talks/111431/) describes how register pressure and private memory affect occupancy. [CUB's logical warps](https://github.com/NVIDIA/cccl/blob/main/cub/cub/warp/warp_reduce.cuh) illustrate how multiple independent reductions can share a hardware group. The [earlier Metal experiments](metal-replay.md#wallet-experiments) cover replicated wallet state and scalar changes.
