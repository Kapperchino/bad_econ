# Ranked savings settlement

The [checkout rule](../crates/markets/src/market/posting.rs) uses scalar settlement by default. Enable `bad_econ_markets/distributed-wallets` to use [ranked records](../crates/core/README.md#sharing-work-across-ranked-records) for eligible savings purchases. The remaining parcels go through the same scalar settlement. Both implementations run on the GPU.

## How the model describes a purchase

1. `#[filter(pending_delivery)]` selects parcels with a nonzero delivery. A `Ranks<Band>` parameter tells the engine which set of records belongs to each purchase. The model defines eight household bands. Position zero holds the people without cash, and the other positions hold funded ranks.
2. The [wallet calculation](../crates/world/src/purses/cohorts/distributed.rs) uses `sum`, `total` and `allocate` to count buyers and divide food reserves and claims. Differences of cumulative shares preserve integer rounding.
3. Each band can yield a waiting group, ordinary buyers and buyers who receive an extra unit. Both settlement paths use [the same delivery calculation](../crates/world/src/purses/cohorts.rs). The model supplies the pieces in order through `Portions`. The `RankedItem` implementation on `Holding` defines which pieces are present, how they sort, how to measure the loss of a merge and how to combine two holdings.
4. The engine returns a compacted record for each position. The wallet stores those records, and the rule uses `once` to clear each successfully delivered parcel.

## How the engine runs the rule

The [compiler](../crates/macros/src/model/external.rs) reads the size of the ranked key. On the tested Metal GPU, it assigns eight adjacent lanes to each selected row. At workgroup size 64, eight rows fit into a workgroup. The [runtime](../crates/core/src/operator/rows.rs) derives an indirect dispatch from the packed count and leaves the original count intact for scalar consumers.

The [ranked collection](../crates/core/src/groups/ranks.rs) maps the pieces in order and filters out empty ones. It keeps position zero separate, inserts funded entries in stable order and merges adjacent entries whenever the funded positions overflow. A minimum reduction selects the lowest loss, breaking ties by earlier rank. Generated record exchange handles neighboring entries, including 64-bit fields and nested records. When the device uses a wider group, the engine gives spare participants zero weight.

## Eligibility and fallback

The rule checks the current wallet before writing. Membership must line up with the cash table, funded slots must be contiguous, and empty slots must have zero cash. Hunger and cold records must be empty. Population, planned quantities and price must fit in a 32-bit word. The rule checks the bitwise OR of each band’s cash, bread, coal, wood, income and arrears against `floor((u32::MAX - units) / 8)`. This conservative check bounds each column even if all eight bands merge and one receives the entire delivery. The ordinary settlement pass handles any rejected wallet with its original draws and quantity.

No recorded measurements, profiling data or training inputs affect these decisions.

## Correctness checks

The [mixed-wallet test](../crates/world/src/purses/cohorts/tests/distributed.rs) checks which wallets the ranked rule accepts, then compares every persisted field against scalar settlement after each of three passes over 8,195 rows. Cases include tied ranks, uneven deliveries, empty and partial wallets, four goods, zero units, hardship, inconsistent membership, stale balances and word boundaries.

The [engine tests](../crates/core/src/world/tests.rs) run a filtered rule twice over 1,003 rows to check empty, sparse, partial and dense selections, including invalidation after a write. They also exchange records across a 64-thread workgroup, check both halves of a 64-bit amount, exercise a tie between multiple minimum costs and verify a three-rank allocation at two execution widths.

## Measurements on an Apple M5 Pro

The focused benchmark uses one million aligned wallets with seven funded ranks and purchases of clothes. It excludes parcel selection and fallback. Each of two processes checked all 221 million wallet words for equality and took 20 paired samples with alternating launch order. The median across the 40 pairs was **50.874 ms scalar** and **69.887 ms ranked**. The ranked version took 37.4% more time.

The release measurements used eight bands. The subsequent change allowing intermediate rank counts, such as three or seven, preserves the eight-band mapping. Its three-rank case was checked separately on the GPU.

The full replay represents one billion people in one million groups. Both builds used Rust 1.97.1 in release mode, Metal, 64 threads per workgroup and the same local compiler and scheduler changes. After four warmup days and a priming window, each build ran two measured trials of days 5–24. The scalar build ran first.

| Settlement | Trial 1 mean ms/day | Trial 2 mean ms/day | Mean ms/day | Median ms/day | Peak in use GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scalar | 694.309 | 693.855 | 694.082 | 712.670 | 7.329 |
| Ranked | 712.264 | 711.520 | 711.892 | 731.541 | 7.725 |

The ranked path changed mean time by +17.810 ms/day (+2.57%) and peak memory in use by +396.2 MB. Timings are specific to this device and workload.

The two current builds and the two earlier builds matched on starting state, audit schedule, phase order, event counts, frontier depths and final state across eight measured trials. Each trial read back 246,191,936 bytes. The day-24 state hash was `f7d9260ea7118c373a13d3d0199747a6dce5aefc5d4909ff475c17eeea75a518`.

## Before the migration

The earlier hand-written implementation used an admission bit mask, packed slot metadata and explicit lane shuffles. Its focused medians were 47.769 ms scalar and 37.255 ms tiled. In the full replay that version averaged 689.534 ms/day scalar and 688.791 ms/day tiled. These measurements describe the previous implementation. The source, compiler and generated GPU code have since changed.

## Reproduction

The focused benchmark uses the same one million aligned wallets for both kernels. The comparison resets wallets outside the timed interval, synchronizes the device, alternates launch order for 20 pairs, and compares the full wallet table after warmup. The regular wealth benchmark follows. The paired samples appear at the start of the output.

```sh
cargo run --locked --release -p bad_econ_world --example wealth_cost -- 64 --compare-wallets
cargo gpu-test -p bad_econ_world --lib -- distributed_savings_match
cargo gpu-core -- filtered_tiles records_cross_planes ranked_keys_split
```

Run the two economy builds separately on an idle GPU. Replace the run IDs in the final command with the ones printed by the two replays.

```sh
cargo build --locked --release --bin bad_econ -p bad_econ -p bad_econ_markets
target/release/bad_econ replay --people 1000000000 --groups 1000000 --warmup 4 --days 20 --audit-every 10 --repeat 2 --workgroup 64 --prime --label scalar
cargo build --locked --release --bin bad_econ -p bad_econ -p bad_econ_markets --features bad_econ_markets/distributed-wallets
target/release/bad_econ replay --people 1000000000 --groups 1000000 --warmup 4 --days 20 --audit-every 10 --repeat 2 --workgroup 64 --prime --label ranked
target/release/bad_econ compare-replays "$SCALAR" "$RANKED"
```

## Background

[Apple's M5 GPU guidance](https://developer.apple.com/videos/play/tech-talks/111431/) describes how long-lived registers and private memory affect occupancy. [CUB's logical warps](https://github.com/NVIDIA/cccl/blob/main/cub/cub/warp/warp_reduce.cuh) illustrate how multiple independent reductions can share a hardware group. The [earlier Metal experiments](metal-replay.md#wallet-experiments) cover replicated wallet state and scalar changes.
