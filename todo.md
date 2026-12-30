# Engine work and verification

## Cash and inventory guarantees

The compiler checks [declared settlement equations and ownership rules](crates/world/conservation.md). The GPU still verifies the rows and amounts used at execution time. Keep daily conservation checks and rollback enabled while extending the proofs.

- [x] Prove that every accepted trade contributes exactly once to both the buyer charge and the seller receipt across kernel boundaries. Cover split runs, missing keys, duplicate accounts and partial fills.
- [x] Establish bounds for aggregate invoice amounts, balances and stock movements. A single 32-bit quantity times a 32-bit price fits in 64 bits. A sum of those products can overflow. Keep checked arithmetic wherever input limits cannot establish a bound.
- [x] Identify writes whose destinations are provably disjoint across rows, keys, lanes and partitions. Skip ownership marks only for those writes. Retain collision detection for data-dependent destinations.
- [x] Add a compile-fail example and a valid counterpart for each new guarantee. Run `cargo test --release --locked -p bad_econ_world --doc` and the affected GPU tests. Verify that malformed inputs restore the last audited state.

The [invoice reduction](crates/world/conservation.md#coverage-of-invoice-runs) computes the buyer increment and seller proceeds together. The compiler checks each step and the GPU checks actual keys and arithmetic. Run `cargo gpu-claims` for a focused Metal or Vulkan check after an edit.

## Performance at one billion people

- [ ] Reach **under 100 ms per simulated day** at 1,000,000 population groups. The latest Metal second-trial medians are 444.65 ms for `ProvisionPurchase`, 139.98 ms for `Audit` and 77.89 ms for `WorkPayment`. The earlier Vulkan reference measured 268, 73 and 62 ms respectively.
- [x] Measure the cost of ownership checks against commit `78d3f82a` on the same idle GPU with the same shader cache conditions. The earlier baseline measured 387 ms per day and 7.60 GB peak in use. Compact marks reduced the guarded build from 11.25 GB to 9.25 GB. Investigate the remaining memory overhead and time spent on atomic operations.
- [x] Compare both trials' daily event counts, frontier depths and final state hashes before accepting an optimization. Keep the review days and full audits in the measured window.

On the Apple M5 Pro the original guards measured 1,561.84 ms/day. Revised ownership checks brought this down to 1,374.64 ms/day. Household optimizations lowered the median to 1,089.29 ms/day. Smaller balances, faster division and shorter crew scans brought it to 918.84 ms/day. Reusing wealth curves and skipping unnecessary fuel quotes reduced it to 881.43 ms/day.

The household shopping release measured **853.35 ms/day median** and **840.27 ms/day mean** with **7.696 GB** peak memory in use. Reserving space for large households removed three retries on day 5, bringing that day from 1,670.16 to 691.72 ms on average. On days 6–24, average time fell from 859.44 to 848.09 ms/day.

The firm review release averaged **826.99 ms/day** with a **854.10 ms/day median** and **7.488 GB** peak memory in use. Reading full accounts only for sites involved in mergers and processing independent markets concurrently brought the mean on review days from 1,159.39 to 1,026.02 ms.

The wallet initialization release measured **825.51 ms/day median** and **800.29 ms/day mean** with **7.468 GB** peak memory in use. Removing redundant clears of household arrays reduced basket delivery from 177.34 to 158.24 ms/day in the separate two-day profile.

Shader specialization for prefix sums and household writes measured **819.40 ms/day median** and **795.13 ms/day mean** with **7.468 GB** peak memory in use.

Reusing settled household balances for relief reduced assessment from 17.62 to 15.93 ms/day in the warm profile. The full replay measured **818.39 ms/day median** and **793.79 ms/day mean** with **7.468 GB** peak memory in use.

The [rail route search and column access changes](examples/metal-replay.md#rail-route-search-and-column-access) brought route search from 18.67 to 9.14 ms/day in the warm profile. The full replay measured **808.37 ms/day median** and **784.93 ms/day mean** with **7.468 GB** peak memory in use.

The [wallet settlement and grouped purchase changes](examples/metal-replay.md#wallet-settlement-and-grouped-purchases) brought the time with at least one wallet kernel running from 314.48 to 311.50 ms/day in the warm profile. The full replay measured **805.95 ms/day median** and **781.94 ms/day mean** with **7.468 GB** peak memory in use. Both trials matched the original Metal run in events, frontier depths, audits and final state hash.

[Packing crew payments](examples/metal-replay.md#packed-crew-payments-and-gpu-work) cut the payroll step from 49.63 to 24.26 ms/day including packing. The full replay measured **780.86 ms/day median** and **757.44 ms/day mean** with **7.394 GB** peak memory in use. Both trials matched the original Metal run. Basket delivery still took 153.65 ms/day including overlap, with 10.73 million wealth-band merges per day.

[Packed savings checks and shorter labor scans](examples/metal-replay.md#savings-checks-and-labor-decisions) brought the median to **765.30 ms/day** and the mean to **742.27 ms/day**, with **7.468 GB** peak memory in use. The pooled purchase split took 19.66 ms/day including packing. Labor decisions took 5.48 ms/day including overlap. Both Metal trials matched the original replay. The interim milestone of 500 ms/day remains open.

### Reproduce the reference run

```sh
cargo build --release --locked --bin bad_econ
target/release/bad_econ replay --people 1000000000 --groups 1000000 --warmup 4 --days 20 --audit-every 10 --repeat 2 --workgroup 64 --output target/engine-replay.json
```

On an RTX 5090 using Vulkan, days 5 through 24 measured **482.33 ms median** across two trials. Both matched the earlier baseline's events, frontier depths and day-24 hash `c97d995fcdee6d5dbc1d838574b4824b05e0dd8fd24e8ca87bf65e913a0df6f7`. GPU load varied between runs. See [GPU performance experiments](examples/performance.md) for controlled comparisons.

## Metal verification

- [x] Run the same replay on Apple hardware. Record the device, backend, workgroup size, daily times and peak memory in [the Metal report](examples/metal-replay.md).
- [x] Compare the day-24 hash with Vulkan. Metal already differs at `78d3f82a`.
- [ ] Compare the day-4 starting hash with Vulkan and locate the first recorded difference. The Vulkan reference above contains only the day-24 hash. With the full Vulkan replay report, run `target/release/bad_econ compare-replays target/vulkan.json target/metal-savings.json`.
- [x] Run GPU tests for competing claims, shared buffers, packed columns, invoice overflow, rollback, returning workers and the 63-day woodland farm scenario on Metal. Check that competing writes raise `DoubleClaim` and independent fields can still be updated concurrently.
