# Engine work remaining

## Cash and inventory guarantees

The compiler checks [declared settlement equations and ownership rules](crates/world/conservation.md). The GPU still verifies the rows and amounts used at execution time. Keep daily conservation checks and rollback enabled while extending the proofs.

- [ ] Prove that every accepted trade contributes exactly once to both the buyer charge and the seller receipt across kernel boundaries. Cover split runs, missing keys, duplicate accounts and partial fills.
- [ ] Establish bounds for aggregate invoice amounts, balances and stock movements. A single 32-bit quantity times a 32-bit price fits in 64 bits. A sum of those products can overflow. Keep checked arithmetic wherever input limits cannot establish a bound.
- [ ] Identify writes whose destinations are provably disjoint across rows, keys, lanes and partitions. Skip ownership marks only for those writes. Retain collision detection for data-dependent destinations.
- [ ] Add a compile-fail example and a valid counterpart for each new guarantee. Run `cargo test --release --locked -p bad_econ_world --doc` and the affected GPU tests. Verify that malformed inputs restore the last audited state.

## Performance at one billion people

- [ ] Reach **under 100 ms per simulated day** at 1,000,000 population groups. Profile `ProvisionPurchase` first. Its second-trial median was 268 ms, followed by `Audit` at 73 ms and `WorkPayment` at 62 ms.
- [ ] Measure the cost of ownership checks against commit `78d3f82a` on the same idle GPU with the same shader cache conditions. The earlier baseline measured 387 ms per day and 7.60 GB peak in use. Compact marks reduced the guarded build from 11.25 GB to 9.25 GB. Investigate the remaining memory overhead and time spent on atomic operations.
- [ ] Compare both trials' daily event counts, frontier depths and final state hashes before accepting an optimization. Keep the review days and full audits in the measured window.

### Reproduce the reference run

```sh
cargo build --release --locked --bin bad_econ
target/release/bad_econ replay --people 1000000000 --groups 1000000 --warmup 4 --days 20 --audit-every 10 --repeat 2 --workgroup 64 --output target/engine-replay.json
```

On an RTX 5090 using Vulkan, days 5 through 24 measured **482.33 ms median** across two trials. Both matched the earlier baseline's events, frontier depths and day-24 hash `c97d995fcdee6d5dbc1d838574b4824b05e0dd8fd24e8ca87bf65e913a0df6f7`. GPU load varied between runs. See [GPU performance experiments](examples/performance.md) for controlled comparisons.

## Metal verification

- [ ] Run the same replay on Apple hardware. Record the device, backend, workgroup size, daily times and peak memory. Compare the starting state and day-24 hash with Vulkan.
- [ ] Run GPU tests for competing claims, shared buffers, packed columns, invoice overflow, rollback, returning workers and the 63-day woodland farm scenario on Metal. Check that competing writes raise `DoubleClaim` and independent fields can still be updated concurrently.
