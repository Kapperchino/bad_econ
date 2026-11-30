# Commercial network GPU measurements

The industrial scenario started with 1,000,000 people, 10,000 firms and seed 42. Both network modes ran for 1,000 days on an Apple M5 Pro using native Metal and a 64-thread default workgroup. Profiling day 9 exercised the profiling kernels before the first reported day. Each mode evolved independently.

## Longitudinal input markets

The cost per fill divides GPU time spent on input-market maintenance and search by the number of successfully fulfilled input purchases across all rounds that day. The rejection denominator counts brokered orders that passed buyer authorization and reached the seller.

| Day | Enabled µs/fill | Disabled µs/fill | Seller rejections / authorized | Rejection rate | Broker retry requests | Largest broker retry group |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 1.492 | 0.087 | 524 / 953 | 55.0% | 253 | 27 |
| 100 | 2.857 | 0.121 | 379 / 808 | 46.9% | 138 | 14 |
| 500 | 1.632 | 0.174 | 338 / 575 | 58.8% | 84 | 12 |
| 1,000 | 2.863 | 0.650 | 196 / 276 | 71.0% | 12 | 3 |

Across the four days, sellers rejected 1,437 of 2,612 buyer-authorized brokered orders. Insufficient stock accounted for every rejection. The sparse allocator processed 487 requests across 172 broker groups. The largest group contained 27 requests, below the 256-request threshold used to look for large batches. The existing retry allocator handled this workload.

On day 100 the producer order stage took 143.14 ms, initial broker allocation took 135.53 ms and retry allocation took 1.51 ms of device time. Stage timings can include compilation when a new kernel variant first runs.

## Frozen search

A version-37 checkpoint from the same population scale and seed supplied the end-of-day-99 state. Each day-100 round replayed its prepared buyer requests and live terms before settlement. One warm-up pair preceded four timed pairs with alternating execution order. All offer records and control words matched in every comparison. An ordinary replay from the same checkpoint produced the identical final day-100 state hash, `32238d81c1a75e93ba615846531c91ed575ba20c0236ac2e5a23dbf9d20192f0`. Index construction, snapshot copies and result checks were outside the device timing windows.

| Search | Market rounds | Sum of cached medians | Sum of uncached medians |
| --- | ---: | ---: | ---: |
| Established suppliers and brokers | 41 | 6.84 ms | 11.18 ms |
| Regional broker discovery | 41 | 17.63 ms | 20.38 ms |

The uncached lookups traversed all portfolio slots or scanned broker sites for the same eligible regions. Both arms used the same broker listings and freight terms. The frozen measurements isolate those two indexes. The longitudinal measurements include listing maintenance and allocation. The mix of buyers, sellers and successful orders can also change over time.

## Unprofiled day latency

A separate run of each mode measured 120 synchronized simulation days after five warm-up days. The p95 uses the nearest-rank definition.

| Network mode | Median | p95 |
| --- | ---: | ---: |
| Enabled | 248.3 ms | 263.7 ms |
| Disabled | 69.6 ms | 103.0 ms |

## Sampling verification

Native Metal and WGPU/WGSL on the same Apple M5 Pro produced identical integer log scores, weighted winners and actor-ID tie decisions for 16,384 candidate pairs. The vectors varied the good, seed, epoch and demand, including maximum 32-bit demand. All 66 GPU market regressions passed, including reversed buyer order, empty zones, intra-shard carries, merging shards, commission convergence and restoring version-36 and version-37 portfolios.

## Reproduction

```sh
cargo build --locked --release
python3 scripts/profile-commercial.py --people 1000000 --seed 42 --days 9,10,100,500,1000 --output target/benchmarks/commercial-pricing-final
python3 scripts/profile-commercial.py --frozen-checkpoint day-99.json --days 100 --output target/benchmarks/commercial-pricing-frozen
```

For unprofiled latency, use the same generated scenario with each value of `commercial_networks` and run `bad_econ benchmark --scenario SCENARIO.json --warmup 5 --days 120`. The frozen checkpoint used here has SHA-256 `8d79a016b6a090a90bc989355518227874539441d451da9f04854c48af0743bc`. Timing and rejection rates describe one GPU and seed.
