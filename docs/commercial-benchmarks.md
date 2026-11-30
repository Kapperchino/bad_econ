# Commercial network GPU measurements

## Initial allocation on identical orders

The grouped allocator and the previous bitmap/radix allocator ran on the same prepared broker requests from a version-37 end-of-day-99 checkpoint. The GPU was an Apple M5 Pro running native Metal with 64 threads per workgroup. Each of the 52 matching rounds included one warm-up pair and four timed pairs in alternating order. The simulation checked every buyer grant and each broker's reserved units and orders after every trial. All matched. The ordinary and profiled day ended with the same state hash, `c632ef491ae16e577b3af6094fa2f902ce7f7ad7209a44c956b24758b596bf0f`.

| Operation | Sum of round medians | Reference | Reduction |
| --- | ---: | ---: | ---: |
| Initial allocation, grouped vs bitmap/radix | 1.62 ms | 8.34 ms | 80.5% |
| Established counterparties, indexed vs scanned | 8.21 ms | 14.55 ms | 43.5% |
| Regional discovery, indexed vs scanned | 18.80 ms | 24.19 ms | 22.3% |

Grouped allocation was faster in all 52 rounds. Allocation timing starts after request submission has populated both the active queue and the reference bitmap. Snapshot restoration and grant verification were also outside the timing windows.

## Supplier contention and follow-up purchases

The full commercial economy started with 1,000,000 people and 10,000 firms, seed 42. Day 9 warmed the profiling paths. The following four days count brokered orders that passed buyer authorization and reached a seller. A rejection shipped zero units. A partial fill shipped a positive quantity below the authorized amount.

| Day | Authorized | Rejected | Partial fills | Physical inventory shortfalls | Protected stock | Handling capacity | Capacity used by brokerage | Follow-up fills / queued buyers |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 4,019 | 2,969 | 84 | 3,053 | 0 | 4 | 0 | 877 / 4,050 |
| 100 | 1,915 | 1,389 | 58 | 1,378 | 55 | 23 | 0 | 562 / 1,316 |
| 500 | 1,074 | 790 | 24 | 782 | 17 | 12 | 3 | 464 / 946 |
| 1,000 | 447 | 314 | 9 | 237 | 73 | 11 | 2 | 223 / 443 |

Sellers rejected 5,462 of 7,455 authorized orders (73.3%). Partial fills and targeted retries recovered purchases, but supplier contention persisted. Physical stock fell short on 5,450 brokered orders. Freight funds fell short on zero. Constraints can overlap. The follow-up column counts both direct and brokered firm purchases in single-round input markets. Of 6,755 buyers with an authorized seller shortfall, 2,126 received a positive shipment on their follow-up. The earlier 55.0% rejection rate came from a different economic trajectory with a different number of attempts.

Of 1,487 active initial broker groups, 42 exceeded 32 requests. The daily maxima were 306, 75, 29 and 45. All 284 retry groups were below 256 requests, with a maximum of 133. On day 100, initial allocation took 1.72 ms and retry allocation took 2.17 ms. The paired frozen comparison above isolates the allocator change.

## Four-mode longitudinal comparison

All four modes completed 1,000 days. Each also ran separately for five warm-up days and 120 unprofiled measured days. On this GPU and seed, baseline search had the lowest median day latency. Direct relationships added 4.1 ms (5.5%) at the median. Full brokerage took 3.76 times as long as baseline.

| Scenario setting | Search and settlement | Median day | p95 day |
| --- | --- | ---: | ---: |
| `disabled` | Baseline supplier search and settlement | 74.7 ms | 83.1 ms |
| `relationships` | Baseline search with remembered direct suppliers and fulfillment history | 78.8 ms | 87.9 ms |
| `information` | Direct relationships and shared listings, with free introductions | 168.1 ms | 184.6 ms |
| `enabled` | Paid brokerage, sales and service staffing, producer offers to distributors, and seller-side partial fulfillment and follow-up | 280.5 ms | 293.2 ms |

| Day | Baseline µs/fill | Relationships µs/fill | Information µs/fill | Full brokerage µs/fill |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.084 | 0.117 | 0.518 | 1.600 |
| 100 | 0.118 | 0.164 | 1.003 | 1.940 |
| 500 | 0.165 | 0.288 | 1.672 | 1.776 |
| 1,000 | 0.526 | 1.000 | 4.764 | 2.807 |

Each mode evolves from the same generated population and seed. Differences in demand, counterparties, order counts and prices accumulate over time. The unprofiled day latency includes the entire simulation. The profiled cost per fill divides input-market maintenance and search time by the number of successful input purchases, including partial shipments.

The release build passed 69 GPU regressions covering market search, clearing and provisioning. In the contested shipment case, two buyers ordered 20 units each from a seller with 25. They received 20 and 5, paid commission on those quantities, and only the second buyer entered the follow-up and obtained the remaining 15 units elsewhere. Separate GPU replays from relationship-only and information-network checkpoints verified indexed and scanned results in those modes as well. Checkpoint version 39 preserves forecasts and fulfillment history, with migration tests for versions 36 through 38.

## Earlier measurements at `75b1fd1`

The industrial scenario started with 1,000,000 people, 10,000 firms and seed 42. Both network modes ran for 1,000 days on an Apple M5 Pro using native Metal and a 64-thread default workgroup. Profiling day 9 exercised the profiling kernels before the first reported day. Each mode evolved independently.

### Longitudinal input markets

The cost per fill divides GPU time spent on input-market maintenance and search by the number of successfully fulfilled input purchases across all rounds that day. The rejection denominator counts brokered orders that passed buyer authorization and reached the seller.

| Day | Enabled µs/fill | Disabled µs/fill | Seller rejections / authorized | Rejection rate | Broker retry requests | Largest broker retry group |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 1.492 | 0.087 | 524 / 953 | 55.0% | 253 | 27 |
| 100 | 2.857 | 0.121 | 379 / 808 | 46.9% | 138 | 14 |
| 500 | 1.632 | 0.174 | 338 / 575 | 58.8% | 84 | 12 |
| 1,000 | 2.863 | 0.650 | 196 / 276 | 71.0% | 12 | 3 |

Across the four days, sellers rejected 1,437 of 2,612 buyer-authorized brokered orders. Every rejection had insufficient sellable stock. This historical counter combined physical inventory, protected stock and merchant handling limits. The sparse allocator processed 487 requests across 172 broker groups. The largest group contained 27 requests, below the 256-request threshold used to look for large batches. The existing retry allocator handled this workload.

On day 100 the producer order stage took 143.14 ms, initial broker allocation took 135.53 ms and retry allocation took 1.51 ms of device time. Stage timings can include compilation when a new kernel variant first runs.

### Frozen search

A version-37 checkpoint from the same population scale and seed supplied the end-of-day-99 state. Each day-100 round replayed its prepared buyer requests and live terms before settlement. One warm-up pair preceded four timed pairs with alternating execution order. All offer records and control words matched in every comparison. An ordinary replay from the same checkpoint produced the identical final day-100 state hash, `32238d81c1a75e93ba615846531c91ed575ba20c0236ac2e5a23dbf9d20192f0`. Index construction, snapshot copies and result checks were outside the device timing windows.

| Search | Market rounds | Sum of cached medians | Sum of uncached medians |
| --- | ---: | ---: | ---: |
| Established suppliers and brokers | 41 | 6.84 ms | 11.18 ms |
| Regional broker discovery | 41 | 17.63 ms | 20.38 ms |

The uncached lookups traversed all portfolio slots or scanned broker sites for the same eligible regions. Both arms used the same broker listings and freight terms. The frozen measurements isolate those two indexes. The longitudinal measurements include listing maintenance and allocation. The mix of buyers, sellers and successful orders can also change over time.

### Unprofiled day latency

A separate run of each mode measured 120 synchronized simulation days after five warm-up days. The p95 uses the nearest-rank definition.

| Network mode | Median | p95 |
| --- | ---: | ---: |
| Enabled | 248.3 ms | 263.7 ms |
| Disabled | 69.6 ms | 103.0 ms |

### Sampling verification

Native Metal and WGPU/WGSL on the same Apple M5 Pro produced identical integer log scores, weighted winners and actor-ID tie decisions for 16,384 candidate pairs. The vectors varied the good, seed, epoch and demand, including maximum 32-bit demand. All 66 GPU market regressions passed, including reversed buyer order, empty zones, intra-shard carries, merging shards, commission convergence and restoring version-36 and version-37 portfolios.

## Reproduction

```sh
cargo build --locked --release
python3 scripts/profile-commercial.py --people 1000000 --seed 42 --days 9,10,100,500,1000 --latency-days 120 --output target/benchmarks/commercial-fulfillment
python3 scripts/profile-commercial.py --frozen-checkpoint day-99.json --days 100 --output target/benchmarks/commercial-fulfillment/frozen
```

The frozen checkpoint used here has SHA-256 `8d79a016b6a090a90bc989355518227874539441d451da9f04854c48af0743bc`. To verify the final state independently, run `bad_econ benchmark --restore day-99.json --warmup 0 --days 1 --output ordinary.json` and compare its final state hash with `frozen-run.json`.
