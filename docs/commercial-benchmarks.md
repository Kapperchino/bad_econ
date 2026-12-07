# Commercial network GPU measurements

## Whole-day latency for one million people

On an Apple M5 Pro using Metal, the industrial economy advanced a day in **119.9 ms median**, down from **299.0 ms** at `12fd493`. This is a **2.49× speedup**. A 10× speedup against the same baseline would require **29.9 ms**.

| Duration (ms) | Baseline | Optimized |
| --- | ---: | ---: |
| Whole day, median | 299.0 | 119.9 |
| Whole day, p95 | 319.7 | 129.5 |
| Provision purchases, median | 270.7 | 98.7 |
| Audit, median | 18.2 | 12.8 |

The runs used seed 42, full brokerage, 10,000 initial firms, and worker and farmer cohorts of 10, giving 114,820 initial population accounts. The harness ran a separate preflight, warmed up the measured simulation for four days, and timed days 5–104 with a device synchronization after each day. The p95 is the 95th ordered observation. Both runs closed with state hash `965bf7d399079cd603c60716b2cc278df353e6b214fdf75e21325794696d7f14` and matched on event counts and frontier depth for every measured phase.

The largest saving came from producer orders. Once a bid covers the seller's stock, the search uses its distance as the radius and still inspects equally distant buyers for the seeded tie-break. Partial bids keep the full search radius. In a separate day-10 GPU profile, producer orders across all rounds fell from 163.6 ms to 6.2 ms. The optimized market also indexes brokers with active listings by region, publishes each listing's price and stock once per round, and sizes seller-retry settlement from the observed queue. Railway companies look up their own segments and regions when calculating material demand.

The median time outside provision purchases was 20.0 ms, calculated by subtracting provisioning from each measured day before taking the median. At that cost, reaching the whole-day target would leave about 10 ms for all provisioning.

```sh
cargo run --locked --release -- benchmark \
  --sizes 1000000 --seed 42 --workgroup 64 --warmup 4 --days 100 --determinism verified \
  --output target/million-person-latency.json
```

## Supplier coordination and economic output

The quantity profile follows each input buyer through all rounds for one good. It adds accepted shipments, including goods committed to transit, and counts a buyer as satisfied when those shipments reach its observed demand. A retry for the outstanding balance counts toward the original order. For each good, device time includes producer orders, maintenance, search and settlement. Shared daily maintenance appears separately in the daily totals.

Two measurements describe unfilled demand at the close of each input market. The **physical scarcity lower bound** is unmet units less physical stock held by potential suppliers, floored at zero. Protected stock and capacity constraints can make accessible scarcity larger. The **sampled alternative units** come from probing up to 32 stocked sellers per unmet buyer with the market’s distance, price, purchasing-power and freight rules. The probe requires the asking price to cover seller-paid road freight. It chooses one candidate per buyer and caps competing requests at each seller’s remaining sellable stock. This measures potential coordination failures under closing conditions. Shared labor, carrier capacity and other goods can further limit simultaneous settlement. Both scarcity and missed trades can occur in the same market.

Daily output values physical production at the scenario’s fixed opening prices. This is gross output including intermediate goods. Input-limited planned output counts the output of funded producer shifts blocked by missing inputs at planning time. Actual production also depends on hiring and subsequent operations.

For synchronization measurements, the execution pass retains normal graph replay. The retry readback timer includes waiting for preceding GPU work. Follow-up host time measures the call that submits a market, and follow-up device time comes from a separate stage-profiled pass. Graph record and replay counts cover the primary and follow-up executions of single-round input markets eligible for seller recovery. The whole-day device span includes idle gaps between submissions. Stage profiling performs additional diagnostic reads outside the timed kernels.

The supplier forecast divides the smaller of current sellable stock and recent shipments by recent authorized firm demand and caps the fraction at one. Both quantity counters decay by half for each elapsed day. With no recent orders, the forecast uses the posted terms. Buyers use expected quantity to score direct and referred offers. The price used for ranking also increases in proportion to the expected unfilled fraction. Buyers submit the quoted quantity and pay the actual terms on the units that ship. A broker needs enough historically supported volume on its selected route to suppress discovery. The staffing forecast discounts the broker's expected fees after its upstream referral share.

The cache keeps up to four direct routes and four routes at each forwarding depth. It stores seller and referrer identities, historically supported volume, and the inputs needed to detect changes. Each good's opening round samples customer geography for the day. The GPU checks dependencies each round and reranks routes when those inputs change. Route books and their dependency records occupy 13,464 bytes per broker across 22 goods. Supplier history adds 880 bytes per firm and 80 bytes per original household across the live and rollback copies. Version-40 checkpoints preserve these histories. Restoring a version-39 checkpoint keeps its existing relationships and starts the new supplier counters at zero.

Independent million-person runs can diverge at the same seed. Two unmodified `d808cda` runs on this machine first produced different daily snapshots on day 36. During development, the day-100 profile guard rejected an independent replay with a different final state hash. The checkpoint comparison restores both timing passes from the same market boundary and requires identical closing state hashes and fixed-price output. The four longitudinal mode runs answer how each economy performed on its own trajectory.

The CSVs include all 22 goods. The `experiment` column distinguishes the four-mode runs, the separate full-brokerage trajectory, and the cold and warmed checkpoint replays. [Per-good quantities and GPU times](commercial-data/by-good.csv) · [Daily market totals](commercial-data/daily.csv) · [Unprofiled latency](commercial-data/latency.csv) · [Warmed seller recovery](commercial-data/seller-recovery.csv)

### Procurement from an identical day-99 checkpoint

The industrial scenario started with one million people and 10,000 firms, seed 42, on an Apple M5 Pro using Metal and 64-thread workgroups. Both day-100 timing passes produced 484,593,271 ticks of fixed-price gross output and closed with the same state hash, `3603cf9eba76f33c4133024f6e964c09f9638ddf7eee97be056734f80c31899c`. The version-40 opening checkpoint has SHA-256 `971798a43f8c0dbfc7b247d6dfde52ed684b1352d1e1035123dfbe609cfa3d2f`.

| Input | Requested units | Shipped units | Fully satisfied / active buyers | Physical scarcity lower bound | Sampled alternative units |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flour | 26,231,958 | 2,649,017 | 89,152 / 95,237 | 7,099,542 | 592,044 |
| Coal | 1,206,080 | 378,803 | 155 / 227 | 0 | 55,142 |
| Tools | 1,702,591 | 48,419 | 397 / 676 | 466,093 | 60,360 |

Flour procurement shipped 10.1% of requested units and fully satisfied 93.6% of participating buyers. Funded flour production plans lost 1,170,800 units of potential output to missing inputs. Coal suppliers finished with 2,907,253 sellable units and 827,277 units of demand outstanding. The probe matched 55,142 of those unmet units to affordable coal at closing prices.

Sellers rejected 914 of 1,521 authorized brokered orders (60.1%). Another 63 shipped partially. Forwarding rebuilt 170,249 of 400,044 possible broker passes and skipped reranking on the other 57.4%. The denominator includes brokers with empty route books. These counts describe this checkpoint and seed.

A third replay compared the cached searches with full scans and the grouped allocator with the radix allocator on identical prepared requests. The GPU checked the offers and grants after each trial. All 53 matching rounds agreed. The frozen replay and a separate unprofiled replay both closed with the hash above. Summing round medians across four timed pairs gave 11.62 ms for indexed relationships and 21.34 ms for scanned relationships, 30.69 ms for indexed discovery and 34.01 ms for scanned discovery, and 1.59 ms for grouped allocation and 7.73 ms for radix allocation.

### Warmed seller recovery and cost per unit

Both timing passes restored the day-99 checkpoint, ran day 100 as an in-process warm-up and measured day 101. They produced 487,405,801 ticks of fixed-price gross output and the same closing hash, `02328e2f57962632d29db514be5f8fe131eed48da2efce3a501456a29a10a36c`. The first cold day-100 graph run took 36.8 seconds including first-use compilation. The warmed day-101 whole-day device span was **300.79 ms**, or **0.617 ns per tick** of gross output.

| Day-101 measurement | Result |
| --- | ---: |
| Retry-count reads | 14 |
| Host time waiting for the reads | 33.36 ms |
| Reads that found an empty queue | 2, totaling 6.08 ms |
| Follow-up markets submitted | 12 |
| Host time submitting follow-ups | 3.21 ms |
| Device time in follow-up market stages, measured separately | 21.07 ms |
| Primary graphs recorded / replayed | 1 / 12 |
| Follow-up graphs recorded / replayed | 1 / 10 |

The 33.36 ms represents 11.1% of the observed day span and includes GPU work queued before the reads. Flax and cotton each replayed their primary graph and needed no follow-up. Of the twelve markets that did run a follow-up, ten reused a follow-up graph. Determining how much a GPU-driven retry would save requires a paired implementation. Follow-up stages and host waits overlap work counted elsewhere.

The stage-profiled pass measured 247.64 ms in the input pipeline, including 161.15 ms for producer orders, indexes and commercial maintenance. Per shipped unit, input-market GPU time was 0.00589 µs for flour, 0.02258 µs for coal and 0.09996 µs for tools. These rates use each good's own quantity denominator.

### Four-mode throughput

Each economy started with one million people and seed 42. A separate unprofiled run for each mode measured 120 days after five warm-up days. The stage-profiled runs sampled days 9, 10 and 100. Day-100 device time per unit of output divides that mode’s input-pipeline time by the gross output it actually produced at fixed opening prices.

| Commercial mode | Median day | p95 day | Day-100 input pipeline | Input GPU ns per fixed-price output tick |
| --- | ---: | ---: | ---: | ---: |
| Baseline search | 70.8 ms | 102.4 ms | 29.53 ms | 0.072 |
| Direct relationships | 82.5 ms | 97.2 ms | 39.09 ms | 0.088 |
| Shared information | 202.4 ms | 221.2 ms | 154.60 ms | 0.543 |
| Full brokerage | 309.7 ms | 332.4 ms | 264.36 ms | 0.544 |

Full brokerage took 4.37 times the baseline median day on this GPU and seed. The 53-round replay demonstrates savings inside specific search and allocation kernels. The four-mode timings still show a substantial end-to-end cost for the commercial economy. Differences between independently evolving runs cannot isolate the effect of congestion scoring or incremental forwarding.

### Supplier contention through day 1,000

A separate full-brokerage economy ran for 1,000 days from the same opening scenario. Day 9 exercised the profiling kernels. The rejection denominator counts brokered orders that passed buyer authorization and reached a seller. Partial fills shipped at least one unit.

| Day | Authorized brokered orders | Zero fills | Rejection rate | Partial fills |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 2,061 | 1,458 | 70.7% | 58 |
| 100 | 1,528 | 911 | 59.6% | 61 |
| 500 | 328 | 109 | 33.2% | 13 |
| 1,000 | 76 | 36 | 47.4% | 2 |

The order count makes the late rejection percentages sensitive to a small number of trades. On day 500, coal buyers lacked 1,583 units despite 3,517,581 sellable units on hand. The probe found zero affordable alternatives for these buyers. On day 1,000, tools buyers lacked 125 units and the probe found 106 units they could buy at closing terms. Across goods, the measured demand, stock and alternatives show where another search has a prospect of filling an order.

The release build passed 76 GPU regression tests covering the market, graph execution, provisioning and firm growth. In the closing-stock test, two buyers each lacked 20 tools and could both afford the same seller's 25 units. The probe counted 25 potential shipments and a physical shortage of 15. Adding 30 tools at an unaffordable supplier removed the physical shortage while keeping potential shipments at 25. A separate four-mode smoke run reproduced each mode’s closing state and economic output with stage profiling and normal graph execution.

## Measurements at `d808cda`

### Initial allocation on identical orders

The grouped allocator and the previous bitmap/radix allocator ran on the same prepared broker requests from a version-37 end-of-day-99 checkpoint. The GPU was an Apple M5 Pro running native Metal with 64 threads per workgroup. Each of the 52 matching rounds included one warm-up pair and four timed pairs in alternating order. The simulation checked every buyer grant and each broker's reserved units and orders after every trial. All matched. The ordinary and profiled day ended with the same state hash, `c632ef491ae16e577b3af6094fa2f902ce7f7ad7209a44c956b24758b596bf0f`.

| Operation | Sum of round medians | Reference | Reduction |
| --- | ---: | ---: | ---: |
| Initial allocation, grouped vs bitmap/radix | 1.62 ms | 8.34 ms | 80.5% |
| Established counterparties, indexed vs scanned | 8.21 ms | 14.55 ms | 43.5% |
| Regional discovery, indexed vs scanned | 18.80 ms | 24.19 ms | 22.3% |

Grouped allocation was faster in all 52 rounds. Allocation timing starts after request submission has populated both the active queue and the reference bitmap. Snapshot restoration and grant verification were also outside the timing windows.

### Supplier contention and follow-up purchases

The full commercial economy started with 1,000,000 people and 10,000 firms, seed 42. Day 9 warmed the profiling paths. The following four days count brokered orders that passed buyer authorization and reached a seller. A rejection shipped zero units. A partial fill shipped a positive quantity below the authorized amount.

| Day | Authorized | Rejected | Partial fills | Physical inventory shortfalls | Protected stock | Handling capacity | Capacity used by brokerage | Follow-up fills / queued buyers |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 4,019 | 2,969 | 84 | 3,053 | 0 | 4 | 0 | 877 / 4,050 |
| 100 | 1,915 | 1,389 | 58 | 1,378 | 55 | 23 | 0 | 562 / 1,316 |
| 500 | 1,074 | 790 | 24 | 782 | 17 | 12 | 3 | 464 / 946 |
| 1,000 | 447 | 314 | 9 | 237 | 73 | 11 | 2 | 223 / 443 |

Sellers rejected 5,462 of 7,455 authorized orders (73.3%). Partial fills and targeted retries recovered purchases, but supplier contention persisted. Physical stock fell short on 5,450 brokered orders. Freight funds fell short on zero. Constraints can overlap. The follow-up column counts both direct and brokered firm purchases in single-round input markets. Of 6,755 buyers with an authorized seller shortfall, 2,126 received a positive shipment on their follow-up. The earlier 55.0% rejection rate came from a different economic trajectory with a different number of attempts.

Of 1,487 active initial broker groups, 42 exceeded 32 requests. The daily maxima were 306, 75, 29 and 45. All 284 retry groups were below 256 requests, with a maximum of 133. On day 100, initial allocation took 1.72 ms and retry allocation took 2.17 ms. The paired frozen comparison above isolates the allocator change.

### Four-mode longitudinal comparison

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
python3 scripts/profile-commercial.py --people 1000000 --seed 42 --days 9,10,100 --latency-days 120 --output target/benchmarks/commercial-coordination
python3 scripts/profile-commercial.py --modes enabled --people 1000000 --seed 42 --days 9,10,100,500,1000 --output target/benchmarks/commercial-coordination-maturity
target/release/bad_econ run --people 1000000 --seed 42 --days 99 --checkpoint day-99-coordination.json --output ordinary-99.json
python3 scripts/profile-commercial.py --replay-checkpoint day-99-coordination.json --days 100 --execution-profile --output target/benchmarks/commercial-coordination-paired-100
python3 scripts/profile-commercial.py --replay-checkpoint day-99-coordination.json --days 101 --replay-warmup 1 --execution-profile --output target/benchmarks/commercial-coordination-warm-101
python3 scripts/profile-commercial.py --frozen-checkpoint day-99-coordination.json --days 100 --output target/benchmarks/commercial-coordination-frozen
```

To verify the frozen replay independently, run `bad_econ benchmark --restore day-99-coordination.json --warmup 0 --days 1 --output ordinary.json` and compare its final state hash with `frozen-run.json`. The historic frozen checkpoint for the `d808cda` measurements had SHA-256 `8d79a016b6a090a90bc989355518227874539441d451da9f04854c48af0743bc`.
