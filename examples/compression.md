# GPU population compression study

The long study starts with one million people. Each run lasts 60 days on an Apple M5 Pro using Metal. The grouped world and separate-person reference use the same seed and scenario. The development runs use seeds 42, 43 and 44. An additional check uses seed 45. Each seed contributes three non-overlapping 20-day windows.

Firms and orders stay separate in the main study. The earlier 40,000-order setting measures the combined effect of population and order compression against the same separate-person reference. The row count is the mean number of allocated household rows on day 1, including vacancies. A small target can be exceeded because owners need separate records and the generator reserves room for ordinary households.

## Local fuel offers in daily household matching

The [matcher](../crates/enterprise/src/regrouping.rs) looks up the last shop where the household bought bread. If the household has no shop history, it estimates fuel purchases at opening prices without a stock limit. For a remembered shop, it checks distance, seller eligibility, quotes, inventory and remaining sales capacity. A shop outside the search radius or without an offer contributes no fuel. Actual buyers can sample other shops, so a missed sale in the forecast can still succeed during shopping.

The [forecast](../crates/world/src/purses/forecast.rs) deducts estimated bread spending in each savings band. It uses the distribution of remaining cash to estimate which buyers can afford a whole lump or log. The cheaper affordable fuel per unit of heat wins, with coal first on ties. Bands draw against the same stock and sales capacity within one row, in savings order. The forecast uses only the quantity supplied to estimate heat and money left for clothes. It does not reserve inventory across rows or change actual trades. This adds one shop lookup per candidate row and no new household rows, orders or firms.

The [GPU cases](../crates/enterprise/src/regrouping/tests.rs) cover single-fuel offers, expensive coal, distance, missing shop history, exhausted capacity and a last log or sale. Two buyers with four each can buy two logs at four each. They cannot pool their money to buy a lump at six.

### Local offers compared with opening prices

The Vulkan runs use the same seeds, windows and budgets as the opening-price study below. All eight separate-person trajectories matched the earlier references byte for byte. The table reports absolute consumption errors summed over all 12 shortage windows at each budget and divided by total reference consumption. The pass counts use the strict 10% limit.

| Household rows | Forecast | Coal error | Wood error | Primary | All 23 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 400,000 | Opening | 17.07% | 4.86% | 12/12 | 11/12 |
| 400,000 | Local | 16.95% | 4.76% | 12/12 | 11/12 |
| 500,000 | Opening | 37.57% | 5.46% | 10/12 | 10/12 |
| 500,000 | Local | 8.77% | 4.90% | 12/12 | 12/12 |

For shortage seed 45 at 500,000 rows on days 41–60, the local estimate led to 431,252 coal units consumed against 425,464 in the reference, and 26,850,306 logs against 27,513,731. The production volume gap fell from 14.17% to 2.04%, the consumption gap from 8.92% to 3.17% and the bread gap in the fourth savings fifth from 10.86% to 0.19%. Across all 12 windows at this budget, mean production volume error rose from 4.17% to 4.38% and mean consumption error fell from 4.74% to 4.16%.

The [short check](#shortage-comparison-at-50000-rows) still fails for the local forecast. At 100,000 people and 50,000 rows, seed 44's second savings fifth had a 13.11% bread gap, up from 4.37% with opening prices. The largest gaps across seeds for savings, production mix, production volume and consumption volume were 1.47%, 1.90%, 4.82% and 8.59%. These runs informed the choice of forecast, so they do not measure performance on unseen seeds.

Across the full 60-window sweep, the local forecast passed 57 primary checks and 52 full checks, up from 53 and 49. Mean consumption error fell from 3.12% to 2.88%, while mean production volume error rose from 4.09% to 4.17%. The only full-check miss in the 24 shortage windows was bread in the second savings fifth for seed 43 at 400,000 rows on days 1–20 (11.02%). The three primary misses were all in the baseline scenario on days 41–60, for seed 43 at 500,000 rows and seeds 43 and 44 at 750,000 rows.

## Earlier opening-price forecast

In the following two comparisons, “revised score” refers to the earlier version with opening prices for fuel.

The [merge score](../crates/enterprise/src/habits.rs) compares the orders, fuel burned and unmet heat of the two candidate rows. The [forecast](../crates/world/src/purses/forecast.rs) works within each savings band. It allows for bread restocking at the household’s remembered price, then chooses the cheaper affordable fuel per unit of heat at opening prices. Coal wins ties. It uses the simulation’s coal rounding and heating rules and assumes immediate delivery. A band needs its bread reserve before its members can qualify for clothing. The forecast adds fuel expenditure per person, rounded up, to the savings threshold for ordinary and luxury clothing.

In the [GPU regression case](../crates/enterprise/src/regrouping/tests.rs), two people have three logs and need two heat units each. One has no money. The other has 15, needs to save 10 and can buy clothing for 5. With two logs, the saver qualifies for clothing and the other person lacks one unit of heat. Moving one log to the person without money makes the saver order coal for 3. Both stay warm, the saver keeps a log and neither qualifies for clothing.

For each good, the score retains the weighted difference in orders per person. It adds one when only one row orders the good, plus the weighted difference in batches per person when order rates differ. The batch count rounds the full order up to a multiple of the configured recipe output and counts those batches. All three terms use the existing supply chain weight. Only the volume term for bread and fuel is divided by the shopping interval.

These are estimates of stocking and production decisions. Actual shops can quote different prices, run out or fill orders from existing stock. The matcher does not scan suppliers or change settlement. It makes a fixed number of passes over the existing savings bands and stores one additional batch size per good.

### Shortage comparison at 50,000 rows

Both GPU builds ran 100,000 people for 20 days with separate orders, seeds 42–44 and exactly 50,000 closing household rows. The separate-person means matched across builds. The table gives the largest absolute gap across seeds, including all five savings fifths for bread.

| Measure | `6f6fa868` | Revised score |
| --- | ---: | ---: |
| Savings distribution | 1.84% | 1.80% |
| Production mix | 1.52% | 1.30% |
| Production volume | 4.87% | 3.59% |
| Consumption volume | 6.55% | 5.99% |
| Bread per person by savings fifth | 13.84% | 5.38% |

Seed 44’s second fifth went from 13.84% to 4.37%. Its third fifth went from 2.85% to 5.38%. The revised score passed both strict 10% checks. These checks cover one short window.

Across the three seeds, the signed gap in mean coal consumption fell from +2.33% to +1.12% and wood consumption from +7.29% to +6.42%. Ordinary clothing moved from −1.11% to +0.20%. Luxury clothing still fell short by 37.01%, down from a 40.59% shortfall. Wood production moved from +0.12% to −1.24%. These product gaps fall outside the two pass criteria.

Run the following command on each revision with distinct output paths. The earlier revision writes the report before failing the consumption check.

```sh
cargo run --locked --bin bad_econ -- parity --people 100000 --groups 50000 --order-groups each \
  --experiment shortage --first-seed 42 --seeds 3 --days 20 --averaged 20 --traced 0 \
  --distribution-limit 10 --consumption-limit 10 --label shortage-score
```

### Million-person validation on Vulkan

The local comparison used an NVIDIA GeForce RTX 5090, the optimized development profile and a workgroup size of 64. Both `6f6fa868` and the revised score ran the [long sweep](#reproduce-the-study) for 60 days. Each build used four baseline and four shortage seeds (42–45), separate firms and orders, and three non-overlapping 20-day windows. All eight pairs of separate-person trajectories matched byte for byte between builds. The older Metal results below come from a different machine.

The revised score passed two more windows across the sweep. Mean production volume error fell from 4.36% to 4.09%, while mean consumption error rose from 2.71% to 3.12%. Each window counts once. The larger baseline targets cover only seeds 43 and 44. Many comparisons reuse a reference trajectory, so the 60 windows are not independent samples.

| Scenario and household rows | Primary at `6f6fa868` | Primary revised | All 23 at `6f6fa868` | All 23 revised |
| --- | ---: | ---: | ---: | ---: |
| Shortage 400,000 | 11/12 | 12/12 | 11/12 | 11/12 |
| Shortage 500,000 | 9/12 | 10/12 | 9/12 | 10/12 |
| Baseline 400,000 | 12/12 | 11/12 | 10/12 | 10/12 |
| Baseline 500,000 | 11/12 | 11/12 | 10/12 | 10/12 |
| Baseline 666,667 | 4/6 | 5/6 | 4/6 | 4/6 |
| Baseline 750,000 | 4/6 | 4/6 | 3/6 | 4/6 |
| Full sweep | 51/60 | 53/60 | 47/60 | 49/60 |

Both builds passed 16 of the 18 primary windows and 15 of the 18 full checks in the earlier main million-person selection. That selection uses baseline seeds 42–44 and shortage seeds 42 and 45 at 500,000 rows, plus shortage 43 at 400,000. The two additional pairs, baseline 45 and shortage 44 at 500,000, went from four to six windows passing all 23 checks.

#### Shortages at 500,000 rows

Mean production volume error fell from 5.86% to 4.17%, mostly during days 21–40. Mean consumption error rose from 3.88% to 4.74%. On days 41–60, production improved for two seeds and deteriorated for two. Consumption error increased for all four.

| Seed, days 41–60 | Production volume before | Production volume revised | Consumption before | Consumption revised |
| --- | ---: | ---: | ---: | ---: |
| 42 | 14.05% | 2.78% | 3.85% | 4.70% |
| 43 | 2.00% | 14.83% | 1.71% | 3.28% |
| 44 | 14.97% | 1.88% | 1.61% | 2.56% |
| 45 | 1.75% | 14.17% | 2.41% | 8.92% |

#### Similar heat totals can hide different fuel choices

In shortage 45 at 500,000 rows, the revised score came within 1.03% of the reference for the heat content of fuel burned on days 41–60. Yet coal supplied 10.24% of that heat content compared with 3.00% in the reference. The calculation counts two units per lump of coal and one per log. It measures the fuel burned before accounting for heat wasted when a lump supplies more than a household needs.

| Days 41–60 | Separate people | `6f6fa868` | Revised score |
| --- | ---: | ---: | ---: |
| Coal consumed | 425,464 | 541,459 | 1,437,026 |
| Wood consumed | 27,513,731 | 27,039,211 | 25,199,548 |
| Heat content | 28,364,659 | 28,122,129 | 28,073,600 |
| Wood produced | 42,822,794 | 42,256,166 | 33,163,622 |
| Consumption volume gap | — | 2.41% | 8.92% |
| Production volume gap | — | 1.75% | 14.17% |
| Bread gap in the fourth savings fifth | — | 6.72% | 10.86% |

Wood contributed 12.00 percentage points to the revised production volume gap. The revised run produced less wood than the reference in each of the last four five-day intervals. Replaying this grouped case on both builds reproduced each build’s daily trajectory byte for byte. These observations do not establish which purchase or supplier decision caused the divergence.

Across all 12 shortage windows at 500,000 rows, coal consumption error rose from 10.22% to 37.57% and wood consumption error rose from 4.44% to 5.46%. For each good, divide the sum of absolute window differences by total reference consumption. The final window of seed 45 contributed 1,011,562 of the 1,447,916 units of absolute coal error. These per-good errors are outside the standard 23 checks.

At 400,000 shortage rows the coal gap fell from 20.24% to 17.07%, while the wood gap rose from 4.55% to 4.86%. The evidence for preserving fuel choices therefore depends on the row target. A useful next comparison would hold the other terms fixed and measure how often the predicted fuel matches the fuel actually bought at local prices, including households that buy neither.

## Firewood reserves and timber orders

Immediately after farms [gather wood](../crates/economy/src/phases/mod.rs), the GPU checks whether the new logs can fill every savings group’s remaining heat reserve [with an even split](../crates/world/src/purses/heating.rs). If there are $g$ logs and $n$ people, each person can receive $\lfloor g/n\rfloor$ logs or one more. When all groups can reach their targets within those bounds and the shortfalls add up to exactly $g$, the simulation credits the logs to those groups before shopping. Otherwise the existing proportional allocation still applies. The calculation leaves earlier holdings, pricing rules, production recipes and row budgets unchanged.

### The first unnecessary order

During shortage 44 at `9b9e35b2`, a farm row representing four people had a twelve-day reserve target of 144 heat units. Its three savings groups held 20, 40 and 21 logs after day one. The farm gathered another 63 logs on day two, enough to reach the target.

Dividing the new logs in proportion to the population put 15, 32 and 16 more logs in the three groups. That left the first group one short and the last group one above its target. The first group could afford to buy another log. That small order mattered because [a shop can begin stocking a product when it observes demand](../crates/markets/src/market/positions.rs).

| Savings group | People | Logs held | Reserve target | With proportional allocation | With the extra log going to the first group |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | 1 | 20 | 36 | 35 | 36 |
| Second | 2 | 40 | 72 | 72 | 72 |
| Third | 1 | 21 | 36 | 37 | 36 |

This example comes from household row 10,047 in the million-person run with 500,000 rows. To measure the discrepancy after `WorkPayment` on day two, compare the fuel attributed to each savings group by [the restocking calculation](../crates/world/src/purses/cohorts.rs) with its share of the heating target. Count two heat units per unit of coal. Of 8,640 farm rows with multiple people, 4,704 held enough fuel for the entire row. Within those 4,704 rows, 1,366 still showed a shortfall somewhere in the row, totaling 1,380 heat units. The revised allocation eliminated all 1,380 in this run. These are calculated shortages before checking cash, quoted prices or actual settlement.

### From shelves to shifts

We matched the 176 specialist timber producers by firm identity for ten days. Every planned shift was staffed in the reference and the grouped runs. For all 1,760 firm-days per run, the following calculation reproduced the actual [shift plans](../crates/economy/src/phases/mod.rs) from the previous close. Take six times the demand forecast, subtract finished stock and pipeline output, and set negative values to zero. Round up to batches of 2,550 units, allow four shifts per batch and cap each site at 52 shifts. These values describe the observed firms in this experiment.

The shop counts include establishments with the retail store model. Orders are positive entries in the wood order ledger, including unmet demand. A store with wood on the way has a positive quantity in transit at the daily close. The producer rows below exclude secondary wood output at other firms, which accounted for 5,040 units on days 6–10 in every run.

| Shortage 44 | Separate people | `9b9e35b2` | Time per worker | Remainder allocation |
| --- | ---: | ---: | ---: | ---: |
| Household wood gathered on day 1 | 414,000 | 415,478 | 414,000 | 415,478 |
| Stores with wood orders on day 2 | 6 | 584 | 7 | 8 |
| Stores with wood on the way on day 4 | 29 | 264 | 54 | 59 |
| Wood on the way to those stores on day 4 | 11,669 | 269,867 | 35,686 | 36,219 |
| Wood sold by stores on day 5 | 11,669 | 269,382 | 35,562 | 36,141 |
| Timber producers’ sales on day 6 | 1,274,161 | 1,964,651 | 1,469,438 | 1,343,354 |
| Timber producers’ unfilled orders on day 6 | 64,624 | 167,799 | 81,796 | 93,114 |
| Planned timber shifts on day 7 | 1,068 | 1,752 | 1,340 | 1,252 |
| Planned timber shifts on days 6–10 | 11,992 | 14,044 | 11,304 | 11,356 |
| Specialist timber output on days 6–10 | 7,644,900 | 8,953,050 | 7,206,300 | 7,239,450 |
| Household wood consumption through day 10 | 2,360,707 | 2,936,985 | 2,341,621 | 2,352,504 |

The last column shows the remainder allocation described above. The time experiment divided spare minutes as evenly as possible across eligible workers before counting complete 30-minute gathering periods. It matched the total gathered on day one, but in shortage 43 on days 41–60 the production volume gap reached 17.00% and the fourth savings fifth’s bread gap reached 21.18%.

A third experiment divided all newly gathered wood in proportion to each savings group’s outstanding heat need. It reduced the number of stores with orders on day two to eight. In baseline 42, however, the consumption gap on days 41–60 rose to 17.71%. Households burned 8.16 million units of coal against 3.99 million in the reference, while wood consumption fell to 26.40 million against 32.99 million.

### Production across seeds

In all four million-person shortages, timber firms went from overproducing on days 6–10 to a smaller shortfall. The table shows the [signed difference in firm output](#when-timber-production-diverges) relative to separate people. Later results varied. In seed 44, the excess on days 36–40 fell from 128.91% to 89.25%, followed by a shortfall of 28.32% on days 41–50.

| Shortage seed | Days 6–10 at `9b9e35b2` | Days 6–10 revised | Days 16–25 at `9b9e35b2` | Days 16–25 revised |
| --- | ---: | ---: | ---: | ---: |
| 42 | +22.06% | −9.89% | −2.38% | −3.20% |
| 43 | +17.42% | −2.13% | −11.35% | −3.73% |
| 44 | +17.10% | −5.30% | −12.70% | −9.09% |
| 45 | +21.65% | −2.24% | −7.79% | −7.19% |

Across the 18 main million-person windows, mean production volume error fell from **3.85% to 3.11%**. All eight goods tracked in the farm location study moved closer to the reference. For each good, [sum the absolute output differences](#production-by-good) over windows and divide by total reference output.

| Good | `9b9e35b2` | Remainder allocation |
| --- | ---: | ---: |
| Bread | 1.82% | 1.46% |
| Wood | 4.00% | 3.55% |
| Steel | 10.31% | 8.64% |
| Freight carried | 27.97% | 14.72% |
| Linen | 9.29% | 9.23% |
| Cloth | 4.40% | 2.43% |
| Clothes | 8.75% | 6.39% |
| Luxury clothes | 4.35% | 3.73% |

In baseline 43, railway utilization on days 41–60 moved from 30.27% to 31.08% against 30.80% in the reference. Operators carried 16,648,605 freight units over 53,569,977 scheduled units. The day-60 segment count moved from 176 to 165 against 160. Staffing diverged further, falling from 601,325 to 582,850 shifts against 653,348. The first segment opened on day 21, two days late.

### Accuracy during shortages

Across the 20 main windows, the peak production volume gap fell from 9.24% to 6.88%, the peak food shortfall gap from 1.89% to 1.64% and the poorest fifth’s peak bread gap from 7.41% to 5.50%. **Mean consumption error rose from 2.62% to 3.46%.** The following [paired comparisons](#reproduce-the-study) keep the strict 10% limit, household row budgets and separate firms and orders. These runs informed development. Replaying shortage 43 with separate people reproduced the reference trajectory byte for byte over 60 days.

| Windows | Primary before | Primary revised | All 23 before | All 23 revised |
| --- | ---: | ---: | ---: | ---: |
| Main study | 20/20 | 19/20 | 17/20 | 17/20 |
| Additional runs | 8/8 | 8/8 | 8/8 | 8/8 |
| Combined | 28/28 | 27/28 | 25/28 | 25/28 |
| Separate 10:1 shortage stress runs | 2/3 | 3/3 | 0/3 | 1/3 |

The primary miss came from shortage 45 on days 41–60. Consumption error rose from 2.82% to 12.30%. Households used 1,279,654 units of coal and 23,824,212 of wood, against 425,464 and 27,513,731 respectively. A stricter experiment assigned remainders only when the previous fuel holdings matched a proportional split across every savings group. It reduced that error to 6.76% but raised the same period’s production volume gap in shortage 44 from 6.88% to 11.93%. Wood accounted for 11.45 percentage points.

Both other misses in the regular comparisons came from the 100,000-person runs with 50,000 rows and seed 44. Priced net output differed by 15.34% in transport and bread consumption in the second savings fifth differed by 12.08% in shortage. At 10,000 rows, shortage 43 passed all 23 checks. Bread consumption by savings fifth still exceeded the limit in seeds 42 and 44.

## Grain deliveries and the locations of household farms

These results describe `f63bdf2f`, before the change to firewood reserves.

The main [paired comparisons](#reproduce-the-study) kept all 20 windows below the strict 10% limit on the ten primary measures. **17 of 20 passed all 23 measures**, up from 15 at `72657ec1`. Four additional runs contributed eight windows. All eight passed all 23 checks, up from seven. Firms and orders stayed separate. The main runs informed development, and the additional runs check other scenario and seed combinations. Replaying the separate-person shortage run for seed 43 reproduced all 60 days of the reference output byte for byte.

| Windows | Primary before | Primary now | All 23 before | All 23 now |
| --- | ---: | ---: | ---: | ---: |
| Main study, one million people | 18/18 | 18/18 | 14/18 | 16/18 |
| Main study, 100,000 people | 2/2 | 2/2 | 1/2 | 1/2 |
| Additional runs | 7/8 | 8/8 | 7/8 | 8/8 |
| Combined | 27/28 | 28/28 | 22/28 | 25/28 |

The three misses were the fourth savings fifth’s bread consumption in shortage 43 on days 41–60 (10.080%), priced net output in baseline 44 on days 21–40 (10.010%) and priced net output in the 100,000-person transport run (15.338%). The transport gap rose from 7.89%. The other 100,000-person run, shortage 44, improved from a peak of 11.19% to 7.12%.

The additional million-person runs used 500,000 rows and 60 days. In shortage 44, the largest primary gap fell from 10.74% to 8.35%. In baseline 45 it fell from 7.92% to 6.14%. The two additional 100,000-person runs used seed 46, a target of 50,000 rows and 20 days. The peak across all 23 measures rose from 3.28% to 3.67% for transport and stayed at 8.66% for the concentrated scenario.

### The first collection

In shortage 43 at `72657ec1`, compression put the 33,000 farming households into 6,625 rows, each selling from one location. The farms originally supplied grain from 1,797 sites. After grouping, 1,658 sites remained. On day 1 total grain sales fell by only 2.89%, but the most grain due to one dealer grew from 392 units to 1,121. The distribution of those deliveries matters because each mill needs 500 units of grain at its own site to start a batch.

### Separating stocks from deliveries

At `72657ec1`, the 1,665 mills had no grain in transit after day 1. [Households exchanged grain for flour](../crates/agents/src/production/grist.rs) at their mills, and [dealers collected grain](../crates/markets/src/market/producer_bids.rs) for sale. By day 2 the mills had accumulated 156,152 units from the exchanges in the reference and 129,274 in the grouped run. The next morning, commercial deliveries added 260,728 units in the reference and 256,232 in the grouped run.

To isolate the effect of the deliveries, match mills by identity. Subtract each mill’s grain at the close of day 2 from its stock at `Proposal` on day 3. Add that delivery to each version of the same mill’s closing stock and count sites with at least 500 units.

| Mills with enough grain for a batch | Reference deliveries | Deliveries at `72657ec1` | Revised deliveries |
| --- | ---: | ---: | ---: |
| Reference stocks | 23 | 106 | 21 |
| Grouped stocks at `72657ec1` | 13 | 87 | 12 |
| Revised grouped stocks | 9 | 86 | 9 |

The diagonal entries match the observed shift plans. The other entries are arithmetic comparisons that hold one input fixed. With the reference stocks, the revised deliveries would enable 21 mills to start, close to the observed 23. With the revised stocks, even the reference deliveries would enable only nine.

The remaining shortfall is concentrated in the earlier exchanges of grain for flour. By `WorkPayment` on day 2 the revised mills held 130,442 units of grain, 25,710 below the reference. That accounts for 85.8% of the 29,967-unit gap at planning on day 3. A [rounding experiment](#experiment-with-whole-units-at-the-mill) isolated most of the exchange gap but worsened timber production in another shortage. No mill’s grain inventory changed between `WorkPayment` and `ProvisionPurchase` on day 2 in any of the three runs.

### Changes along the supply chain

When a farming household has no paid employer, grouping uses its exact location as its workplace. This applies at [generation](../crates/domain/src/cohorts.rs) and when [compressing a checkpoint](../crates/domain/src/compression.rs). Paid workers keep their employer as their workplace. In shortage 43, the new grouping assigned 15,815 rows to farms, up from 6,625, within the same 400,000 total rows. All 1,797 farm locations were represented.

| Shortage 43 | Separate people | 400,000 rows at `72657ec1` | Revised 400,000 rows |
| --- | ---: | ---: | ---: |
| Grain sold by households on day 1 | 357,114 | 346,805 | 350,965 |
| Most grain due to one dealer on day 1 | 392 | 1,121 | 385 |
| Sum of absolute differences in grain due to dealers on day 1 | 0 | 236,843 | 6,149 |
| Sum of absolute differences in grain held by mills at planning on day 3 | 0 | 156,496 | 30,163 |
| Mills planning a batch on day 3 | 23 | 87 | 9 |
| Mills with a different shift plan on day 3 | 0 | 94 | 14 |
| Flour produced on days 6–10 | 628,800 | 997,200 | 614,800 |
| Loaves produced by bakeries on days 11–15 | 1,351,680 | 2,524,160 | 1,332,480 |
| Total loaves produced on days 1–20 | 8,241,881 | 10,169,968 | 8,198,703 |
| Loaves per person per day in the poorest fifth on days 21–40 | 0.72272 | 0.87408 | 0.77625 |
| People alive on day 60 | 619,404 | 701,053 | 669,617 |

Match distributors by identity after `ProvisionPurchase` and compare their grain in transit. For each distributor, take the absolute difference from the same distributor in the reference and add across firms. Repeat with grain in stock at the mills after `Proposal`. The sum of absolute differences at the first collection fell by 97.4%. The revised mills still started too few batches on day 3. By days 11–15 the gap in bakery output had fallen from 1,172,480 excess loaves to a shortfall of 19,200.

### Daily regrouping

When considering a merge across market towns, the [GPU](../crates/enterprise/src/regrouping.rs) now counts the grain supply that would move with the smaller household. The estimate is grain sold that day plus any remaining grain above its reserve. A farm that sold three units and still holds twelve with eight reserved adds seven to the loss of a cross-town merge. A merge within its own town adds zero for this term. The estimate affects which groups share a row. Actual prices, delivery quantities, milling recipes and shift planning keep their existing rules. The estimate cannot predict the next dealer’s order or whether the next delivery will complete a mill’s batch.

Preserving farm locations alone brought the poorest fifth’s peak bread gap in shortage 43 down from 20.94% to 5.84%. Adding the daily cost raised that gap to 7.41% but lowered the mean production volume gap from 5.48% to 2.88%. The closing population gap fell from 13.18% at `72657ec1` to 8.11% with both changes. In shortage 45, adding the daily cost reduced peak production volume error from 10.20% to 5.85%.

Giving farm locations priority only at the town grouping step left a 13.65% production volume gap in shortage 43. Giving them workplace priority only when bread fell below one shopping cycle restored the previous transport result, but production volume differed by 11.15% in baseline 43. Both experiments missed a primary check.

### Production and distribution

The revised grouping improved agreement on food shortfalls, consumption and survival. Across the 20 main windows, the peak food shortfall gap fell from 4.74% to 1.89%, consumption from 7.85% to 5.75% and famine deaths from 4.23 to 3.31 per 100 initial people. Peak production volume error rose from 7.12% to 9.24%.

The mean production volume gap across the 18 million-person windows rose from 3.42% to 3.85%. Using the [same weighting by reference output](#production-by-good), bread and finished clothing moved closer to the reference. Freight moved further away.

| Good | `72657ec1` | Revised |
| --- | ---: | ---: |
| Bread | 2.59% | 1.82% |
| Wood | 3.74% | 4.00% |
| Steel | 10.38% | 10.31% |
| Freight carried | 15.99% | 27.97% |
| Linen | 8.13% | 9.29% |
| Cloth | 4.35% | 4.40% |
| Clothes | 9.74% | 8.75% |
| Luxury clothes | 7.46% | 4.35% |

On days 41–60 of baseline 42, operators carried 18.60 million freight units against 24.19 million in the reference. In baseline 44 they carried 22.87 million against 17.09 million. The errors have opposite signs and both contribute to the volume-weighted gap.

Baseline 43 moved closer on railway construction and utilization, although the gap in staffing grew. Operators used 3,883 units of steel through day 40 against 3,994 in the reference and 4,922 previously. The first segment still opened on day 18, a day early. For utilization, divide freight carried by scheduled service over the full window.

| Baseline 43 | Separate people | 500,000 rows at `72657ec1` | Revised 500,000 rows |
| --- | ---: | ---: | ---: |
| Operating segments on day 60 | 160 | 233 | 176 |
| Staffed railway shifts, days 41–60 | 653,348 | 623,424 | 601,325 |
| Scheduled service, days 41–60 | 48,629,826 | 67,462,038 | 55,677,861 |
| Freight carried, days 41–60 | 14,979,993 | 19,630,013 | 16,856,107 |
| Utilization, days 41–60 | 30.80% | 29.10% | 30.27% |

### When timber production diverges

Across the four million-person shortage runs, firms produced too much wood on days 6–10 and too little on days 16–25. The same pattern was present at `72657ec1`. These shorter intervals show the reversal within and across the scored windows. They are diagnostic comparisons and do not change the pass counts.

| Seed | Rows | Days 1–5 | Days 6–10 | Days 16–25 | Days 36–40 | Days 41–50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 500,000 | +1.07% | +22.06% | −2.38% | −28.98% | +0.82% |
| 43 | 400,000 | +1.31% | +17.42% | −11.35% | −3.83% | −18.46% |
| 44 | 500,000 | −0.02% | +17.10% | −12.70% | +128.91% | −34.72% |
| 45 | 500,000 | +0.03% | +21.65% | −7.79% | −13.60% | −22.48% |

For each daily observation, subtract cumulative `household_production` from `produced` for wood. The change over an interval gives firm output. Each entry is grouped firm output minus reference firm output, divided by reference firm output. The large positive gap on days 36–40 in seed 44 reflects 13.32 million units in the grouped run against 5.82 million in the reference. The other three seeds all fell short over those days.

### Shortages with 10,000 rows

Three separate stress runs started 100,000 people in 10,000 household rows for 20 days. The peak primary gap fell in each seed. Two of three runs passed all ten primary checks, unchanged from `72657ec1`. None passed all 23, down from one. The main regression was in seed 42, where the poorest fifth’s bread gap rose from 7.87% to 17.27%. These three windows are separate from the 28 above.

| Shortage seed | Primary before | Primary now | All 23 before | All 23 now | Largest gap now |
| --- | ---: | ---: | ---: | ---: | --- |
| 42 | 8.61% | 7.69% | 9.02% | 17.27% | Bread, poorest fifth |
| 43 | 11.17% | 10.15% | 11.17% | 10.15% | Consumption |
| 44 | 9.88% | 7.04% | 17.24% | 16.43% | Bread, middle fifth |

### Capacity with farm locations

The [ten-day capacity run](#capacity-with-the-revised-merge-score) started with one billion people in 100,000 allocated rows. The GPU verified 136,592 employment records. Of 96,586 occupied rows, 5,093 used overflow seats and none filled all 24. The median occupied row represented 5,216 people and the largest represented 778,463. There is no separate-person comparison at that size.

## Experiment with whole units at the mill

**The simulation retains the exchange rules from `f63bdf2f`.** Rounding only the grain payment and its corresponding flour limit brought the day-three mill count closer to the reference in shortage 43. It also pushed the production volume gap to 10.22% in baseline 43. Rounding the flour request as well almost eliminated the initial mill stock differences, but production volume error in shortage 44 rose from 8.35% to 15.91%.

Consider four farms that each need twelve loaves, with no flour or baking remainder on hand. At `f63bdf2f` the group requests 19 units of flour. Separate farms request five units each, or 20 in total. At the mill, five units of flour cost seven units of grain. Charging for 20 units of flour in one transaction uses only 25 units of grain, three fewer than the four separate payments. Both differences reduced grain stocks at the mills.

The second experiment used the number of farmers with [mill assignments](../crates/world/src/millers.rs) to round the [flour request](../crates/agents/src/households/food.rs). Both experiments used each mill’s farmer count when [checking available grain and settling the exchange](../crates/agents/src/production/grist.rs). They assumed equal shares, with any residual units distributed one apiece. For a total of $a$ units shared by $n$ farms and a divisor $d$, the sum of the individually rounded-up quantities is

$$
n\left\lfloor\frac{a}{nd}\right\rfloor + \min(a\bmod(nd), n).
$$

The calculation avoids a loop over farmers. It deducted one rounded fifth of the grain to find the available flour and added one rounded quarter of the flour actually delivered to find the grain payment. Stock, the cash available for tolls and the time available for baking still limited the exchange. The estimate could not recover unequal stocks or cash balances within a group of farmers at the same mill. Baking still carried one fractional remainder per row.

### Where the experiments helped

Rounding grain alone reduced the mean production volume error across the 18 main million-person windows, but fewer windows passed the strict 10% checks. The individual goods below use the [same weighting by reference output](#production-by-good) as the farm location study.

| Measure | `f63bdf2f` | Rounding grain only | Rounding both |
| --- | ---: | ---: | ---: |
| Main and additional windows passing the ten primary checks | 28/28 | 27/28 | 25/28 |
| Main and additional windows passing all 23 checks | 25/28 | 23/28 | 23/28 |
| Mean production volume gap | 3.85% | 2.94% | 3.91% |
| Bread | 1.82% | 2.34% | 1.95% |
| Wood | 4.00% | 3.25% | 4.93% |
| Freight carried | 27.97% | 9.44% | 12.48% |
| Clothes | 8.75% | 9.87% | 6.64% |
| Luxury clothes | 4.35% | 5.97% | 4.36% |

The lower overall freight gap hid differences in railway utilization. In baseline 43, rounding both quantities brought the day-60 operating segment count from 176 to 158 against 160 in the reference. Operators carried 13,154,970 freight units over 50,108,035 scheduled units on days 41–60. Utilization fell from 30.27% to 26.25% against 30.80% in the reference.

### Grain stocks and planned shifts

In the million-person shortage run for seed 43 with 400,000 rows, rounding both quantities matched day-one grain stock at every mill. By the close of day two, 11 of the 1,665 mills differed. The sum of their absolute differences was 73 units. The first three rows of the table use the [same observation times](#separating-stocks-from-deliveries) as the earlier study.

| Shortage 43 | Separate people | `f63bdf2f` | Rounding grain only | Rounding both |
| --- | ---: | ---: | ---: | ---: |
| Grain in mills after day 1 exchanges | 126,000 | 115,082 | 123,058 | 126,000 |
| Grain in mills after day 2 exchanges | 156,152 | 130,442 | 139,800 | 156,183 |
| Grain in mills at planning on day 3 | 416,880 | 386,913 | 396,271 | 412,284 |
| Mills planning a batch on day 3 | 23 | 9 | 11 | 21 |
| Mills with a different shift plan on day 3 | 0 | 14 | 12 | 2 |
| Total loaves produced on days 1–20 | 8,241,881 | 8,198,703 | 8,290,664 | 8,360,589 |
| People alive on day 60 | 619,404 | 669,617 | 676,290 | 669,163 |

With both quantities rounded, the closer match at the mills persisted for only part of the run. The sum of absolute grain stock differences at planning fell from 30,163 to 4,782 units on day 3, but it still reached 223,224 on day 10. Total bread output over the first 20 days moved further from the reference. The peak gap in bread consumed by the poorest fifth fell from 7.41% to 7.25% and the second fifth’s gap fell from 9.21% to 6.20%. All three windows passed all 23 measures.

### Timber output in shortage 44

In the million-person shortage run with 500,000 rows, rounding both quantities raised the production volume gap from 6.71% to 10.19% on days 21–40 and from 8.35% to 15.91% on days 41–60. Timber accounted for 15.42 percentage points of the last gap. The timing matters. In all three grouped runs below, timber firms produced too much on days 36–40 and too little on days 41–50. Aggregating over longer intervals hides part of the difference.

| Wood produced by firms | Separate people | `72657ec1` | `f63bdf2f` | Rounding both |
| --- | ---: | ---: | ---: | ---: |
| Days 36–40 | 5,819,910 | 12,309,420 | 13,322,250 | 13,538,520 |
| Days 41–45 | 12,215,790 | 9,453,900 | 9,616,620 | 8,686,110 |
| Days 46–50 | 17,400,660 | 12,427,920 | 9,716,310 | 12,379,230 |
| Days 41–60 | 50,722,980 | 42,772,080 | 43,672,380 | 37,058,880 |

On days 41–60, households gathered 730,503 units in the experiment against 724,591 in the reference. Firm output fell short by 13,664,100 units while household wood consumption was 26,432,831 against 25,677,737. The measurements locate the discrepancy in firms’ output. They do not establish which changes in orders, available workers or supplies caused it.

### Shortages with ten people per row

With both quantities rounded, all three 100,000-person shortage runs with 10,000 rows passed the ten primary checks, up from two. Only seed 43 passed all 23 measures. The figures below show the largest gap in each set of measures for the 20-day run.

| Seed | Primary at `f63bdf2f` | Primary in experiment | All 23 at `f63bdf2f` | All 23 in experiment | Largest gap in experiment |
| --- | ---: | ---: | ---: | ---: | --- |
| 42 | 7.69% | 8.18% | 17.27% | 13.49% | Bread, poorest fifth |
| 43 | 10.15% | 5.62% | 10.15% | 5.62% | Savings CDF |
| 44 | 7.04% | 9.91% | 16.43% | 14.56% | Bread, middle fifth |

Wood accounted for 9.71 percentage points of the 9.91% production volume gap in seed 44. Households gathered 167,889 units against 167,838 in the reference. Firms produced 3,731,370 against 4,549,920. Days 11–20 accounted for 752,250 of the 818,550 missing units at firms. Household wood consumption over the full run was 469,722 against 466,162.

## Bread orders and meals

These results describe `72657ec1`, before the farm location and grain supply changes.

Previously, a cohort too poor to buy bread could still increase the quantity requested by other shoppers in its row. The [restock calculation](../crates/world/src/purses/cohorts.rs) now adds a cohort’s shortfall to a priced bread or fuel order only if its own budget covers at least one unit. The spending limit still allows for a price change. Counting the whole shortfall of an eligible cohort leaves room to buy more units if a supplier offers a lower price. A request with no quote still measures physical need. With no spending power, the need remains visible and the row does not search.

The [GPU test](../crates/world/src/purses.rs) starts three groups with the same totals. Each has ten people, 545 ticks and four loaves. Five people have nine ticks each and five have 100 each. A loaf costs ten ticks. All three groups need six more loaves for everyone to eat.

| Loaves held by the poorer five | Loaves held by the richer five | Ordered | Delivered | Charged to poorer five | Charged to richer five | Fed | Hungry |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0 | 5 | 5 | 0 | 50 | 9 | 1 |
| 0 | 4 | 1 | 1 | 0 | 10 | 5 | 5 |
| 2 | 2 | 3 | 2 | 0 | 20 | 6 | 4 |

The second case exposed a rounding error. When five eligible buyers already had four loaves, the buyer receiving the new loaf also kept one of the old loaves. Only four ate. Now each eligible buyer keeps an equal whole share of the old stock. The remainder goes first to buyers getting fewer new loaves. No bread moves between the two savings cohorts. The third case checks a partial delivery, including the balances and food stocks after settlement.

These are cohort estimates. At checkout the simulation weighs claims at the integer mean price paid. A changed price, an earlier purchase or a shared bill can still change which people cover the cost. The [market settlement](../crates/markets/src/market/posting.rs) uses the row’s remaining cash when dividing a shared delivery of staples.

### Results against `38235afb`

Across the [paired comparisons](#reproduce-the-study), **20 of 20 windows passed all ten primary checks and 15 of 20 passed all 23 checks**. Both counts were unchanged. The peak primary gap fell from 8.61% to 7.85%. The comparisons use the same strict 10% limit and separate firms and orders. These cases guided development. A fresh 60-day Metal run with separate people in shortage 43 matched the saved reference byte for byte.

All 18 windows from the million-person runs passed the ten primary checks. The peak fell from 8.61% to 7.43%. The number passing all 23 checks rose from 13 to 14. The second-poorest fifth’s peak bread gap in shortage 45 fell from 10.83% to 9.23%. The remaining misses were all three windows of shortage 43 and days 21–40 of baseline 44, where the priced net output gap rose from 10.66% to 12.52%.

Both 100,000-person runs used 50,000 rows and seed 44. Transport passed all 23 checks. Shortage missed one check, as the second-poorest fifth’s bread gap rose from 8.45% to 11.19%.

In shortage 43, the poorest fifth ate 0.87408 loaves per person per day on days 21–40, up from 0.86630 against 0.72272 with separate people. The gap widened from 19.87% to 20.94%. On day 60 the grouped world had 701,053 people alive, up from 698,807 against 619,404 in the reference. The closing population gap rose from 12.82% to 13.18%.

### Where the bread gap appears

In shortage 43 the grouped world already held 700,121 more loaves before shopping on day 21. By the end of shopping that gap had grown to 836,222. The extra stock accumulated over earlier days. On day 5 the two worlds entered shopping with nearly the same stock, 1,064,588 loaves grouped against 1,069,505 separate. On day 15 the sum of positive household inventory changes during shopping reached 585,820 loaves grouped against 437,687 separate.

| Day 21 | Separate people | 400,000 rows at `38235afb` | Revised 400,000 rows |
| --- | ---: | ---: | ---: |
| Household loaves before shopping | 2,230,238 | 2,905,213 | 2,930,359 |
| Positive changes in household loaves during shopping | 367,670 | 544,546 | 503,357 |
| Household loaves after shopping | 2,597,414 | 3,449,690 | 3,433,636 |
| People in rows reporting missing supply after shopping | 706,980 | 638,292 | 623,569 |
| Loaves eaten by surviving cohorts | 420,043 | 570,881 | 562,773 |
| Household loaves at close | 2,176,767 | 2,877,998 | 2,870,093 |

To trace these flows, read the household ledger after `WorkPayment`, `ProvisionPurchase` and `PhysicalClose`. Sum positive changes in `Bread` per row to see where stocks rose. Other rows can lose stock, so this sum differs from the net change. Sum the daily trajectory’s `food_by_savings` for meals. The [food access flag](../crates/markets/src/market/unmet.rs) describes the row and can persist across days. It cannot identify each person’s shop visits.

Before shopping on day 21, 485,248 people in the revised run belonged to cohorts with no recorded bread. Only 143 of those people belonged to cohorts with less cash than one loaf per member at the remembered price. This comparison uses cohort totals. Individual balances can differ, and home production can appear in the household ledger before the cohort records catch up. The stock gap and the different supply reports warrant tracing earlier deliveries and production alongside eligibility.

### Flour and bakery output in shortage 43

**The grouped economy had less grain at its mills on day 3, yet more mills could start a batch.** At shift planning, the 1,665 flour mills held 385,506 units of grain against 416,880 in the reference. Each batch takes 500 units at one mill. Eight mills had enough in both runs, 79 only in the grouped run and 15 only in the reference. All 87 eligible mills in the grouped run and all 23 in the reference completed one batch each.

On days 6–10 the mills filled every planned shift in both runs, 2,493 shifts grouped against 1,572 separate. At the start of planning on day 11, 288 of 998 bakeries held the 500 units of flour needed for a batch, against 110 in the reference. On days 11–15, bakeries filled every planned shift as well, 5,916 against 3,168. In these windows the difference was already present when employers set their plans. Tracking how the first grain deliveries split across mills should help explain why so many more sites crossed the batch threshold.

To check these counts, match producers by identity, keeping `EnterpriseModel` equal to zero. Read input inventory, `FirstInputTicks` and `Plan` after `Proposal`. At the daily close, subtract `Slots` from `Plan` for staffed shifts and sum `FinishedToday` by good. The [shift calculation](../crates/economy/src/phases/mod.rs) limits production to whole batches at each site. The daily totals for mills and bakeries matched the trajectories on all 15 days in both runs.

The divergence in flour output came before the large gap in bread production. On days 6–10, mills in the grouped economy made 368,400 more units of flour than the reference. Bakeries made only 3,840 more loaves over those days. On days 11–15, bakeries made **1,172,480 more loaves** while households made 6,303 more. To separate the two sources, calculate the change in the cumulative `produced` and `household_production` series over the same days, then subtract household output from total output.

| Flow | Days | Separate people | 400,000 rows at `38235afb` | Revised 400,000 rows |
| --- | --- | ---: | ---: | ---: |
| Grain used | 6–10 | 786,000 | 1,247,000 | 1,246,500 |
| Flour produced | 6–10 | 628,800 | 997,600 | 997,200 |
| Bakery loaves | 6–10 | 2,668,800 | 2,648,320 | 2,672,640 |
| Flour used | 11–15 | 596,158 | 1,073,435 | 1,057,766 |
| Bakery loaves | 11–15 | 1,351,680 | 2,565,120 | 2,524,160 |
| Household loaves produced | 11–15 | 177,267 | 182,716 | 183,570 |

### Effects on production

Mean production volume error rose from 3.16% to 3.42% over the 18 windows. Using the [same weighting by reference output](#production-by-good), the gaps fell for steel, linen and cloth and grew for freight, timber and finished clothing.

| Good | `38235afb` | Revised |
| --- | ---: | ---: |
| Steel | 12.75% | 10.38% |
| Freight carried | 12.68% | 15.99% |
| Wood | 3.18% | 3.74% |
| Linen | 8.83% | 8.13% |
| Cloth | 4.45% | 4.35% |
| Clothes | 7.51% | 9.74% |
| Luxury clothes | 5.36% | 7.46% |

Baseline 43 illustrates the difference between total output and individual goods. On days 41–60, timber production moved from 67.22 million units to 59.93 million against 60.56 million in the reference. The production volume gap fell from 8.61% to 6.58%. Over the same days the grouped world produced 335,475 clothes, down from 352,285 against 355,895 in the reference.

Railways in that run opened their first segment on day 18, a day earlier than the reference and the previous grouped run. By day 60, 233 segments operated against 160 in the reference and 193 previously. The revised operators staffed more shifts and scheduled more service. The share of scheduled service used fell further below the reference.

| Baseline 43, days 41–60 | Separate people | 500,000 rows at `38235afb` | Revised 500,000 rows |
| --- | ---: | ---: | ---: |
| Staffed railway shifts | 653,348 | 596,231 | 623,424 |
| Scheduled service | 48,629,826 | 55,517,103 | 67,462,038 |
| Freight carried | 14,979,993 | 16,924,523 | 19,630,013 |
| Utilization | 30.80% | 30.49% | 29.10% |

### Alternative order limits

One experiment capped every cohort’s quantity at the number of whole units its budget covered at the quoted price. With the same correction to bread allocation, only 17 of 20 windows passed the ten primary checks and 13 passed all 23. Production volume error reached 11.07% in shortage 43 and 14.44% in baseline 42. This version was left out.

A second experiment restricted the eligibility rule to bread and adjusted old stocks only when there were too few new loaves to give each buyer one. In shortage 45 the second-poorest fifth’s bread gap fell to 8.13%. On days 41–60 the fourth fifth’s gap rose to 14.48% and production volume error reached 11.02%.

### Storage at one billion people

The [ten-day capacity run](#capacity-with-the-revised-merge-score) verified 137,073 employment records in 100,000 allocated rows. Of 96,499 occupied rows, 4,979 used more than four crew slots and one used all 24. The median occupied row represented 5,227 people and the largest represented 778,463. This checks packing at scale. There is no separate-person comparison at that size.

## Inventory and the cost of merging households at `38235afb`

Two workers can have the same occupation and produce the same good, yet a missed shift has different consequences if one employer has run out of stock. The [employment score](#production-effects-in-a-proposed-merge) now uses the existing [trial batch calculation](../crates/markets/src/market/demand.rs) to distinguish these jobs. The change affects which households share a row. Supplier discovery, allocation of sales, material orders and shift planning retain their existing rules.

The [paired comparisons](#reproduce-the-study) use the same separate-person trajectories as `064f8d8c`. A fresh 60-day Metal reference run for baseline 43 reproduced the saved trajectory byte for byte. Firms and orders stay separate throughout. These cases guided development and are not an independent validation set.

Across the six runs with one million people each, **18 of 18 windows passed the ten primary checks**, up from 17. The mean production volume gap fell from 3.47% to 3.16%. **13 of 18 windows passed all 23 checks**, down from 14. Baseline 43 cleared the production limit. Two new misses occurred on days 21–40. Priced net output in baseline 44 differed by 10.66%, and bread eaten by the second poorest fifth in shortage 45 differed by 10.83%.

Both 100,000-person windows passed all 23 checks. Including those two runs gives 20 of 20 windows passing the primary checks and 15 of 20 passing all 23.

The table reports the peak over the windows for each run. “Before” refers to `064f8d8c`. Production is the production volume gap, one of the ten primary measures.

| Scenario and seed | Rows | Primary before | Primary now | Production before | Production now | All 23 before | All 23 now |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline 43 | 500,000 | 12.06% | 8.61% | 12.06% | 8.61% | 12.06% | 8.61% |
| Baseline 44 | 500,000 | 6.03% | 5.31% | 3.17% | 3.91% | 6.38% | 10.66% |
| Shortage 43 | 400,000 | 8.51% | 6.08% | 3.60% | 6.08% | 20.13% | 19.87% |
| Shortage 45 | 500,000 | 5.44% | 5.67% | 4.18% | 5.67% | 9.89% | 10.83% |
| Transport 44, 20 days | 50,000 | 0.96% | 0.96% | 0.96% | 0.96% | 6.16% | 6.16% |
| Shortage 44, 20 days | 50,000 | 7.84% | 7.88% | 0.44% | 0.44% | 8.42% | 8.45% |
| Baseline 42 | 500,000 | 6.21% | 6.14% | 4.75% | 3.69% | 6.88% | 7.27% |
| Shortage 42 | 500,000 | 6.67% | 4.60% | 4.74% | 4.60% | 6.83% | 7.73% |

### Production by good

The largest gain was in freight carried. Linen also moved closer, while cloth, ordinary clothes and luxury clothes moved further away. For each good, sum the absolute output differences over the 18 windows from those six runs and divide by the total reference output of that good. This weights windows by reference volume and prevents overproduction in one window from cancelling a shortfall in another. The 10% limit applies to the [scored measures](#how-to-score-a-run), which combine output across goods.

| Good | `064f8d8c` | Revised |
| --- | ---: | ---: |
| Freight carried | 25.51% | 12.68% |
| Steel | 11.65% | 12.75% |
| Wood | 3.04% | 3.18% |
| Linen | 9.45% | 8.83% |
| Cloth | 2.71% | 4.45% |
| Clothes | 7.22% | 7.51% |
| Luxury clothes | 5.16% | 5.36% |

### Steel and railway service

In baseline seed 43, the initial allocation of steel remained different after grouping. Of 176 mills, 41 sold different quantities on day 2, and 12 ran out of stock in only one run. These counts matched `064f8d8c`. By day 40 the gap in total steel output had fallen from 3,264 units to 896. At the individual level 158 mills still differed in cumulative output.

| Baseline 43 | Separate people | 500,000 rows at `064f8d8c` | Revised 500,000 rows |
| --- | ---: | ---: | ---: |
| First segment opened on day | 19 | 17 | 19 |
| Steel produced through day 40 | 10,528 | 13,792 | 11,424 |
| Steel used by railways through day 40 | 3,994 | 5,060 | 4,531 |
| Operating segments on day 40 | 39 | 57 | 49 |
| Operating segments on day 60 | 160 | 233 | 193 |
| Staffed railway shifts, days 41–60 | 653,348 | 610,000 | 596,231 |
| Scheduled service, days 41–60 | 48,629,826 | 84,679,002 | 55,517,103 |
| Freight carried, days 41–60 | 14,979,993 | 24,389,718 | 16,924,523 |
| Utilization, days 41–60 | 30.80% | 28.80% | 30.49% |

The gap in scheduled service fell from 36.05 million to 6.89 million units. Utilization moved closer to the reference even as the gap in staffed shifts grew. On day 60, 79 of 211 operators had different segment counts, down from 84. To reproduce the comparison, [match firms at each daily close](#how-a-sale-triggered-a-production-batch). For utilization, divide total railway sales by total scheduled service (`FinishedToday`) over the window.

### Timber and household shortages

Higher late timber output widened the gap in baseline 43 and narrowed it in baseline 42. In seed 43, the grouped economy produced 67.22 million units on days 41–60, up from 64.37 million against 60.56 million in the reference. In seed 42 it produced 61.01 million, up from 58.27 million against 61.13 million.

In shortage 43, grouped timber production on days 21–40 reached 46.39 million units against 46.54 million in the reference. On days 41–60 it fell to 45.04 million against 49.08 million. The production volume gap on those last 20 days rose from 2.73% to 6.08%. The poorest fifth’s bread gap on days 21–40 fell from 20.13% to 19.87%. The closing population gap fell from 13.04% to 12.82%. All three windows still failed supplementary checks.

### Changes to trading and production that were left out

For each experiment that changed market rules, both the separate-person and grouped trajectories ran again with those rules. The comparisons measure agreement between resolutions within one version.

**Dealer orders and rounding.** At `064f8d8c`, all dealers matched on steel orders, demand and quotes at the end of day 1 in baseline 43. On day 2, just three distributors differed in steel in transit. Their deliveries changed from 48 to 47, 35 to 33 and 21 to 22 units under grouping. Mills sold 173 units in the reference and 171 in the grouped run. Matching all 176 mills by identity showed 41 with different sales and 12 that ran out in only one run. The sum of absolute sales differences was 50 units.

The market rounds down each cumulative proportional share. With five identical sellers and two units of demand, sellers 3 and 5 get the sales. With three units, sellers 2, 4 and 5 get them. Seller 3 loses a sale as demand rises. One experiment assigned the leftover units in the existing rank order within each consecutive set of offers with the same price, seller type and quantity.

For direct firm purchases, the change reduced the day 2 disagreements to 11 mills for sales and six for stockouts. The sum of absolute differences fell to 13 units for steel and from 416,912 to 201,576 units for wood. But the peak production volume gap rose from 12.06% to 12.71% in baseline 43 and from 4.18% to 17.97% in shortage 45. Changing only dealer bids for producer surplus left all 41 initial sales differences in place.

**Ordering materials for uncovered sales.** Another experiment subtracted finished stock and pipeline output from expected sales before rounding up to whole batches for material orders, as [shift planning](../crates/economy/src/phases/mod.rs) does. It retained the existing trial batch. Using it for industrial producers other than farms and builders reduced the baseline 43 volume gap to 4.52%. But on days 21–40 in shortage 43 the gap reached 15.82%. Wood accounted for 15.51 percentage points. Combining the inventory change with the direct purchase experiment raised the baseline 43 gap to 18.39%.

Baseline 42 showed why total steel production alone cannot predict rail service. The grouped economy produced 9,488 steel units through day 40 against 9,400 in the reference. Railway operators used 5,155 against 3,955 and opened 73 segments against 49. On days 41–60, they used 36.70% of scheduled service against 36.19%. They scheduled 75.50 million units against 50.56 million and carried 27.71 million against 18.30 million.

A narrower version kept the original material orders for staples and services. In baseline 43, the day 2 sales and stockout differences each fell to just one mill. By day 40, the steel output gap was 264 units, down from 3,264. But in shortage 45 on days 41–60, wood production fell to 32.12 million against 53.89 million. The volume gap reached 25.25%. Only 12 of 20 windows passed all 23 checks, down from 16.


### Capacity check

The [ten-day run](#capacity-with-the-revised-merge-score) with one billion people and 100,000 rows verified all 136,830 packed employment records. Of the 96,488 occupied household rows, 4,879 used more than four crew slots and one filled all 24. The median occupied row represented 5,241 people and the largest represented 778,463. There was no separate-person reference at this scale.

## Supplier discovery and the timing of railway construction at `064f8d8c`

The revised supplier rotation and [employment score](#production-effects-in-a-proposed-merge) passed the ten primary checks in **11 of 12** million-person windows, the same count as `55059b64`. The number passing all 23 checks rose **from seven to eight**. Both 100,000-person windows passed all 23, up from one. These are the [focused runs](#reproduce-the-study) used during development. Each number in the table is a peak over the run.

| Scenario and seed | Rows | Primary at `55059b64` | Revised primary | All 23 at `55059b64` | Revised all 23 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline 43 | 500,000 | 9.27% | 12.06% | 9.27% | 12.06% |
| Baseline 44 | 500,000 | 11.13% | 6.03% | 11.13% | 6.38% |
| Shortage 43 | 400,000 | 8.10% | 8.51% | 22.22% | 20.13% |
| Shortage 45 | 500,000 | 5.19% | 5.44% | 11.02% | 9.89% |
| Transport 44, 20 days | 50,000 | 2.44% | 0.96% | 11.90% | 6.16% |
| Shortage 44, 20 days | 50,000 | 8.41% | 7.84% | 8.41% | 8.42% |

As an additional check after choosing the changes, seed 42 ran with one million people and 500,000 rows. All six windows passed all 23 checks. The baseline peaked at 6.88% in bread eaten by the richest fifth. The shortage peaked at 6.83% in closing population. A fresh 60-day separate-person trajectory for baseline seed 43 matched the saved reference byte for byte.

**Railways.** The primary failure moved from baseline seed 44 to seed 43. On days 41–60 in seed 44, freight carried moved from 24.60 million units to 17.95 million against 17.09 million in the reference. In seed 43, it rose from 22.58 million to 24.39 million against 14.98 million. Rail accounted for 6.97 percentage points of that window’s 12.06% production volume gap. Wood output also rose, from 60.29 million to 64.37 million against 60.56 million.

**Shortages.** On days 41–60 of shortage seed 43, wood output rose from 44.48 million units to 47.80 million against 49.08 million. The production volume gap fell from 5.99% to 2.73%. All three windows still failed supplementary checks. On days 21–40 the poorest fifth’s bread gap fell from 22.22% to 20.13%. The closing population error on day 60 rose from 12.79% to 13.04%. The grouped run retained 70.01% of the opening population against 61.94% in the reference.

**Clothing.** In the short transport run, cloth output rose from 73,080 units to 80,010 against 90,412. In baseline seed 44 on days 21–40, cloth and luxury clothes moved closer to reference output. Linen and ordinary clothes moved further away.

| Baseline 44, days 21–40 | Separate people | `55059b64` | Revised |
| --- | ---: | ---: | ---: |
| Linen | 459,520 | 294,720 | 260,160 |
| Cloth | 964,110 | 943,929 | 967,834 |
| Clothes | 110,975 | 84,530 | 80,930 |
| Luxury clothes | 314,970 | 260,765 | 275,690 |

### How a sale triggered a production batch

The baseline seed 43 comparison at `55059b64` matched daily firm records by persistent identity. Both runs started with the same observed steel mills and railway operators. On day 2, 96 of the 176 steel producers sold different quantities. On day 3, five mills differed in output. All five filled every planned shift. Four planned eight shifts only in the grouped world and one planned eight only in the separate-person world.

For example, mill 1,001,698 held 12 iron and 1,789 coal in both runs at the close of day 2. In the grouped world it had sold its last two steel units. In the reference it still had both. An empty shelf and pipeline trigger a [trial batch](../crates/markets/src/market/demand.rs) even when forecast demand is zero. The mill produced eight steel units the next day in the grouped world and none in the reference.

The 211 railway operators had plans for 465 segments. Each unit of track work required four coal, eight steel and one locomotive. The following totals are through day 40. The stock counts show how many operators held enough of each input for one unit at the daily close.

| Measure | Separate people | 500,000 rows at `55059b64` | Revised 500,000 rows |
| --- | ---: | ---: | ---: |
| Day the first segment opened | 19 | 16 | 17 |
| Steel produced | 10,528 | 12,560 | 13,792 |
| Steel used by railway operators | 3,994 | 5,013 | 5,060 |
| Operators with enough coal | 198 | 195 | 201 |
| Operators with enough steel | 4 | 7 | 9 |
| Operators with a locomotive | 203 | 202 | 205 |
| Operating segments | 39 | 72 | 57 |

Steel was the least widely stocked input. The counts include companies that had already finished building. They cannot establish how many projects would have gone ahead with another delivery. To repeat this check, sample `Plan`, `Slots`, `Sales`, `Produced`, `RailOperating` and the inventory and use accounts after each day. Select producers by `EnterpriseModel`, match firms by identity, and use changes in cumulative production for daily output.

### Keeping merchant discovery independent of storage

Suppliers without stock or recorded demand can still enter a buyer’s search on a rotating schedule. The schedule used the merchant’s storage row, which shifts when households are compressed. It now uses the merchant’s persistent sequence, as the position review already does. In this run the rotation lasted 23 days.

Changing only this schedule moved day 2 steel inventory from 27,576 to 27,650 units against 27,648 in the reference. Cumulative steel output matched the reference on days 3 and 4 at 8 and 112 units. On day 5 it reached 160 against 152. By day 40 it reached 13,560 against 10,528. Fixing the schedule removed one source of early disagreement, but the later rail gap grew.

With both supplier and employment changes, 41 mills differed in sales on day 2, down from 96. Producers sold 171 steel units against 173 in the reference and 247 at `55059b64`. Mill 1,001,698 retained both units. All 176 mills matched reference production on day 3.

The revised network was closer to the reference on day 40, then grew faster. During days 41–60 it carried 63% more freight than the reference while using a smaller share of scheduled service. That overproduction coincided with fewer staffed shifts. Utilization below is the ratio of total freight carried to total scheduled service over the window.

| Baseline 43, days 41–60 | Separate people | 500,000 rows at `55059b64` | Revised 500,000 rows |
| --- | ---: | ---: | ---: |
| Staffed railway shifts | 653,348 | 653,593 | 610,000 |
| Operating segments on day 60 | 160 | 212 | 233 |
| Scheduled service | 48,629,826 | 72,211,076 | 84,679,002 |
| Freight carried | 14,979,993 | 22,584,154 | 24,389,718 |
| Utilization | 30.80% | 31.28% | 28.80% |

### Capacity with the revised merge score

The ten-day Metal run with one billion initial people and 100,000 household rows verified all 136,848 packed employment records. Of 96,514 occupied rows, 4,879 used more than four crew slots. One row filled all 24 slots, up from zero at `55059b64`. The median occupied row represented 5,237 people and the largest represented 778,463. This measures storage and packing. There is no separate-person comparison at this scale.

```bash
target/quick/examples/crew_storage --people 1000000000 --groups 100000 --days 10 --seed 42
```

### Experiments left out of this revision

An additional rail booking test used persistent seller identities and based both the rotation and seller priority range on the uncompressed number of participants. The first change in the baseline seed 43 trajectory appeared on day 28. Late rail freight rose from 24.39 million to 25.63 million units and the production volume gap rose from 12.06% to 15.47%. The existing rail booking rule remains in place.

A separate test split a savings bill with a fractional mean price into two purchases. For a bill of 161 ticks for two items, it first looked for someone who could pay 81, then checked the updated balances for a buyer who could pay 80. Both steps passed the individual affordability test. Restarting the allocation could give the same buyer a second item while another eligible buyer still waited for a first one. The change also raised the baseline seed 43 peak volume gap from 12.06% to 14.29%. In seed 44, output of luxury clothes on days 21–40 fell from 275,690 to 231,705 against 314,970 in the reference. The experiment was removed. The [existing checkout](#what-a-household-row-preserves) still shares any rounding remainder across a pooled bill.

## Contract terms, joint purchases and production effects at `55059b64`

The focused comparison revisits the failures at `a0633669`. In four million-person runs, **11 of 12 windows passed all ten primary checks**, up from 10. **Seven of 12 passed all 23 checks**, up from six. These cases guided development. They do not establish a generally reliable row budget.

Each number below is the largest gap across three 20-day windows. Both versions use the same separate-person trajectories, firm and order resolution, and strict 10% limit. During development, fresh Metal runs of both baseline and both shortage references matched the saved trajectories byte for byte.

| Scenario and seed | Rows | Earlier primary peak | Revised primary peak | Earlier peak across 23 | Revised peak across 23 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline 43 | 500,000 | 10.69% | 9.27% | 10.69% | 9.27% |
| Baseline 44 | 500,000 | 5.75% | 11.13% | 11.81% | 11.13% |
| Shortage 43 | 400,000 | 13.44% | 8.10% | 23.22% | 22.22% |
| Shortage 45 | 500,000 | 5.39% | 5.19% | 10.80% | 11.02% |

### Where the production gaps came from

The table shows physical output during each selected window. The employment-only run kept contract terms distinct and refreshed each household’s main job after transfers. The combined run also changed purchasing and the [merge score](#production-effects-in-a-proposed-merge). Differences between runs include subsequent changes in prices, employment and firm decisions.

| Scenario, seed and days | Good | Separate people | Earlier grouping | Employment changes alone | Combined |
| --- | --- | ---: | ---: | ---: | ---: |
| Shortage 43, 41–60 | Wood | 49,080,870 | 38,237,645 | 45,181,151 | 44,481,390 |
| Baseline 43, 41–60 | Rail freight | 14,979,993 | 20,367,810 | 15,620,451 | 22,584,154 |
| Baseline 44, 21–40 | Linen | 459,520 | 257,600 | 349,440 | 294,720 |
| Baseline 44, 21–40 | Cloth | 964,110 | 888,426 | 961,632 | 943,929 |
| Baseline 44, 21–40 | Clothes | 110,975 | 82,045 | 88,175 | 84,530 |
| Baseline 44, 21–40 | Luxury clothes | 314,970 | 269,065 | 277,300 | 260,765 |

In shortage seed 43 the final production volume gap fell from 13.44% to 5.99%. Wood’s contribution fell from 12.55 to 5.32 percentage points. All three windows still failed supplementary checks. On days 21–40 the poorest fifth’s bread gap fell from 23.22% to 22.22%, while the second fifth’s rose from 15.55% to 17.44%. In shortage seed 45 the second fifth’s gap rose from 10.80% to 11.02% in that window.

In baseline seed 43 the final production volume gap fell from 10.69% to 8.86%. Wood came within 0.5% of the reference, but rail freight overshot by 50.76%. The railways filled 653,593 shifts against 653,348 in the reference. At the close of day 41 they operated 79 segments against 45, rising to 212 against 160 on day 60. They scheduled 72,211,076 units of service against 48,629,826. Freight carried as a share of scheduled service was **31.28% against 30.80%**. The larger schedule accounts for most of the freight gap. For this check, sum `Sales` and `FinishedToday` over railway operators and days before dividing the two totals. Count staffed shifts as `Plan` less `Slots` and read `RailOperating` at the two daily closes.

In baseline seed 44, cloth and linen output moved closer to the reference but luxury clothing fell further behind. Making ordinary clothes requires both cloth and linen. Making luxury clothes requires ordinary clothes and dye. Priced net output stayed within 8.59% across the run. On days 41–60 the production volume gap reached 11.13%, with rail freight contributing 5.47 percentage points.

### Two 100,000-person checks

With 50,000 rows and seed 44, both 20-day runs passed the ten primary checks. Transport produced 73,080 units of cloth, up from 65,828 against 90,412 in the separate-person run. The priced net output gap fell from 15.52% to 11.90%, still over the limit. Cloth consumption includes export shipments. The aggregate series cannot attribute that change to domestic buyers alone. The shortage passed all 23 measures, although its largest gap rose from 5.50% to 8.41%.

### Employment capacity after preserving contract terms

The [crew storage example](crew_storage.rs) completed ten days with one billion initial people, 100,000 allocated rows, seed 42 and the default firm and order budgets. It verified 138,192 employment records, up from 106,268 at `a0633669`. Of 96,511 occupied rows, 5,016 used more than four employment slots and none filled all 24. The median occupied row represented 5,237 people and the largest represented 778,463. This checks capacity and employment packing only. There is no separate-person reference at this size.

## Population-weighted towns and whole-unit purchases at `a0633669`

**No single tested budget passed every scenario and seed.** With 100,000 people in 50,000 rows, all 16 windows passed the ten primary checks and 15 passed all 23. With one million people in 500,000 rows, 23 of 24 windows passed the primary checks and 21 passed all 23.

The opening town boundaries used to depend on how many rows represented a town and how many were vacant. Towns now count people at their source locations before grouping and living residents during subsequent surveys. Road freight queues use persistent identities, so a change of storage row leaves a firm's daily priority unchanged. Shoppers with identical balances can only spend their savings on whole units at the quoted price.

The tables give peak gaps across seeds and windows. A window passes only if every applicable measure stays strictly below 10%. The ten primary checks include savings, production mix and production volume. The 23-measure check also covers priced net output and bread consumption by savings fifth. The separate-person references include the revised town surveys. All 20 cached reference trajectories used for comparisons matched fresh runs byte for byte.

### One million people over 60 days

| Scenario | Rows | Savings CDF | Production mix | Production volume | Consumption | Primary passed | Primary peak | All 23 passed | All 23 peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 400,000 | 6.93 pp | 3.87% | 10.20% | 5.72% | 11/12 | 10.20% | 10/12 | 14.86% |
| Baseline | 500,000 | 5.95 pp | 4.07% | 10.69% | 5.67% | 11/12 | 10.69% | 10/12 | 11.81% |
| Shortage | 400,000 | 7.32 pp | 6.49% | 13.44% | 7.15% | 10/12 | 13.44% | 0/12 | 26.32% |
| Shortage | 500,000 | 4.82 pp | 4.05% | 8.85% | 6.66% | 12/12 | 8.85% | 11/12 | 10.80% |

At 500,000 rows, the ten primary checks passed in 23 of 24 windows, down from 24 at `dcdc856d`. All 23 measures passed in 21 windows, down from 23. Three windows missed the limit.

- Baseline seed 43, days 41–60. Production volume differed by 10.69%. Railways carried 20.37 units per initial person against 14.98 in the reference, accounting for 3.99 percentage points of the gap.
- Baseline seed 44, days 21–40. Net output at reference prices fell short by 11.81%. The grouped world produced 269,065 units of luxury clothing against 314,970 in the reference.
- Shortage seed 45, days 21–40. Bread eaten by the second savings fifth differed by 10.80%. The previous miss in the fourth fifth in seed 43 fell from 11.04% to 9.11%.

In the shortage at 400,000 rows, ten windows passed the primary checks but all twelve missed at least one supplementary measure. The largest gap was 26.32% in priced net output in seed 42 on days 1–20. Bread eaten by the poorest fifth differed by 23.22% in seed 43 on days 21–40. In the final window of that run the volume error reached 13.44%, of which wood accounted for 12.55 percentage points.

Two additional baseline budgets were tested on seeds 43 and 44. At both budgets four of six windows passed all 23 checks. Both misses occurred on days 41–60.

| Household rows | Seed 43 gaps at or above 10% | Seed 44 gaps at or above 10% |
| ---: | --- | --- |
| 666,667 | Savings 12.07 pp, production volume 12.08% | Priced net output 12.91% |
| 750,000 | Savings 14.66 pp, production volume 11.45% | Savings 13.62 pp, priced net output 10.03% |

### 100,000 people over 20 days

The first ten columns cover seeds 42–44. The last column gives the largest gap across the same 23 measures in a separate run with seed 46. No tested row budget kept all four scenarios under the limit.

| Scenario | Rows | Savings CDF | Production mix | Production volume | Consumption | Primary passed | Primary peak | All 23 passed | All 23 peak | Seed 46 peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 33,334 | 1.25 pp | 1.72% | 3.45% | 1.52% | 3/3 | 3.45% | 3/3 | 5.21% | 4.50% |
| Baseline | 40,000 | 1.12 pp | 1.25% | 2.58% | 1.51% | 3/3 | 2.58% | 3/3 | 5.66% | 4.98% |
| Baseline | 45,000 | 1.16 pp | 1.99% | 3.79% | 1.12% | 3/3 | 3.79% | 3/3 | 4.46% | 5.22% |
| Baseline | 50,000 | 1.24 pp | 1.94% | 3.89% | 1.49% | 3/3 | 3.89% | 3/3 | 6.62% | 5.43% |
| Transport | 33,334 | 0.71 pp | 2.70% | 4.04% | 0.54% | 3/3 | 4.04% | 3/3 | 9.11% | 3.94% |
| Transport | 40,000 | 1.12 pp | 1.52% | 2.70% | 0.42% | 3/3 | 2.70% | 3/3 | 8.54% | 5.10% |
| Transport | 45,000 | 1.54 pp | 1.20% | 2.40% | 0.52% | 3/3 | 2.58% | 2/3 | 17.26% | 6.01% |
| Transport | 50,000 | 1.11 pp | 2.07% | 3.76% | 0.58% | 3/3 | 3.76% | 2/3 | 15.52% | 5.47% |
| Concentrated | 33,334 | 1.76 pp | 3.36% | 6.24% | 0.77% | 3/3 | 6.24% | 3/3 | 6.24% | 6.57 pp |
| Concentrated | 40,000 | 1.93 pp | 4.19% | 8.40% | 0.69% | 3/3 | 8.40% | 3/3 | 8.40% | 9.54% |
| Concentrated | 45,000 | 2.42 pp | 5.44% | 10.02% | 0.76% | 2/3 | 10.02% | 2/3 | 10.02% | 6.69 pp |
| Concentrated | 50,000 | 2.85 pp | 4.75% | 9.84% | 0.67% | 3/3 | 9.84% | 3/3 | 9.84% | 7.50% |
| Shortage | 10,000 | 7.51 pp | 3.29% | 7.47% | 8.35% | 3/3 | 8.35% | 0/3 | 16.16% | 11.77% |
| Shortage | 33,334 | 4.09 pp | 1.60% | 4.12% | 11.70% | 2/3 | 11.70% | 2/3 | 11.70% | 8.67% |
| Shortage | 40,000 | 2.96 pp | 2.97% | 6.75% | 11.24% | 2/3 | 11.24% | 2/3 | 11.24% | 5.59% |
| Shortage | 45,000 | 1.78 pp | 1.44% | 3.47% | 4.54% | 3/3 | 4.54% | 2/3 | 21.68% | 6.29% |
| Shortage | 50,000 | 1.53 pp | 1.56% | 3.91% | 5.25% | 3/3 | 5.25% | 3/3 | 7.33% | 8.94% |

With 50,000 rows, the peak shortage gap across seeds 42–44 fell from 29.55% at `dcdc856d` to 7.33%. Seed 46 also passed with an 8.94% gap. The only miss across all four scenarios at that budget was priced net output in transport seed 44. The grouped world produced 65,828 units of cloth against 90,412 in the reference. The priced net output gap was 15.52% at 50,000 rows and 9.11% at 33,334 rows.

At 40,000 rows, the 11.24% consumption gap in shortage seed 43 also appeared in the independent parity check. The 45,000-row follow-up passed that seed but missed by 21.68% for bread eaten by the second savings fifth in shortage seed 44. The budget changed which households shared decisions. There is no fixed cap on people per group based on these measurements.

### Experiments left out of the implementation

Using persistent seller identities for rail bookings raised the late production volume gap in baseline seed 43 from 10.69% to 13.97%. A separate experiment replaced daily wear draws with a regular replacement schedule. It reduced the short transport gap at 50,000 rows in seed 44 to 4.53%, but missed the limit in five of the first twelve million-person windows tested. The regular schedule also changed the separate-person reference. Both experiments were removed.

## Independent food and fuel searches at `dcdc856d`

With **500,000 household rows for one million people**, all ten primary measures stayed below 10% in **24 of 24 windows**. Including the 13 supplementary measures, **23 of 24 windows** passed. All eight separate-person runs matched the earlier references byte for byte. The table gives the largest gap for each measure across seeds 42–45 and three 20-day windows.

| Scenario | Rows | Savings CDF | Production mix | Production volume | Consumption | Primary passed | Primary peak | All 23 passed | All 23 peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 500,000 | 6.35 pp | 5.10% | 8.85% | 5.26% | 12/12 | 8.85% | 12/12 | 8.88% |
| Baseline | 600,000 | 11.17 pp | 5.19% | 9.14% | 3.80% | 9/12 | 11.17% | 7/12 | 15.65% |
| Shortage | 500,000 | 4.06 pp | 3.95% | 9.22% | 5.02% | 12/12 | 9.22% | 11/12 | 11.04% |
| Shortage | 600,000 | 4.87 pp | 8.04% | 14.88% | 5.53% | 11/12 | 14.88% | 9/12 | 14.88% |
| Shortage | 666,667 | 3.51 pp | 6.32% | 13.89% | 6.07% | 11/12 | 13.89% | 10/12 | 14.14% |
| Shortage | 750,000 | 3.85 pp | 5.43% | 11.62% | 6.06% | 11/12 | 11.62% | 11/12 | 11.62% |

The GPU now factors the cost of sharing a fuel search into its daily decisions about which households to split and merge. At 500,000 rows, the largest shortage production volume gap fell from 16.24% to 9.22%. In seed 43 on days 41–60, people in the fourth savings fifth ate 0.4725 loaves per day in the grouped world and 0.5311 in the reference, an 11.04% shortfall. Closing population differed by 9.94% in the same window.

The 600,000-row follow-up tested both scenarios after the first sweep. The fourth fifth's bread gap in shortage seed 43 fell to a peak of 6.80%. In baseline seed 43, priced net output differed by 15.65% on days 21–40. On days 41–60, the share of people with at most 8,191 ticks of savings was 11.17 percentage points higher than in the reference. In shortage seed 45, wood accounted for 14.38 percentage points of the 14.88% production volume gap.

Increasing the shortage budget to 750,000 rows brought all five bread consumption gaps below the limit. Production volume then exceeded the limit in seed 44 on days 41–60. The grouped world produced 41.45 units of wood per initial person against 51.45 in the reference. Wood accounted for 11.30 percentage points of the 11.62% gap.

A follow-up at 666,667 rows failed in two windows. Bread eaten by the second savings fifth differed by 14.14% in seed 42 on days 1–20. Production volume differed by 13.89% in seed 45 on days 41–60, with wood accounting for 11.37 percentage points. Two bread measures also missed in that window.

Seed 45 revealed the timber discrepancy after the initial food-search study. It was included when evaluating the fuel adjustment, so it is no longer an independent check for that adjustment. The tests kept the same firm and order resolution, scoring equations and strict 10% threshold.

### Earlier results with independent food searches alone

With **500,000 household rows for one million people**, all 23 measures stayed strictly below 10% in **23 of 24 windows**. The first 18 windows were the development runs. At `930d3b13`, 10 of those 18 windows passed the same check. This experiment favored separate searches for households short of both bread and cash, charged for shared food searches during regrouping and kept more precision in hunger and cold histories.

| Scenario | Peak savings CDF | Peak production mix | Peak production volume | Peak consumption | All 23 passed | Largest gap |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline, seeds 42–44 | 6.10 pp | 5.10% | 8.85% | 5.26% | 9/9 | 8.88% in priced net output |
| Shortage, seeds 42–44 | 3.75 pp | 4.48% | 9.54% | 4.36% | 9/9 | 9.73% in closing population |
| Baseline, seed 45 | 6.35 pp | 2.92% | 5.95% | 3.38% | 3/3 | 6.35 pp in savings CDF |
| Shortage, seed 45 | 3.92 pp | 8.18% | 16.24% | 5.02% | 2/3 | 16.24% in production volume |

Among seeds 42–44, the shortage gap for bread eaten by the poorest fifth fell from a peak of 17.33% to 9.71%. Production volume error rose from 8.37% to 9.54%. The largest difference was in shortage seed 43 on days 41–60. The grouped world ended with 67.97% of the starting population alive, including births, compared with 61.94% in the reference.

Seed 45 was tested after selecting the grouping and hardship changes. In shortage days 41–60, wood production was 31.32 units per initial person in the grouped world and 42.82 in the reference. Wood accounted for 14.29 percentage points of the 16.24% production volume gap. Bread eaten by the fourth savings fifth differed by 11.42%. Both exceeded the 10% limit.

### Short runs with independent food and fuel searches

Each short run covers 100,000 people for 20 days. The table gives peaks across seeds 42–44, with a separate reference for each scenario and seed. Baseline, transport and concentrated markets passed all 23 measures at 33,334 rows. The shortage is more sensitive to the budget. The simulation never changes its row budget based on the scenario.

| Scenario | Rows | Savings CDF | Production mix | Production volume | Consumption | Primary passed | Primary peak | All 23 passed | All 23 peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 33,334 | 1.12 pp | 1.39% | 4.76% | 2.81% | 3/3 | 4.76% | 3/3 | 4.76% |
| Concentrated | 33,334 | 2.06 pp | 4.31% | 9.11% | 0.99% | 3/3 | 9.11% | 3/3 | 9.11% |
| Transport | 33,334 | 1.12 pp | 3.90% | 7.04% | 0.59% | 3/3 | 7.04% | 3/3 | 8.99% |
| Shortage | 10,000 | 4.23 pp | 1.09% | 2.68% | 12.51% | 2/3 | 12.51% | 0/3 | 53.91% |
| Shortage | 33,334 | 3.87 pp | 1.70% | 6.39% | 13.94% | 2/3 | 13.94% | 0/3 | 27.09% |
| Shortage | 50,000 | 3.69 pp | 3.55% | 9.51% | 13.46% | 2/3 | 13.46% | 0/3 | 29.55% |
| Shortage | 66,667 | 7.54 pp | 6.95% | 14.69% | 14.06% | 1/3 | 14.69% | 1/3 | 31.34% |
| Shortage | 75,000 | 1.59 pp | 1.71% | 3.81% | 5.79% | 3/3 | 5.79% | 0/3 | 18.78% |
| Shortage | 80,000 | 3.06 pp | 2.95% | 6.81% | 6.71% | 3/3 | 6.81% | 0/3 | 18.32% |
| Shortage | 90,000 | 0.93 pp | 3.90% | 8.17% | 6.25% | 3/3 | 8.17% | 1/3 | 11.90% |
| Shortage | 95,000 | 2.68 pp | 6.52% | 14.35% | 7.34% | 2/3 | 14.35% | 1/3 | 22.66% |
| Shortage | 99,999 | 0.46 pp | 1.88% | 4.79% | 4.78% | 3/3 | 4.79% | 3/3 | 7.33% |

The `cargo parity` distribution check passed at 10,000, 33,334 and 75,000 rows for all three shortage seeds. It checks savings CDF, production mix and production volume. The consumption check failed on every seed at all three budgets. At 10,000 rows in seed 44, consumption differed by 12.51%. People in the second savings fifth ate 0.2628 loaves per day in the grouped world and 0.1707 in the reference, a 53.91% excess. The passing 99,999-row run allocated almost one row per person, including vacancies, so it shows little potential for storage savings.

The shortage at 75,000 rows illustrates a tradeoff. With only food in the shared search cost, all 23 measures passed across three seeds with a peak of 9.96%. Adding fuel lowered the peak production volume gap from 5.31% to 3.81%. However, the bread gaps reached 10.20% for the poorest fifth in seed 42 and 11.53% and 18.78% for the second fifth in seeds 43 and 44. Even at 90,000 rows, bread in the second fifth differed by 11.90% in seed 44.

Increasing the number of rows changes which households share a location, a market search or a job. In a separate experiment, towns formed from the original household locations weighted by the people each represented. This reduced the peak short shortage gap at 33,334 rows from 27.09% to 10.98%. In the million-person shortage with 500,000 rows, production volume missed by 10.61% in seed 43 and bread eaten by the second savings fifth missed by 10.78% in seed 45. Counting people in subsequent town surveys and unmet orders left those two results unchanged. The implementation at `dcdc856d` kept the existing town map.

## What a row target means

A target of 100,000 rows for a million people gives an average of ten people per allocated row when the target is met. The distribution of occupied row sizes can be very uneven. Vacancies contain nobody, and a single row may represent thousands of people. The eight cohorts within a row bound the number of joint economic profiles. Each profile carries a member count.

Earlier daily matching rejected a merged population above four times the rounded-up initial mean. The matcher now checks that the sum fits in a 32-bit unsigned integer, applies compatibility checks and ranks eligible merges by behavioral loss. The larger group hosts the smaller one. The number of available rows still limits splits, and relationships must fit in the available seats. The GPU also used to cut a shopping or employment group every four times the average number of rows per search. It now chooses the finest common grouping key that fits the search budget and keeps matching keys together. Town boundaries remain mandatory.

The [crew storage example](crew_storage.rs) reports the minimum, median, 95th percentile, 99th percentile and maximum number of living members per occupied household. It counts vacant rows separately. These figures describe actual sizes after the requested number of simulated days.

### One billion people with population-weighted towns at `a0633669`

Both Metal runs used seed 42 and the example's default firm and order budgets for ten days. The larger run crosses the old sort key's 32-bit boundary. The example checked every employment record after packing it on the GPU. A separate-person reference at this scale was unavailable, so the runs establish capacity only.

| Allocated rows | Occupied rows | Minimum people | Median people | 95th percentile | Maximum people | Verified employment records |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100,000 | 96,825 | 1 | 5,260 | 34,865 | 778,463 | 106,268 |
| 1,050,000 | 1,017,195 | 1 | 496 | 3,387 | 72,330 | 839,440 |

At 1,050,000 rows, 6,834 households used employment overflow and one filled all 24 seats. The live crew table used 515.8 MB compared with 1,927.9 MB for a dense table. Savings overflow was much more common. With 1,011,475 rows using it, the live purse table took 932.5 MB, slightly more than the 928.2 MB required for eight slots in every household row.

```sh
target/quick/examples/crew_storage --people 1000000000 --groups 100000 --days 10
target/quick/examples/crew_storage --people 1000000000 --groups 1050000 --days 10
```

### Live GPU employment storage

Each crew row has four inline slots. The GPU allocates a block of 20 more slots for a row when any of those slots is used. This applies to the eight saved employment fields and to daily hiring and pay fields. A pool that runs out of space grows before the GPU replays the day from the audited state. The limit of 24 distinct contracts per row is independent of the number of people those contracts cover. Checkpoint format 66 still serializes all 24 slots. Loading a checkpoint with overflow records temporarily builds a full logical table.

The following ten-day Metal runs at `ed922874` use seed 42, 100,000 household rows and the example’s default firm and order targets. Both storage columns include employment, other links and daily scratch space for a single live table. The live size also includes the sparse index and allocated overflow capacity. The dense size uses the same row allocation with all 24 slots for every row. Neither figure includes a copy of the audited state, checkpoint download buffers or the rest of the simulation.

| Starting population | Occupied rows | Median people | Maximum people | Verified employment records | Live bytes | Dense bytes | Reduction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000,000 | 96,875 | 5 | 520 | 48,591 | 48,232,964 | 183,658,752 | 73.74% |
| 1,000,000,000 | 96,879 | 5,324 | 778,463 | 104,335 | 50,234,884 | 183,658,752 | 72.65% |

The second run at each scale reproduced the link counts, row size percentiles and allocation sizes. There were workers in overflow slots in 88 households at one million people and 1,242 households at one billion. No household filled all 24 slots. The larger run ended with 999,922,295 living people. The example separately packed the occupied employment records into compressed sparse rows with offsets. Those records took 1,954,916 and 3,738,724 bytes respectively. This packing benchmark excludes the other relationships and daily scratch space. Neither capacity run has a separate-person reference for accuracy.

```sh
target/quick/examples/crew_storage --people 1000000 --groups 100000 --days 10
target/quick/examples/crew_storage --people 1000000000 --groups 100000 --days 10
```

### Live GPU household storage

The GPU keeps four slots in every household row, including the slot for people with no savings. A row that needs another slot draws a block of four from the same kind of pool used for employment records. A single block holds the extra savings bands together with their inventories, income, employment, arrears, meals and hardship histories. The pool reserves up to 25% spare capacity, capped by the available rows before alignment. Checkpoint format 66 still stores all eight slots. Restoring a checkpoint temporarily builds the full table.

The ten-day runs below use seed 42 and the storage example’s default firm and order targets. Each size covers one live table. It excludes the audited copy and temporary buffers. The first dense column isolates the cost of keeping eight slots per household. The second also includes the trailing firms that the previous layout allocated. The reduction uses the second column.

| People | Household rows | Rows using overflow | Live bytes | Dense household bytes | Dense bytes including firms | Reduction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000,000 | 500,000 | 57,779 | 270,634,500 | 442,028,288 | 450,854,144 | 39.97% |
| 1,000,000 | 100,000 | 58,198 | 76,628,484 | 88,428,288 | 92,105,728 | 16.80% |
| 1,000,000,000 | 100,000 | 96,837 | 88,842,756 | 88,428,288 | 92,784,640 | 4.25% |

At one billion people, 96,837 of the 96,879 occupied rows used the overflow slots. The index and spare capacity cost 414,468 bytes more than the dense household-only layout. Omitting firm rows still saved space overall. The largest household represented 778,463 people. The run verified 104,335 employment records and ended with 999,922,295 living people. These figures measure capacity. They do not establish accuracy at this scale.

Two further ten-day GPU runs after the food, fuel and hardship changes reproduced the billion-person storage and employment counts. Occupied rows represented between 1 and 778,463 people. The median was 5,324, the 95th percentile was 34,256 and the 99th percentile was 83,015. The 100,000-row allocation included 3,121 vacancies.

```sh
target/quick/examples/crew_storage --people 1000000 --groups 500000 --days 10
target/quick/examples/crew_storage --people 1000000 --groups 100000 --days 10
target/quick/examples/crew_storage --people 1000000000 --groups 100000 --days 10
```

### Accuracy after changing household storage at `930d3b13`

At 500,000 household rows for one million people, **all six 60-day GPU trajectories matched the dense version at `ed922874` byte for byte**. These runs used separate firms and orders. All 18 windows passed the ten primary measures. The maximum savings CDF gap was 6.10 percentage points, production mix peaked at 5.10% and production volume at 8.85%. Across all 23 measures, 10 of 18 windows passed. The largest gap was 17.33% in bread eaten by the poorest fifth during days 21–40 of shortage seed 43. The 20-day shortage run with 100,000 people, 33,334 rows and seed 43 also matched its dense trajectory. Its primary peak was 4.79%, while the poorest fifth’s bread gap reached 41.91%.

There is a timing difference between the household ledger and savings bands. Moving fares can post after the daily household settlement. In a shared-shopping run with 20,000 people, 1,000 household rows, 100 order groups and seed 42, 12 households still showed the fare in their savings on day one. The ledger had already deducted 100 ticks per mover. The audit uses the household average if the savings bands disagree with the ledger. The next wallet settlement reconciles the totals.

An experiment charged registry payments directly to cohorts before the audit. This reconciled the 12 households, but only 16 of 18 primary windows passed at 500,000 rows. Production volume missed by 10.34% in the baseline and 11.42% in the shortage. The storage change keeps the existing settlement timing and scoring equations.

### Earlier household sizes

The following Metal runs used seed 42 and ten days at `b61e50ee`. Each used the example’s defaults of one firm row per 24 targeted households, at least 1,000 firm rows and a target of 40,000 shopping and employment groups. They verify storage and settlement at different scales. They have no separate-person reference for estimating accuracy.

| Starting population | Row target | Occupied | Vacant | Minimum | Median | 95th | 99th | Maximum | Crew records verified |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000,000 | 1,000 | 975 | 8 | 1 | 318 | 3,680 | 9,038 | 27,250 | 2,254 |
| 100,000,000 | 10,000 | 9,691 | 309 | 1 | 2,867 | 42,585 | 131,519 | 412,684 | 11,472 |
| 1,000,000,000 | 100,000 | 96,879 | 3,121 | 1 | 5,326 | 34,303 | 82,745 | 778,463 | 104,452 |

The largest run ended with 999,922,258 living people. No household filled all 24 employment seats. Packing the employment records with offsets required 3,742,468 bytes against 76,800,000 bytes for the fixed employment records. Adding one overflow slot per allocated household raised the packed total to 6,942,468 bytes. At that revision runtime settlement used fixed records.

```sh
target/quick/examples/crew_storage --people 1000000 --groups 1000 --days 10
target/quick/examples/crew_storage --people 100000000 --groups 10000 --days 10
target/quick/examples/crew_storage --people 1000000000 --groups 100000 --days 10
```

## Railway construction and wood supply at `ed922874`

Railway construction now spends one crew-day and one set of materials per track length unit. Paid work on a partially built segment survives checkpoint restoration. Crews that maintain or extend the network cannot also drive carts during those minutes. A railway forecasts service on open lines, schedules up to one wagon above expected demand per region and divides scarce fuel among the scheduled regions.

Booking reserves delivery capacity. Each sale consumes service and burns coal according to the total sold so far that day. At close, the operator cancels unsold service in its inventory and production accounts and clears the corresponding regional availability. Only the amount carried counts toward the day’s physical output. The operator retains the original schedule for inspection. The same equations and units apply to the reference and grouped runs.

Timber producers count sales in full. If they cannot cover missed orders with stock on hand, they add a day’s share of the unfilled orders to forecast demand. This uses the same coverage and delivery period as the merchant calculation. Independent coal and wood searches write separate heating targets.

### One million people over 60 days

At **500,000 household rows**, all 18 windows passed the original ten measures. The largest gap was 8.85% in production volume on days 41–60 of baseline seed 43. Peak savings error was 6.10% and peak production mix error was 5.10%. The same row budget had a 15.37% peak volume error when the simulation counted idle trains as output. Both studies use the same scoring equations. Each uses separate-person trajectories from its own simulation version.

The table shows peaks over nine windows per scenario. A window passes only if every included gap is strictly below 10%. The ten primary measures use `--metric worst`. The wider check uses `--metric all-windows` to include the 13 supplementary measures in the same window. Day 60 living population is the mean percentage of the initial population, including births. The reference finished at 99.88% in the baseline and 63.07% in the shortage.

| Scenario | Rows | Savings CDF | Production mix | Production volume | Consumption | Primary passed | Primary peak | All 23 passed | All 23 peak | Day 60 living |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 250,000 | 6.93% | 5.48% | 11.48% | 10.53% | 8/9 | 11.48% | 7/9 | 11.48% | 99.86% |
| Shortage | 250,000 | 8.15% | 6.01% | 12.46% | 7.15% | 7/9 | 12.46% | 1/9 | 24.54% | 70.61% |
| Baseline | 333,334 | 7.12% | 8.11% | 12.74% | 5.04% | 6/9 | 12.74% | 6/9 | 12.74% | 99.86% |
| Shortage | 333,334 | 6.83% | 5.32% | 11.27% | 4.81% | 8/9 | 11.27% | 1/9 | 24.43% | 69.65% |
| Baseline | 500,000 | 6.10% | 5.10% | 8.85% | 5.26% | 9/9 | 8.85% | 9/9 | 8.88% | 99.86% |
| Shortage | 500,000 | 4.96% | 3.91% | 8.37% | 3.57% | 9/9 | 8.37% | 1/9 | 17.33% | 68.73% |
| Baseline | 800,000 | 18.46% | 3.23% | 8.35% | 3.52% | 6/9 | 18.46% | 5/9 | 18.46% | 99.85% |
| Shortage | 800,000 | 4.18% | 4.04% | 9.96% | 4.30% | 9/9 | 9.96% | 6/9 | 11.71% | 65.93% |

At 250,000 rows, wood led all three primary misses, each in the last 20 days. Baseline seed 42 also missed on consumption at 10.53%. In shortage seed 43 the grouped world produced 38.78 wood units per initial person against 49.08 in the reference. That difference accounted for 11.92 percentage points of the 12.46% volume error.

At 500,000 rows, every supplementary mean passed. The poorest fifth’s bread consumption gap in the shortage averaged 9.70% but reached 17.33% on days 21–40 of seed 43. Six shortage windows missed on this measure. Bread consumption in the second and fourth fifths also exceeded 10% in some windows. The final headcount in shortage seed 43 differed by 10.21% of the reference count.

Increasing the budget to 800,000 rows reduced the worst shortage bread gap to 11.71%, in the second fifth on days 1–20 of seed 42. The baseline savings distribution diverged in all three seeds on days 41–60. In seed 43 the share holding at most 8,191 ticks was 18.46 percentage points above the reference. **No tested budget passed all 23 measures in every window.**

### 100,000 people over 20 days

Each cell gives the largest primary gap followed by the largest gap across all 23 measures for seeds 42, 43 and 44. Both row budgets passed every primary check. Including the supplementary measures, 17 of 24 windows passed.

| Rows | Baseline | Shortage | Transport | Concentrated | Primary passed | All 23 passed |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25,000 | 4.19% / 4.19% | 6.37% / 25.39% | 9.26% / 14.54% | 8.70% / 8.70% | 12/12 | 8/12 |
| 33,334 | 4.76% / 4.76% | 8.00% / 41.91% | 7.04% / 8.99% | 9.11% / 9.11% | 12/12 | 9/12 |

The poorest fifth’s bread consumption had the largest supplementary gap at both budgets in the shortage. All six shortage windows missed the wider check. The remaining miss came from net output valued at opening prices in transport seed 44 at 25,000 rows.

The short and long studies cover 2,520 simulated days including the references. Railway production equaled freight used and closing railway inventory was zero every day. After fixing the display of scheduled capacity, the seed 43 baseline and shortage were rerun for the separate-person reference and 500,000 rows. All four daily trajectory files matched byte for byte. Rescoring with the previous scorer reproduced all ten-measure pass counts and peaks.

### Comparison with scheduled railway capacity

An intermediate version of the same model counted the entire schedule as output and charged unused service to input use the following morning. The table below records those GPU runs before the change to daily settlement. All three settings used matching separate-person runs from that version of the simulation.

At 250,000 rows, **14 of 18 windows passed** the strict ten-measure check. Savings and production mix stayed below 10% in all 18 windows. Production volume exceeded the limit in four. The worst gap fell from 14.41% in the earlier study to 12.64%. The number of failing windows stayed the same. Peak savings error rose from 7.38% to 8.15% and peak mix error fell from 7.44% to 6.43%.

The table gives the largest gap for each measure over three seeds and three windows per seed. Living population is the mean day 60 count as a percentage of the initial population. The separate-person reference finished at 99.87% in the baseline and 63.07% in the shortage.

| Scenario | Household rows | Savings CDF | Production mix | Production volume | Consumption | Passed | Worst gap | Day 60 living |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 250,000 | 6.07% | 3.92% | 11.18% | 7.18% | 7/9 | 11.18% | 99.86% |
| Shortage | 250,000 | 8.15% | 6.43% | 12.64% | 7.15% | 7/9 | 12.64% | 70.61% |
| Baseline | 333,334 | 6.26% | 10.89% | 19.03% | 5.13% | 5/9 | 19.03% | 99.86% |
| Shortage | 333,334 | 6.83% | 5.57% | 12.14% | 4.81% | 8/9 | 12.14% | 69.65% |
| Baseline | 500,000 | 6.10% | 7.71% | 15.37% | 5.26% | 5/9 | 15.37% | 99.86% |
| Shortage | 500,000 | 4.96% | 4.37% | 9.02% | 3.57% | 9/9 | 9.02% | 68.73% |

All three settings exceeded the 10% limit in at least one window. At 500,000 rows all nine shortage windows passed, but railway service was the largest contributor to four baseline failures. In seed 42 on days 41–60, the grouped world scheduled 88.51 rail units per initial person against 65.30 in the reference. Of those, 57.15 and 40.22 went unused, respectively. In seed 44 over the same days the direction reversed, with 40.68 units scheduled against 50.78. A constant output multiplier would make one discrepancy worse.

The four failures at 250,000 rows are listed below. The two output columns give units of the leading good per initial person. The contribution is that good’s share of the total absolute volume gap in percentage points.

| Scenario | Seed | Days | Volume gap | Leading good | Grouped output | Reference output | Contribution |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: |
| Baseline | 43 | 21–40 | 10.24% | Wood | 50.5610 | 47.1376 | 3.16 pp |
| Baseline | 44 | 41–60 | 11.18% | Railway | 62.5349 | 50.7796 | 7.08 pp |
| Shortage | 42 | 41–60 | 12.64% | Wood | 39.9776 | 47.2603 | 8.18 pp |
| Shortage | 43 | 41–60 | 12.09% | Wood | 38.7848 | 49.0809 | 11.45 pp |

The shortage also exposed differences in who eats and survives. At 250,000 rows the mean supplementary gap for bread eaten by the poorest fifth was 14.23%. The grouped world finished with 7.54 percentage points more of its starting population alive, including births. These differences matter even when a particular window passes the ten primary checks.

## Earlier variable household sizes at checkpoint format 66

These measurements use the simulation at `b61e50ee`. The separate-person runs are from `6eb97c1b`. The intervening changes affect grouped hardship, regrouping and shared searches. The reference uses none of those paths. All six reference trajectories also matched the trajectories from before the family support change byte for byte.

### One million people over 60 days

**None of the five tested settings stayed below 10% on all ten measures in all 18 windows.** At 250,000 rows with separate orders, the savings CDF gap peaked at 7.38% and the production mix gap at 7.44%. This was the smallest target to pass both distribution measures in both scenarios and the setting with the lowest worst-case error. Production volume exceeded the limit in four windows. Increasing the target to 500,000 rows left six failing windows and a worst gap of 14.55%.

The savings, mix and volume columns give **mean / peak** over nine windows. A window fails when any of the ten gaps reaches 10%. The reference ended at 99.87% of the starting population in the baseline and 62.93% in the shortage. The living column reports the grouped percentage including births.

| Scenario | Target rows | Day 1 rows | Order target | Savings CDF | Production mix | Production volume | Failed windows | Worst gap | Day 60 living |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 10,000 | 15,543 | each | 9.06% / 10.86% | 12.04% / 20.61% | 27.09% / 48.97% | 8/9 | 48.97% | 99.73% |
| Shortage | 10,000 | 15,543 | each | 10.49% / 12.77% | 12.40% / 40.36% | 19.30% / 47.86% | 9/9 | 47.86% | 72.36% |
| Baseline | 100,000 | 100,000 | each | 3.58% / 8.85% | 5.38% / 16.59% | 11.92% / 33.72% | 4/9 | 33.72% | 99.86% |
| Shortage | 100,000 | 100,000 | each | 7.33% / 8.90% | 2.91% / 5.41% | 5.71% / 13.43% | 1/9 | 13.43% | 72.70% |
| Baseline | 250,000 | 250,000 | each | 2.31% / 6.72% | 3.16% / 7.44% | 6.72% / 14.16% | 3/9 | 14.16% | 99.86% |
| Shortage | 250,000 | 250,000 | each | 6.06% / 7.38% | 2.86% / 7.28% | 5.94% / 14.41% | 1/9 | 14.41% | 70.34% |
| Baseline | 500,000 | 500,000 | each | 2.81% / 6.10% | 2.09% / 3.99% | 6.06% / 13.85% | 3/9 | 13.85% | 99.86% |
| Shortage | 500,000 | 500,000 | each | 3.69% / 4.99% | 3.19% / 9.29% | 6.05% / 14.55% | 3/9 | 14.55% | 68.59% |
| Baseline | 100,000 | 100,000 | 40,000 | 3.95% / 8.50% | 4.42% / 10.43% | 9.24% / 29.54% | 3/9 | 29.54% | 99.86% |
| Shortage | 100,000 | 100,000 | 40,000 | 7.09% / 8.36% | 3.21% / 6.61% | 6.81% / 12.82% | 4/9 | 13.30% | 72.78% |

The four failed windows at 250,000 rows all missed on production volume alone. The leading good is the largest contributor to the sum of absolute volume differences.

| Scenario | Seed | Days | Volume gap | Leading good | Contribution |
| --- | ---: | --- | ---: | --- | ---: |
| Baseline | 42 | 21–40 | 12.34% | Railway | 9.79 pp |
| Baseline | 43 | 21–40 | 10.49% | Railway | 3.48 pp |
| Baseline | 44 | 41–60 | 14.16% | Railway | 10.51 pp |
| Shortage | 44 | 41–60 | 14.41% | Wood | 7.90 pp |

At 100,000 rows with separate orders, savings passed all 18 windows. Production volume failed four baseline windows. Rail service accounted for 29.37 percentage points of the 33.72% volume error on days 41–60 of seed 43. The grouped economy produced 180.7438 rail units per initial person against 113.3945 in the reference. In the same period of seed 42 the direction reversed, with 73.8900 against 139.3653. A single multiplier for railway output would move one of those cases further from the reference.

The one failing shortage window at that target was days 21–40 of seed 43. Wood accounted for 11.66 percentage points of the 13.43% volume gap. The shortage also exposed differences outside the ten-component check. Final living population differed by 9.76 percentage points of the starting population. The mean gap in bread consumption in the poorest fifth was 20.68%, and the mean gap in net output valued at opening prices was 16.03%.

For comparison, after adding joint fuel ownership at `168935c5`, the corresponding 100,000-row baseline peaked at 8.71% for savings and 8.15% for production mix. Its peak volume gap was 31.28%. After changing family support at `6eb97c1b` those peaks were 8.51%, 10.50% and 35.81%. The later changes allow larger groups and preserve repeated shortages. The new results include regressions in baseline mix and volume relative to `168935c5`.

### 100,000 people over 20 days

Each cell is the largest of the savings CDF, production mix and production volume gaps over seeds 42, 43 and 44. These runs keep firms and orders separate and use one 20-day window.

| Household target | Baseline | Shortage | Transport | Concentrated |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 6.69% | 15.52% | 14.05% | 81.54% |
| 5,000 | 4.05% | 12.02% | 7.21% | 11.10% |
| 10,000 | 5.36% | 3.95% | 5.69% | 12.50% |
| 25,000 | 4.07% | 5.78% | 9.26% | 8.70% |
| 33,334 | 5.50% | 4.92% | 7.04% | 9.17% |
| 50,000 | 6.01% | 4.88% | 5.83% | 12.24% |

Use the short command under **Reproduce the study** with `--groups 1000,5000,10000,25000,33334,50000` and each experiment. The smallest requested target can result in more allocated rows because the experiment keeps all firms separate.

The targets of 25,000 and 33,334 passed all three distribution checks in all four scenarios. The other four targets failed at least one check. Larger targets sometimes produced larger gaps. In the concentrated scenario the largest gap at 50,000 rows was 12.24%, compared with 8.70% at 25,000.

For those two passing targets, a second set of runs recorded daily trajectories and checked all ten measures. Both targets stayed below 10% in all 12 seed and scenario combinations, with the largest gaps of 9.26% and 9.17% respectively. Each cell gives the worst of the ten gaps over three seeds and the component responsible. The longer study uses a different population and horizon, so these results only establish accuracy for the tested 20 days.

| Household target | Baseline | Shortage | Transport | Concentrated |
| ---: | ---: | ---: | ---: | ---: |
| 25,000 | 4.07% (production volume) | 6.40% (consumption) | 9.26% (production volume) | 8.70% (production volume) |
| 33,334 | 5.50% (production volume) | 8.09% (consumption) | 7.04% (production volume) | 9.17% (production volume) |

To repeat the ten-measure check, use the long study script with 100,000 people, 20 days, the four scenarios and three row settings of `each`, `25000` and `33334`. Use separate firms and orders, omit the shared-order run, and score with `--days 20 --window 20 --metric worst --limit 10`.

## Earlier study at checkpoint format 65

The tables and analysis in this section describe commit `e619b761`. They predate the addition of fuel to the household cohorts.

**No tested compressed setting stayed below 10% on every component in every seed and window.** The smallest row budget that kept both the savings CDF and the production mix below 10% in every window of both scenarios was 500,000 rows, or 2× compression. The peak distribution gap was 7.72%. That setting still failed on production volume in three baseline windows and on consumption in one shortage window.

At 100,000 rows with separate orders, all ten component means stayed below 10% in both scenarios. The stricter check caught seven failing windows out of 18. Among the tested settings, 100,000 rows was the highest compression to pass the component means in both scenarios. None passed the additional supplementary means in both scenarios.

The three error columns below give the **mean / peak** across the nine seed windows. Failed windows and the worst gap include all ten components, so they also reflect errors in outcomes such as consumption. Day 60 living counts include births and are expressed as a percentage of the starting population.

### Baseline

| Target rows | Day 1 rows | Order target | Savings CDF | Production mix | Production volume | Failed windows | Worst gap | Day 60 living |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500,000 | 500,000 | each | 3.21% / 6.73% | 2.80% / 7.72% | 7.69% / 17.39% | 3/9 | 17.39% | 99.82% |
| 250,000 | 250,000 | each | 2.83% / 6.44% | 5.10% / 13.25% | 13.09% / 46.42% | 3/9 | 46.42% | 99.82% |
| 100,000 | 100,000 | each | 4.13% / 10.32% | 3.62% / 6.97% | 9.08% / 17.43% | 4/9 | 17.43% | 99.83% |
| 50,000 | 50,000 | each | 4.01% / 5.96% | 6.29% / 14.82% | 16.24% / 37.96% | 4/9 | 37.96% | 99.82% |
| 10,000 | 15,543 | each | 17.83% / 24.79% | 9.71% / 20.44% | 22.79% / 51.47% | 8/9 | 51.47% | 99.76% |
| 1,000 | 14,980 | each | 18.33% / 26.44% | 8.50% / 14.70% | 18.58% / 39.86% | 8/9 | 39.86% | 99.76% |
| 100 | 14,924 | each | 16.63% / 23.15% | 10.79% / 24.32% | 26.92% / 66.10% | 8/9 | 66.10% | 99.76% |
| 100,000 | 100,000 | 40,000 | 3.73% / 8.36% | 4.79% / 11.99% | 11.70% / 26.11% | 5/9 | 26.11% | 99.83% |

### Shortage

| Target rows | Day 1 rows | Order target | Savings CDF | Production mix | Production volume | Failed windows | Worst gap | Day 60 living |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500,000 | 500,000 | each | 3.88% / 5.16% | 2.58% / 6.91% | 5.23% / 9.33% | 1/9 | 14.19% | 68.85% |
| 250,000 | 250,000 | each | 6.28% / 7.82% | 3.38% / 8.03% | 7.24% / 15.34% | 2/9 | 15.34% | 70.04% |
| 100,000 | 100,000 | each | 7.67% / 9.95% | 3.16% / 6.62% | 6.74% / 13.70% | 3/9 | 13.70% | 72.86% |
| 50,000 | 50,000 | each | 7.58% / 9.75% | 4.56% / 9.23% | 9.93% / 20.99% | 4/9 | 20.99% | 73.25% |
| 10,000 | 15,543 | each | 11.71% / 20.33% | 11.91% / 32.96% | 18.62% / 44.79% | 9/9 | 44.79% | 72.60% |
| 1,000 | 14,980 | each | 11.24% / 16.85% | 11.91% / 33.95% | 19.96% / 45.50% | 8/9 | 45.50% | 72.10% |
| 100 | 14,924 | each | 10.22% / 14.60% | 11.64% / 31.31% | 20.01% / 43.34% | 7/9 | 43.34% | 71.93% |
| 100,000 | 100,000 | 40,000 | 7.58% / 8.90% | 3.07% / 4.82% | 6.31% / 11.70% | 3/9 | 12.65% | 72.14% |

### Where tenfold compression loses accuracy

With 100,000 household rows and separate firms and orders, all ten component means passed in both scenarios. The baseline missed the limit in four windows on production volume, one of which also missed on savings. In the shortage, two windows missed on homelessness and two on production volume, with one window in common. The largest errors came on days 41–60, in baseline seed 44 and shortage seed 43. Railway capacity accounted for 5.73 percentage points of the baseline volume error. Wood accounted for 4.48 points in the shortage.

The errors grew over time. Across the three seeds, baseline production volume error averaged 3.29% on days 1–20, 9.30% on days 21–40 and 14.64% on days 41–60. In the shortage the savings CDF gap rose from 6.12% to 7.72% and then 9.16%.

The separate-person baseline ended at 99.87% of its initial population. In the shortage, 62.93% remained in the reference and 72.86% in the grouped world. This difference of 9.93 percentage points is about 15.8% of the reference headcount. The supplementary measures reveal further errors.

| Supplementary mean gap, separate firms and orders | Baseline | Shortage |
| --- | ---: | ---: |
| Unemployment rate | 1.11 pp | 0.49 pp |
| Famine deaths per 100 initial people | 0.00 | 3.32 |
| Posted wage in bread | 1.91% | 2.11% |
| Net output at opening prices | 15.00% | 20.90% |
| Closing population relative to reference, averaged over windows | 0.03% | 7.39% |
| Expected income CDF | 3.80 pp | 7.34 pp |
| Scheduled arrivals per 100 initial people | 0.11 | 0.00 |
| Top decile revenue share | 0.53 pp | 1.59 pp |
| Bread per person by savings fifth, poorest first | 0.06%, 2.61%, 1.74%, 0.88%, 2.46% | 20.81%, 6.94%, 8.46%, 10.14%, 6.45% |

The geographic merge rule has a tradeoff. With separate orders the baseline mean production volume gap fell from 14.31% to 9.08% after adding district ordering and relocation costs. With 40,000 order groups it rose from 7.75% to 11.70% on the same seeds. The earlier, nongeographic version also failed the strict check.

### Interpreting the results

For context, pairing *different* separate-person seeds cyclically (42 with 43, 43 with 44, 44 with 42) gives mean production volume gaps of 10.90% in the baseline and 10.61% in the shortage. Five of nine baseline windows and seven of nine shortage windows then exceed the limit on at least one component. This measures variation between seeds. The tables above use the original same-seed errors in full. With three seeds, the ranking of close settings is uncertain.

The measured scenarios exercise baseline growth and a shortage caused by removing the starting household buffer. They do not establish accuracy during a recession, a longer industrial transition or a billion-person simulation. The results also depend on firm and order resolution.

## What a household row preserves

The GPU stores up to eight weighted cohorts per household row. The first contains people with no savings. Every cohort records cash, workers, expected income, bread, coal, wood, meals served, heat received, rent arrears and hunger and cold histories together. Checkpoint format 66 uses 221 32-bit words per grouped household for this table. Format 65 lacks the fuel and heat columns and cannot be loaded. Extra cohorts are combined by the smallest weighted squared difference between neighboring cohorts in savings order. The distance uses log per-person amounts together with employed, hungry and cold shares. Cash and quantities settle as integers.

Crews pay workers in the corresponding cohorts. Food planning apportions the opening income forecast according to the earnings of each cohort. When there is no earnings history, the weights are the number of people. Each additional loaf has a savings threshold after allowing for wages. A household needs both a food reserve and spare cash to budget for nonessential purchases.

For clothing and other durables, the [savings calculation](../crates/world/src/purses/savings.rs) apportions the bread target across cohorts and includes goods in transit. Within a cohort meeting its target, the buyer must be able to keep the per-person savings goal after paying for one unit. The goal includes food and rent. Only those buyers contribute spare cash. Each eligible band can buy as many whole units per buyer as its mean spare cash allows. Checkout repeats the test with the remaining balances and the average unit price of the delivery. It shares the first units by eligible headcount, then any extras by remaining purchasing power. When a charge changes a buyer's savings rank, food, employment and hardship records move with that buyer.

The model estimates holdings within each band. Shared searches still settle pooled bills. When several shops charge different prices, checkout uses the integer part of the mean price and reconciles the remaining ticks against the pooled bill. A funded order can also exceed current eligibility after another delivery. These cases can redistribute some of the cost.

For a savings band of $n$ identical shoppers, each with $c$ ticks, the maximum bill at price $p$ is $np\lfloor c/p\rfloor$. At 339 ticks per person and 340 per loaf, the entire band keeps its money. The GPU used to round some balances up to the next unit and cap the bill at the cash held, which could charge for a fraction of a loaf. When only some shoppers participate, the wallet samples the number in each band from the people still available, bounded by the remaining places. It drops empty bands and skips a final adjustment when the bill already balances.

Cohorts short of bread or fuel contribute to the purchase budget. Coal supplies two units of heat and wood supplies one. A home that needs just one unit and has no wood burns a whole unit of coal. People who get an extra unit in a partial delivery keep both the goods and the cost of buying them. Hunger and cold use the meals and heat served. A household with no bread left may have eaten every meal. Poorest, wealthiest, jobless and representative departures move their share of the joint holdings. Other goods still move proportionally, and some cash changes rematch cohorts by rank. The zero-cash cohort and the eight-cohort cap can still mask differences between people.

When a shortage affects part of a cohort for two days, the model estimates how many people experience it twice. It retains fractional overlap until a seeded draw rounds it to a feasible whole number of people. This matters for small cohorts. When one of two people goes hungry each day, rounding down previously forced the two people to alternate. With the existing persistence factor of 7/4 the same person now goes hungry twice with probability 7/8. Hunger and cold have separate draws for each day, household identity and cohort.

Mortality risk depends on squared exposure. The GPU keeps total exposure $D$ in thousandths of a day and the sum of squared durations in units of 256. When each of $n$ people experiences an additional $r$ thousandths of a day, the increase in the stored sum is $\lfloor r(2D+nr)/256\rfloor$. Applying the scale after multiplication avoids shortening a full day to 992 thousandths. Severity is the exact duration for one affected person. For several people the estimated root mean square cannot fall below the mean. When removing deaths, the GPU divides the stored sum before restoring its scale and accounts for the remainder separately, so large groups keep their exposure history.

For a shortage of $u$ units among $n$ people who need $q$ units, the affected count is $\min(u,n)$. If anyone is affected, the deficit per affected person is $\min(1,\max(u,n)/q)$. Cancelling the affected count before multiplying avoids overflow. The GPU also scales mortality risks using the integer ratio operation and assigns demographic shares by rounding the remainder of a single division. For example, if 600 million of a billion people survive and half the population belongs to a subgroup, the subgroup retains 300 million people. GPU tests exercise these operations through the maximum 32-bit population count.

For family support in the industrial economy, each cohort budgets for 90 days of food and rent, allowing for available bread, flour that can be baked, forecast earnings and savings. The model excludes cohorts with rent arrears and discounts members suffering hunger or cold. The number supported cannot exceed the housing available to tenants. The calculation previously sampled eleven assumed income levels independently of savings.

The GPU sorts shopping requests by town, bread purchasing power and food reserves. It groups job seekers by contract status, available time and expected earnings. Assignments are reused within rounds. Migration shares a daily vacancy index and tests travel affordability. Union decisions use the existing workplace and chapter model. There is no separate party affiliation model or persistent cross-day cache of decision groups.

Grouped demographic events, business interest and selected labor and migration decisions use binomial draws. Grouping retains common exposures such as prices and shortages. Event streams use the simulation seed, day and event purpose, with stable identities in the grouped demographic draws. Individual outcomes can change after a split or merge.

Local workplace links survive compression when the contracts fit. Daily transfers combine jobs only when employer, union standing and remaining term agree. Both households refresh their main job, its term and union standing from the largest surviving crew. A district with an overflowing household can still redistribute jobs among its households. Daily regrouping alternates merge and split days. Candidate matching, ranking and use of freed rows for ordinary transfers and owners happen on the GPU. Registry updates still include host work. Configurations with finance or payroll that disable daily regrouping retain the registry path for household formation.

## How the GPU ranks a merge or split

At generation and when compressing a saved world, households with less than one shopping cycle of bread and too little cash to restock get a finer grouping key. A cycle is the daily requirement times the coverage period. The estimated bill is the price of enough loaves to bring the reserve to two cycles. The generator uses the opening price. A saved household uses its remembered price. Constrained buyers use their source identity in place of the fine savings band. This gives them more opportunities to search independently where the row budget allows. The ordinary compatibility checks and the total row budget still apply.

The [GPU loss function](../crates/enterprise/src/habits.rs) projects five situations. It looks at today, day 7 and day 28 under current conditions, then day 7 with bread prices up 50% or wages down 25%. For each situation $s$ and behavior $k$, let $f_{sk}(X)$ be the projected response of group $X$ and $M$ the proposed merged state. Write $b_X$ for days of food the group can buy with its current cash and $n_X$ for its population.

$$
d_X = n_X (1 + b_X / 100) [f_{sk}(X) - f_{sk}(M)]
$$

$$
L(A,B) = \frac{3}{5} \sum_{s,k} w_k \left( |d_A + d_B| + |d_A| + |d_B| \right)
+ \frac{e_A e_B + h_A h_B}{\max(1,n_A+n_B)}
$$

Inside the sum, the first term measures the change in the aggregate response. The other two preserve differences that cancel in the aggregate. The factor $3/5$ keeps the average contribution on the scale of the previous three projections. Cash exhaustion, hunger, cold and survival carry weight 4. Poverty carries weight 3. Joblessness, homelessness and migration pressure carry weight 2. The remaining savings thresholds carry weight 1.

The final term estimates the cost of losing independent searches for bread and fuel. For group $X$, $e_X = \min(\text{hungry}_X,\max(0,n_X-\text{loaves}_X))$. Two identical groups of eight hungry people with no bread would have zero projected difference. Sharing a food search adds four to their merge cost. With four loaves in each group the cost falls to one. With eight loaves each it falls to zero.

For heat, let $H_X$ be the group's daily heating need and $F_X$ the heat available from its fuel. Then $h_X = \min(\text{cold}_X,n_X\max(0,H_X-F_X)/\max(1,H_X))$. If all eight people in each group are also cold, the fuel term adds four when neither has fuel, one when both can cover half a day, and zero when either can cover the full day. The same terms reward splitting exposed households.

For cold risk the projection compares the heat available from coal and wood to heating demand through the projected day, including today. The fraction of heat missing is multiplied by the projected poverty score and by one plus the fraction already affected by cold. A split uses the fuel holdings and cold exposure of the departing cohorts.

The [town map](../crates/world/src/towns.rs) starts from the locations used by the population generator. Each run contributes the number of people it represents before grouping. With separate firms and fully enumerated households, changing the household row budget leaves the opening towns identical. At larger scales the generator can use weighted samples of locations. Every firm row contributes one site. During a scheduled resurvey after moves, the host reads the living population column from the GPU and uses current positions. Empty rows contribute zero. Checkpoints retain the most recent survey.

[Regrouping](../crates/enterprise/src/regrouping.rs) sorts compatible households by market town and then by a rotating economic score. The sort key uses 12 bits for this combined value, so nearby ranks can tie and pairs can cross town boundaries. Up to 20 more bits identify candidate families. The GPU checks the full compatibility rules even when two families hash to the same value. It adds a production penalty and a relocation cost of $\min(n_A,n_B)$ times the distance between homes divided by the shipment speed. Union membership adds to the benefit of a split. The split calculation previews which cohorts would depart. These projections help allocate rows. The benchmark below compares realized outcomes against a reference world independently of the projections.

### Production effects in a proposed merge

For a farm that changes market towns, the GPU adds $s + \max(0,g-r)$ to the merge cost, where $s$ is the day’s grain sales, $g$ is grain still on hand and $r$ is the household’s grain reserve. It uses the household that would move, choosing the second household in a tie. This term is zero for households without land and for moves within the same town. The [grain delivery comparison](#grain-deliveries-and-the-locations-of-household-farms) measures how these choices affect the supply reaching mills.

The GPU estimates the cost of sharing a search by comparing the two groups’ rates with the combined rate. For any quantity $x$, define

$$
D(x) = \sum_{X\in\{A,B\}} n_X(1+b_X/100)
\left|\frac{x_X}{n_X}-\frac{x_A+x_B}{n_A+n_B}\right|.
$$

For purchases the additional cost is $\sum_g s_g D(q_g)$. The [regrouping code](../crates/enterprise/src/regrouping.rs) estimates daily bread and wood orders from the restocking rules and affordable units. Wood demand allows for heat already available from coal. Ordinary clothing uses the replacement budget for missing items. Luxury clothing uses the durable spending allowance. Both deduct stock on hand and in transit and apply the food and cash tests above. The calculation uses the remembered bread price and opening prices for other goods. It estimates demand before a store search, so a household may still encounter a different price or an empty shelf. Each recipe contributes one stage to $s_g$, plus the stages of each input. For example, ordinary clothes have six stages across clothes, cloth, cotton, dye, linen and flax. Luxury clothes also require another use of dye.

Employment contributes $\sum_j D(x_j)$, with separate categories $j$ for producing and selling each good. For each contract, $x_j$ includes the worker count times $16 + \ln(1+v) + c(1+t)$. Here $c$ counts recipes that use the good directly, including railway construction for coal, steel and locomotives. For producers $v$ is batch output per worker. For merchants it is the greater of sales and foreign orders per staffed shift. For railways it is freight carried per staffed shift. Unused capacity contributes nothing. The logarithm tempers differences in physical units across industries.

For an operating industrial producer, $t$ is the number of trial batches divided by the number of firms represented. The score gives each downstream use up to one extra point per worker as $t$ rises from zero to one. The calculation counts both finished stock and pipeline output. If two mills each make eight units per batch, holding zero units gives $t=1$, one through eight units gives $t=1/2$, and nine or more gives $t=0$. The extra weight is zero for merchants, farms, railways, housing and inactive firms. This estimates potential downstream exposure. A buyer may still miss the supplier, and the producer may lack workers or materials for the batch.

The larger household hosts the smaller one. The GPU evaluates each contract’s shift and round trip from both the original and proposed home, using the same fatigue blend as the transfer. The job must be within hiring range and the round trip plus the shift must fit the worker’s available minutes. Each worker who passes both tests before the merge and fails either afterward adds the contract weight once more. The production terms apply to merge candidates. Splits still use the existing cohort preview and union calculation. The score changes which households share decisions. The production rules, matching budgets and independent accuracy checks stay the same.

## How to score a run

The [scorer](compression_error.rs) reads daily GPU observations. The default comparison pairs trajectories in argument order and requires equal initial population in each pair. It checks that the daily series is complete, cumulative flows never decrease, and population and histogram counts reconcile. Use the same scenario, seed and number of days for each pair. In a pooled comparison, each grouped run is measured against the mean of the reference runs. A pooled result also reflects differences between seeds.

For each seed and window the scorer computes the following ten gaps. The table reports percentages. A difference of 0.01 in a population share is one percentage point.

| Measure | Gap |
| --- | --- |
| Employment, homelessness, food shortfall, union membership | Four absolute differences in daily average counts or missing units per initial person. |
| Births and deaths | Sum of the absolute differences in births and deaths by each of five causes per initial person over the window. |
| Savings CDF | Largest difference in cumulative population share over the 64 logarithmic cash bins. Each living person contributes once per day, using their cohort's per-person savings. |
| Consumption, production volume, inventories | Three sums of absolute differences over 23 goods, each divided by the corresponding total reference volume. Flows are increments during the window and inventories are daily averages. All amounts are per initial person. |
| Production mix | Total variation between the shares of physical output accounted for by each good. |

For output vectors $p$ and $q$ with grouped and reference totals $P$ and $Q$, the two production measures are

$$
V = \frac{\sum_i |p_i-q_i|}{Q}, \qquad
M = \frac{1}{2}\sum_i \left|\frac{p_i}{P}-\frac{q_i}{Q}\right|.
$$

If the reference total is zero, a matching zero total scores zero and any positive total scores one. The mix gap is also one if only the grouped output is zero. A proportional increase in every good leaves the mix unchanged and raises the volume gap. Physical volumes include railway service as recorded at the end of each day. The current simulation records carried freight. Earlier versions recorded scheduled service. The scorer identifies the three largest mean contributions to the volume gap. For every failed window it lists the components that met or exceeded the limit, the largest signed savings CDF difference in percentage points (grouped minus reference) and the leading good by absolute volume difference. The output for that good is given per initial person, grouped first.

Let $d_{stk}$ be gap $k$ for seed $s$ and window $t$. The default check requires $100\max_{s,t,k} d_{stk} < 10$. A window fails once even if several components cross the limit. The decision mean averages the first nine components, giving production volume one vote. The mix gap is checked separately. Every mean takes absolute gaps before averaging, so opposite errors in two runs cannot cancel.

| `--metric` | Quantity tested against the strict limit |
| --- | --- |
| `worst` | Every primary component in every seed and window. This is the default. |
| `all-windows` | All ten primary and 13 supplementary measures in every seed and window. Requires complete observations. |
| `components` | Every component mean across seeds and windows. |
| `distributions` | Mean savings CDF and mean production mix gaps. |
| `distribution-windows` | Savings CDF and production mix in every seed and window. Use `worst` to cover production volume too. |
| `all` | Every component mean and every supplementary mean. Requires trajectories with all the extra observations. |
| `windows` | Decision mean in each window, averaged over seeds. |
| `decisions` | Overall decision mean. |
| `legacy` | Historical 33-measure mean of absolute natural log ratios clipped at 2. Zero references contribute zero. |
| `both` | Overall decision mean and historical mean. |

Supplementary measures include the unemployment rate, famine deaths per 100 initial people, posted wages in loaves of bread, net output valued at reference opening prices, relative closing population error, expected income CDF, arrivals due the next day per 100 initial people, the top revenue decile's share of sales and bread consumption per person in each savings fifth. Net output uses production less recorded inputs. It is a proxy for GDP. Arrivals measure scheduled moves. Firms are weighted by open establishments. The income histogram uses the scaled earnings forecast. The quintiles use meals eaten by surviving cohorts, with proportional interpolation when a bin overlaps a boundary. Transfers and deaths can make these totals differ from all meals served during the day.

## Reproduce the study

Run in Bash from the repository root with the DuckDB CLI on your PATH. Each call to `compare_households` runs one separate-person reference per seed, reuses it for every requested row budget and scores each setting independently. The function returns a failure status if any setting reaches or exceeds 10% under either check. The full sweep includes known failures.

```bash
cargo build --locked --profile quick --bin bad_econ --example compression_error --example crew_storage
export BAD_ECON_DATABASE=target/compression/study-$$.duckdb
compare_households() (
  people=$1
  days=$2
  scenario=$3
  shift 3
  prefix="$people-$days-$scenario-${seeds[0]}"
  for groups in each "$@"; do
    for seed in "${seeds[@]}"; do
      name="$prefix-$groups-$seed"
      target/quick/bad_econ run --people "$people" --days "$days" --seed "$seed" \
        --experiment "$scenario" --groups "$groups" --firm-groups each --order-groups each \
        --trajectory --label "$name" > /dev/null || exit 1
    done
  done
  run_ids() {
    duckdb -readonly -list -noheader "$BAD_ECON_DATABASE" -c \
      "SELECT max(run_id) FROM runs WHERE kind='run' AND starts_with(label, '$prefix-$1-') GROUP BY label ORDER BY label"
  }
  result_code=0
  for groups in "$@"; do
    for metric in worst all-windows; do
      target/quick/examples/compression_error --comparison paired --days "$days" --window 20 \
        --metric "$metric" --limit 10 --reference $(run_ids each) \
        --grouped $(run_ids "$groups") || result_code=1
    done
  done
  exit "$result_code"
)
result_code=0
compare_short_runs() {
  for scenario in baseline transport concentrated; do
    compare_households 100000 20 "$scenario" 33334 40000 45000 50000 || result_code=1
  done
  compare_households 100000 20 shortage 10000 33334 40000 45000 50000 || result_code=1
}
seeds=(42 43 44)
compare_short_runs
seeds=(46)
compare_short_runs
seeds=(42 43 44 45)
for scenario in baseline shortage; do
  compare_households 1000000 60 "$scenario" 400000 500000 || result_code=1
done
seeds=(43 44)
compare_households 1000000 60 baseline 666667 750000 || result_code=1
test "$result_code" -eq 0
```

The short runs use 100,000 people and the long runs use one million. For earlier studies, use the row targets and revision listed in each section. To reproduce only the focused comparison, use the same function with the following settings in a fresh output directory.

```bash
seeds=(43 44)
compare_households 1000000 60 baseline 500000
seeds=(43)
compare_households 1000000 60 shortage 400000
seeds=(45)
compare_households 1000000 60 shortage 500000
seeds=(44)
compare_households 100000 20 transport 50000
compare_households 100000 20 shortage 50000
seeds=(42)
compare_households 1000000 60 baseline 500000
compare_households 1000000 60 shortage 500000
```

To repeat the joint order and population comparison, use `--groups 100000 --order-groups 40000` in the grouped runs, save under a distinct prefix and compare with the same separate-person references.

For a shorter check, `cargo parity` measures the final averaging period for each seed and saves the report even if a limit fails. Each seed reports the final number of allocated rows, including vacancies. The distribution limit covers savings and the two production measures. The consumption limit covers consumption volume and bread per person in each savings fifth, ordered from poorest to richest. The command prints the smallest target passing the distribution limit only. It fails if any requested target reaches or exceeds either specified limit. At `a0633669`, the shortage command below passed both limits at 50,000 rows. At 40,000 rows it passed the distribution check but failed the consumption check in seed 43 at 11.24%. Use the trajectory scorer for all 23 measures over multiple windows.

```sh
cargo parity --people 100000 --groups 40000,50000 --order-groups each --experiment shortage \
  --first-seed 42 --seeds 3 --days 20 --averaged 20 --traced 0 \
  --distribution-limit 10 --consumption-limit 10 --label parity
```

### Earlier short study at checkpoint format 65

The numbers below are the maximum of the three distribution checks over all three seeds for 100,000 people over 20 days. Use the previous command with each experiment and `--groups 10000,20000,25000,33334,40000,50000`, using a separate label for each scenario. These checks cover one window and three measures. They cannot certify the longer runs.

| Household rows | Baseline | Shortage | Transport | Concentrated |
| ---: | ---: | ---: | ---: | ---: |
| 10,000 | 6.26% | 12.76% | 8.27% | 11.90% |
| 20,000 | 6.35% | 12.98% | 9.40% | 15.74% |
| 25,000 | 7.43% | 5.86% | 12.72% | 9.70% |
| 33,334 | 6.41% | 5.29% | 9.91% | 12.09% |
| 40,000 | 5.91% | 5.14% | 11.23% | 10.47% |
| 50,000 | 4.75% | 4.45% | 7.20% | 10.49% |

None of the six row budgets passed all four scenarios at the strict 10% limit. For 10,000 rows, seed 44 in the shortage had 2.50% savings error and 5.93% production mix error but a 12.76% volume error. Judging only the mix would have missed the output change.

## Capacity and storage

```sh
target/quick/bad_econ benchmark --sizes 1000000000 --groups 2000000 \
  --firm-groups 100000 --order-groups 100000 --warmup 1 --days 3 \
  --seed 42 --label billion
target/quick/examples/crew_storage --people 1000000 --groups 100000 --days 10
```

With the variable household sizes at `b61e50ee`, the benchmark completed one warmup day and three measured days with **1,000,000,000 people in 2,000,000 household rows**, 100,000 firm rows and an order target of 100,000. The three elapsed times were 10,880, 8,995 and 9,696 ms per simulated day. Peak reported reservation was 30,675,361,664 bytes (30.68 GB). Other studies shared the GPU. These timings exclude initialization, warmup and the final state download.

At `e619b761` the GPU completed one warmup day and three measured days with **1,000,000,000 people in 2,000,000 household rows**, 100,000 firm rows and an order target of 100,000. Measured times were 6,042, 7,599 and 9,342 ms per simulated day. The peak reported reservation was 29,836,196,224 bytes (29.84 GB). These are elapsed simulation times while other GPU studies were active. They exclude initial generation and warmup.

The billion-person run tests capacity. It has no separate-person reference at that size. The crew example uses the usual firm and order targets for the chosen number of household rows. It verifies each occupied employment record after counting, scanning and packing on the GPU. It excludes transfers and compilation from the packing time. The earlier measurements below used fixed seats at runtime.

At `e619b761` with 100,000 household rows and one million people, the [employment packing example](crew_storage.rs) verified 48,651 occupied links after ten days. No household filled all 24 seats. The fixed employment records required 76,800,000 bytes. Compressed sparse row storage with offsets required 1,956,836 bytes, or 5,156,836 bytes with one spare link per row. The full dense crew table including other relationships and scratch columns was 183,658,752 bytes. Counting, scanning and packing averaged 5.494 ms per pass over twenty repetitions while other GPU studies were active. The timing excludes insertion and lookup during actual settlement.
