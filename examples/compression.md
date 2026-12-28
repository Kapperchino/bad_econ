# GPU population compression study

The study starts with one million people. Each run lasts 60 days on an Apple M5 Pro using Metal. The grouped world and separate-person reference use the same seed and scenario. Each scenario covers seeds 42, 43 and 44. Each seed contributes three non-overlapping 20-day windows.

Firms and orders stay separate in the main study. The additional 40,000-order setting measures the combined effect of population and order compression against the same separate-person reference. The row count is the mean number of allocated household rows on day 1, including vacancies. A small target can be exceeded because owners need separate records and the generator reserves room for ordinary households.

## What a row target means

A target of 100,000 rows for a million people gives an average of ten people per allocated row when the target is met. The distribution of occupied row sizes can be very uneven. Vacancies contain nobody, and a single row may represent thousands of people. The eight cohorts within a row bound the number of joint economic profiles. Each profile carries a member count.

Earlier daily matching rejected a merged population above four times the rounded-up initial mean. The matcher now checks that the sum fits in a 32-bit unsigned integer, applies compatibility checks and ranks eligible merges by behavioral loss. The larger group hosts the smaller one. The number of available rows still limits splits, and relationships must fit in the available seats. The GPU also used to cut a shopping or employment group every four times the average number of rows per search. It now chooses the finest common grouping key that fits the search budget and keeps matching keys together. Town boundaries remain mandatory.

The [crew storage example](crew_storage.rs) reports the minimum, median, 95th percentile, 99th percentile and maximum number of living members per occupied household. It counts vacant rows separately. These figures describe actual sizes after the requested number of simulated days.

The following Metal runs used seed 42 and ten days at `b61e50ee`. Each used the example’s defaults of one firm row per 24 targeted households, at least 1,000 firm rows and a target of 40,000 shopping and employment groups. They verify storage and settlement at different scales. They have no separate-person reference for estimating accuracy.

| Starting population | Row target | Occupied | Vacant | Minimum | Median | 95th | 99th | Maximum | Crew records verified |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000,000 | 1,000 | 975 | 8 | 1 | 318 | 3,680 | 9,038 | 27,250 | 2,254 |
| 100,000,000 | 10,000 | 9,691 | 309 | 1 | 2,867 | 42,585 | 131,519 | 412,684 | 11,472 |
| 1,000,000,000 | 100,000 | 96,879 | 3,121 | 1 | 5,326 | 34,303 | 82,745 | 778,463 | 104,452 |

The largest run ended with 999,922,258 living people. No household filled all 24 employment seats. Packing the employment records with offsets required 3,742,468 bytes against 76,800,000 bytes for the fixed employment records. Adding one overflow slot per allocated household raised the packed total to 6,942,468 bytes. Runtime settlement still uses the fixed records.

```sh
target/quick/examples/crew_storage --people 1000000 --groups 1000 --days 10
target/quick/examples/crew_storage --people 100000000 --groups 10000 --days 10
target/quick/examples/crew_storage --people 1000000000 --groups 100000 --days 10
```

## Variable household sizes at checkpoint format 66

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

Cohorts short of bread or fuel contribute to the purchase budget. Coal supplies two units of heat and wood supplies one. A home that needs just one unit and has no wood burns a whole unit of coal. People who get an extra unit in a partial delivery keep both the goods and the cost of buying them. Hunger and cold use the meals and heat served. A household with no bread left may have eaten every meal. Poorest, wealthiest, jobless and representative departures move their share of the joint holdings. Other goods still move proportionally, and some cash changes rematch cohorts by rank. The zero-cash cohort and the eight-cohort cap can still mask differences between people.

When a shortage affects part of a cohort for two days, the model estimates how many people experience it twice. It retains fractional overlap until a seeded draw rounds it to a feasible whole number of people. This matters for small cohorts. When one of two people goes hungry each day, rounding down previously forced the two people to alternate. With the existing persistence factor of 7/4 the same person now goes hungry twice with probability 7/8. Hunger and cold have separate draws for each day, household identity and cohort.

For family support in the industrial economy, each cohort budgets for 90 days of food and rent, allowing for available bread, flour that can be baked, forecast earnings and savings. The model excludes cohorts with rent arrears and discounts members suffering hunger or cold. The number supported cannot exceed the housing available to tenants. The calculation previously sampled eleven assumed income levels independently of savings.

The GPU sorts shopping requests by town, bread purchasing power and food reserves. It groups job seekers by contract status, available time and expected earnings. Assignments are reused within rounds. Migration shares a daily vacancy index and tests travel affordability. Union decisions use the existing workplace and chapter model. There is no separate party affiliation model or persistent cross-day cache of decision groups.

Grouped demographic events, business interest and selected labor and migration decisions use binomial draws. Grouping retains common exposures such as prices and shortages. Event streams use the simulation seed, day and event purpose, with stable identities in the grouped demographic draws. Individual outcomes can change after a split or merge.

Local workplace links survive compression when the contracts fit. A district with an overflowing household can still redistribute jobs among its households. Daily regrouping alternates merge and split days. Candidate matching, ranking and use of freed rows for ordinary transfers and owners happen on the GPU. Registry updates still include host work. Configurations with finance or payroll that disable daily regrouping retain the registry path for household formation.

## How the GPU ranks a merge or split

The [GPU loss function](../crates/enterprise/src/habits.rs) projects five situations. It looks at today, day 7 and day 28 under current conditions, then day 7 with bread prices up 50% or wages down 25%. For each situation $s$ and behavior $k$, let $f_{sk}(X)$ be the projected response of group $X$ and $M$ the proposed merged state. Write $b_X$ for days of food the group can buy with its current cash and $n_X$ for its population.

$$
d_X = n_X (1 + b_X / 100) [f_{sk}(X) - f_{sk}(M)]
$$

$$
L(A,B) = \frac{3}{5} \sum_{s,k} w_k \left( |d_A + d_B| + |d_A| + |d_B| \right)
$$

The first term measures the change in the aggregate response. The last two preserve differences that cancel in the aggregate. The factor $3/5$ keeps the average contribution on the scale of the previous three projections. Cash exhaustion, hunger, cold and survival carry weight 4. Poverty carries weight 3. Joblessness, homelessness and migration pressure carry weight 2. The remaining savings thresholds carry weight 1.

For cold risk the projection compares the heat available from coal and wood to heating demand through the projected day, including today. The fraction of heat missing is multiplied by the projected poverty score and by one plus the fraction already affected by cold. A split uses the fuel holdings and cold exposure of the departing cohorts.

[Regrouping](../crates/enterprise/src/regrouping.rs) prefers pairs in the same district. It adds a penalty for changing the mix of occupations and a relocation cost of $\min(n_A,n_B)$ times the distance between homes divided by the shipment speed. Union membership adds to the benefit of a split. The split calculation previews which cohorts would depart. These projections help allocate rows. The benchmark below compares realized outcomes against a reference world independently of the projections.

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

If the reference total is zero, a matching zero total scores zero and any positive total scores one. The mix gap is also one if only the grouped output is zero. A proportional increase in every good leaves the mix unchanged and raises the volume gap. Physical volumes include railway service capacity. The scorer identifies the three largest mean contributions to the volume gap. For every failed window it lists the components that met or exceeded the limit, the largest signed savings CDF difference in percentage points (grouped minus reference) and the leading good by absolute volume difference. The output for that good is given per initial person, grouped first.

Let $d_{stk}$ be gap $k$ for seed $s$ and window $t$. The default check requires $100\max_{s,t,k} d_{stk} < 10$. A window fails once even if several components cross the limit. The decision mean averages the first nine components, giving production volume one vote. The mix gap is checked separately. Every mean takes absolute gaps before averaging, so opposite errors in two runs cannot cancel.

| `--metric` | Quantity tested against the strict limit |
| --- | --- |
| `worst` | Every component in every seed and window. This is the default. |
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

Run from the repository root. The script runs the current long study and exits with a failing status if any setting reaches or exceeds the threshold. The historical study also used the 50,000, 1,000 and 100 row targets. Use a clean output directory to keep earlier trajectories out of the comparison.

```sh
cargo build --locked --profile quick --bin bad_econ --example compression_error --example crew_storage
out=target/compression
mkdir -p "$out"
for scenario in baseline shortage; do
  for groups in each 500000 250000 100000 10000; do
    for seed in 42 43 44; do
      name="$out/$scenario-$groups-each-$seed"
      target/quick/bad_econ run --people 1000000 --days 60 --seed "$seed" \
        --experiment "$scenario" --groups "$groups" --firm-groups each --order-groups each \
        --trajectory "$name.jsonl" --output "$name.json" || exit 1
    done
  done
  for seed in 42 43 44; do
    name="$out/$scenario-100000-40000-$seed"
    target/quick/bad_econ run --people 1000000 --days 60 --seed "$seed" \
      --experiment "$scenario" --groups 100000 --firm-groups each --order-groups 40000 \
      --trajectory "$name.jsonl" --output "$name.json" || exit 1
  done
done
result_code=0
for scenario in baseline shortage; do
  for setting in 500000-each 250000-each 100000-each 10000-each 100000-40000; do
    target/quick/examples/compression_error --comparison paired --days 60 --window 20 \
      --metric worst --limit 10 --reference "$out/$scenario-each-each-"*.jsonl \
      --grouped "$out/$scenario-$setting-"*.jsonl || result_code=1
  done
done
test "$result_code" -eq 0
```

For a shorter check using the same distribution formulas, `cargo parity` checks the final averaging period for each seed and saves the report even if the limit fails. Each seed reports the final number of allocated rows, including vacancies. The command prints the smallest tested household target below the limit for all three measures on every seed. It fails when any requested target reaches or exceeds the limit. The command below runs a smaller population. The trajectory scorer covers the full set of windows and measures.

```sh
cargo parity --people 100000 --groups 10000 --order-groups each \
  --first-seed 42 --seeds 3 --days 20 --averaged 20 --traced 0 \
  --distribution-limit 10 --output target/compression/parity.json
```

### Earlier short study at checkpoint format 65

The numbers below are the maximum of the three distribution checks over all three seeds for 100,000 people over 20 days. Use the previous command with each experiment and `--groups 10000,20000,25000,33334,40000,50000`, saving a separate output file for each scenario. These checks cover one window and three measures. They cannot certify the longer runs.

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
  --seed 42 --output target/compression/billion.json
target/quick/examples/crew_storage --people 1000000 --groups 100000 --days 10
```

With the variable household sizes at `b61e50ee`, the benchmark completed one warmup day and three measured days with **1,000,000,000 people in 2,000,000 household rows**, 100,000 firm rows and an order target of 100,000. The three elapsed times were 10,880, 8,995 and 9,696 ms per simulated day. Peak reported reservation was 30,675,361,664 bytes (30.68 GB). Other studies shared the GPU. These timings exclude initialization, warmup and the final state download.

At `e619b761` the GPU completed one warmup day and three measured days with **1,000,000,000 people in 2,000,000 household rows**, 100,000 firm rows and an order target of 100,000. Measured times were 6,042, 7,599 and 9,342 ms per simulated day. The peak reported reservation was 29,836,196,224 bytes (29.84 GB). These are elapsed simulation times while other GPU studies were active. They exclude initial generation and warmup.

The billion-person run tests capacity. It has no separate-person reference at that size. The crew example uses the usual firm and order targets for the chosen number of household rows. It verifies each occupied employment record after counting, scanning and packing on the GPU. It excludes transfers and compilation from the packing time. Runtime employment still uses fixed seats.

At `e619b761` with 100,000 household rows and one million people, the [employment packing example](crew_storage.rs) verified 48,651 occupied links after ten days. No household filled all 24 seats. The fixed employment records required 76,800,000 bytes. Compressed sparse row storage with offsets required 1,956,836 bytes, or 5,156,836 bytes with one spare link per row. The full dense crew table including other relationships and scratch columns was 183,658,752 bytes. Counting, scanning and packing averaged 5.494 ms per pass over twenty repetitions while other GPU studies were active. The timing excludes insertion and lookup during actual settlement.
