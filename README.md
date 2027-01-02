# Spatial economy

A simulation of an economy on a map, written in Rust.

- People work, farm, shop, move, have children and die.
- Farms, mills, factories, shops, landlords and railways hire them, make goods and trade with each other.
- There are 23 goods and services, from grain and bread to steel, housing, rail transport and horse fodder.
- Each day is computed on the GPU, so the same model runs with a few households or with millions of people.
- Money and goods are whole numbers. The same scenario and seed always give the same result.
- The compiler checks [cash and inventory equations](crates/world/conservation.md) for declared settlements. A daily GPU audit checks the actual balances and undoes a day that fails.

## Run it

You need the Rust toolchain in [`rust-toolchain.toml`](rust-toolchain.toml), which `rustup` installs for you, and a GPU with Metal 3 on macOS or Vulkan with `SHADER_INT64` on Linux and Windows. The viewer also needs the ALSA development libraries on Linux.

```sh
cargo run --release --features viewer -- view
```

This opens an industrial economy with 10,000 people and seed 42, paused. Press **Space** to run it.

These options shape the world, in the viewer and in most of the commands below:

| Option | Purpose |
| --- | --- |
| `--people N`, `--seed N` | Starting population and the seed that generates the world. |
| `--economy agrarian` | A simpler food economy instead of the industrial one. |
| `--experiment NAME` | `baseline`, `shortage`, `transport` or `concentrated`. |
| `--labor individual` | Keep workers out of unions. |
| `--law NAME=SETTING` | Enact a statute at launch, such as `--law income_tax=120`. Repeat it for more. |
| `--groups N` | Target number of household rows, or `each` to simulate every person alone. Separate owners and other required households can raise the count. |
| `--firm-groups N` | Target number of firm rows, or `each`. The default is one for every 24 groups of people, and at least 1,000. With few rows, shops are far apart and fewer people find work. |
| `--order-groups N` | How many groups people form when they shop or look for work, or `each` to let everybody go alone. The default is 40,000. |
| `--scenario PATH` | Load a scenario file instead of generating one, such as one from [`scenarios/`](scenarios/). |

The row budget controls how much detail the GPU can keep. With one million people and a target of 100,000 rows, ten is the average per allocated row if the target is met. One occupied row can represent one person and another can represent thousands. Daily merges consider economic differences, compatible relationships and whether the member count fits in a 32-bit unsigned integer. There is no limit derived from average group size. The actual number of people in a row changes as people move, die, join and leave. The scenario generator accepts up to four billion people in total.

A persistent group can hold up to eight weighted household cohorts. One holds people with no cash. Up to seven hold people with savings. Each cohort tracks members, workers, cash, expected income, rent arrears, bread, coal, wood, meals eaten, heat received and separate hunger and cold histories.

When a scenario averages at least 64 people per population row, the GPU stores all eight wealth bands directly in each household row. Bread, coal, wood, arrears and accumulated hardship days start in 32-bit columns. Savings start at 32 bits for groups averaging 64–255 people and at 64 bits for larger groups. If a value outgrows its column, the engine rewinds to the last audited state, widens the column and replays the day. At 256 people per group and above, the allocator also reserves more room for household activity and extra employment contracts at startup and after loading a checkpoint.

Below 64 people per group, each row holds the zero-cash slot and the first three savings slots directly. Rows that need more detail draw four additional slots from a shared pool. The pool grows and replays the day from the last audited state if it runs out of space. Both layouts preserve all eight slots. When households come first in the actor table, the GPU skips trailing firms in both the household and crew tables. Checkpoints store the full records.

Crew pay updates the cash and expected income of the workers who receive it. Each cohort uses its own forecast and savings to decide how much bread it can afford. Shoppers with identical balances budget for the whole units each person can afford. A group with a price and money to spend orders bread or fuel only for cohorts that need it and can budget for at least one unit at that price. The simulation still counts everyone’s unmet food needs.

At checkout the group recalculates each cohort’s claim at the price paid. When a bread delivery divides unevenly among eligible buyers, the model assigns leftover loaves from their existing stock first to those receiving fewer new loaves. This keeps one buyer from getting two loaves while another with the same means goes hungry. The [GPU checkout example](examples/compression.md#bread-orders-and-meals) follows the savings, loaves and meals through a partial delivery.

For clothing and other durables, the same cohort must hold enough bread and enough savings above its food and rent reserve. The GPU checks the price when placing the order and again at checkout. A partial delivery keeps the charge, food and employment history with the buyers even if their new balance moves them to a different savings band.

Hunger and cold depend on meals and heat actually received. When deciding whether a family can support an infant, industrial households use the food, earnings, savings, rent debt and hardship of their own cohort. When the poorest, unemployed or wealthiest members leave, the group transfers the corresponding holdings. Other goods still move in proportion to population. Within a cohort, individual holdings are estimates. Some cash changes rematch the old and new bands in savings order.

Workers in one group can hold contracts with up to 24 crews, rent homes from eight landlords and use eight mills. A crew can represent many workers. At generation and when compressing a checkpoint, workers keep their employers unless a household in their district needs more than 24 crew slots. When groups combine, workers at the same employer keep separate contracts if the remaining terms or union standings differ. After a transfer each household reports the largest remaining crew as its main job. The GPU keeps four employment slots in each row. The first write of a nonzero value to a higher slot allocates a block from a shared pool for the other 20 slots of that row, including daily pay and hiring records. Until the block exists, payroll and staffing scans only need the four inline slots. Checkpoints also store each cohort’s coal, wood and heat received.

Checkpoint format 67 uses the engine’s seeded draws for resident and cohort life events, research discoveries and strikes. Rules compute draws as needed for each subject and day, independent of GPU workgroup size. Earlier versions used different random sequences. Start a new run from the scenario to create a current checkpoint. Replay comparisons require matching state hash versions. The current version is `bad-econ/state/v61`.

Run `cargo run --release --example crew_storage` to compare live and dense GPU storage for both cohorts and crews. The report shows household size percentiles, how many cohorts each row uses and how many rows use overflow slots. The example also packs employment records into compressed sparse rows on the GPU, verifies every record and times the packing pass separately.

The GPU considers pairs with enough room for the combined crews, landlords and mills. It estimates the cost of merging and the benefit of splitting under current conditions, after 7 and 28 days, and after seven days with bread prices 50% higher or wages 25% lower. It prefers nearby households and weighs food access, heating, work, housing, migration pressure and survival alongside savings, occupations and unions. The merge score also compares how much bread, wood and clothing each group could buy. It distinguishes producers and merchants by good, counts demand from railway construction and values rail service by freight carried per staffed shift. When a producer needs a trial batch, the score gives extra weight to jobs there according to how many other products use its output. Finished stock and goods already in the production pipeline reduce that weight. A move that takes a job beyond hiring range or leaves too little time for the round trip and shift adds to the cost. The cost of a merge includes how far the smaller group would move, measured in days of travel for goods. In daily regrouping, new owner households use spare rows after ordinary transfers. When all rows are occupied, an owner must wait for space. The generator may exceed a small target to keep required owners separate. Finance and payroll configurations that disable daily regrouping retain the registry formation path.

When creating groups or compressing a save, the simulation gives buyers with low bread reserves and too little cash for a full order more opportunities to shop independently. During regrouping, the GPU gives higher priority to keeping separate searches for hungry households short of bread and cold households short of fuel. That priority falls as reserves recover. Neither rule caps how many people a group can represent.

When a farm gathers firewood, the GPU checks each savings group’s existing coal and wood before the next shopping trip. If an even split of the new logs can fill all heating reserves exactly, the groups that need an extra log receive it. This prevents rounding from creating an unnecessary purchase. The [timber study](examples/compression.md#firewood-reserves-and-timber-orders) traces the effect through store orders and production shifts.

Each mill needs enough grain at its own site to start a batch. When creating groups or compressing a checkpoint, the simulation treats a farm’s exact location as its workplace if the household has no paid employer. The row budget determines how many sites can stay separate. A daily merge between market towns also costs more when it would move a farm’s grain supply. The [grain delivery study](examples/compression.md#grain-deliveries-and-the-locations-of-household-farms) traces the effect through dealers, mills and bakeries.

The opening town map counts the people represented at each source location before households are grouped. Each firm site still counts once. Later surveys count living residents at their current homes, so vacant rows have no influence on town boundaries. The GPU uses these towns to find nearby households for regrouping. When several households share a search, the town estimates the number of unserved shoppers from the people who placed orders, capped by the number of missing units.

Within each town, shoppers group by bread purchasing power and food reserves. Job searches use contract status, available time, expected earnings and a daily tie breaker. Identical decisions can share a search regardless of how many rows match. A group can accept shifts from multiple employers. Migration searches share a daily index of vacancies and check travel costs and affordability for each household. Independent demographic events, business interest, union decisions and competition for jobs by migrating parties use deterministic binomial draws in grouped worlds.

Firms share a row with firms of their trade, and an owner group holds firms of one trade. Rows go to the trades the rest of the economy depends on: shops, builders, landlords and railways share with the fewest others, then dealers, furniture makers, cloth mills and wheat farms, while flour mills, bakeries and heavy industry share with the most. Every 10 days the rows are reviewed: rows whose firms have all closed, or that lose the least by merging, take half of the row with the biggest and richest companies. Only firms with similar savings that are all working or all idle can merge. Firms on strike, building, or running a laboratory stay where they are. Once every row is used, a new firm joins the nearest open row of its trade; only a trade with no open firm left can still add a row.

Railway operators pay a crew and use construction materials for each unit of track length. A new segment opens when all its units are complete. Operators use the remaining crews and stock for upgrades. The daily service plan allows one wagon beyond expected demand in each region, up to maintained capacity. When coal runs short, regions share the available service in proportion to their schedules. Fuel costs are rounded once on total freight sold so far that day. The remaining crew time is available for road haulage.

The rotating supplier list follows each merchant’s persistent identity. Road freight queues use each customer's and carrier's persistent identity to break ties. Moving a firm to another row during household compression leaves its place in the daily lottery unchanged.

During booking, a railway holds its unsold service in inventory. At day’s end it cancels the unused service, so only freight carried counts as production and input use. The operator view shows the amount carried, scheduled service and installed capacity separately.

Wood producers count all sales in their forecast. When they hold less stock than the amount buyers could not obtain, they spread those missed orders over the stock coverage and delivery period. Coal and wood shopping requests keep separate heating targets so both searches can run at once.

The three group options do not depend on each other: some parts can be grouped while others are not. `--groups each` alone leaves all three ungrouped.

## Commands

Run them with `cargo run --release -- COMMAND`, and add `--help` for every option.

Install the [DuckDB CLI](https://duckdb.org/install/) on your PATH for diagnostics and benchmarks. Runs append to `target/diagnostics.duckdb`. See the [query guide](examples/diagnostics.md) for run IDs, grouping, timing breakdowns and comparisons.

| Command | What it does |
| --- | --- |
| `run` | Advance some days without a window and print a report. It can save and restore checkpoints. |
| `scenario` | Print the full configuration of a scenario as JSON. |
| `debug` | Record chosen days closely: faults, changes to a cell, timings. |
| `profile` | Show where a day goes on the GPU and the CPU, and what the GPU waits for. |
| `capture` | Record GPU timings inside a native profiler. |
| `export-timeline` | Export one debug or profile run for Perfetto. |
| `compare` | Find the first stage where two recordings differ. |
| `tables` | List the tables and columns that `debug --watch` can name. |
| `explain-schedule` | Print the order of a day's steps and the reason for it. |
| `benchmark` | Measure startup and the time a day takes. |
| `replay` | Keep one GPU device open and replay the same measured window from memory. |
| `compare-replays` | [Check saved replay reports](examples/performance.md#check-saved-replays) across builds or GPU devices without rerunning the simulation. |
| `bench-ab` | Compare GPU workgroup sizes, audit intervals or builds from the same start. |
| `parity` | Compare grouped worlds with ungrouped ones and name the systems behind the gaps. |
| `compress` | Put the people of a saved ungrouped world into groups. |
| `query` | Break down fields of saved worlds by wealth, job, housing, union or region. |
| `decisions` | Record what every separate person and firm decides into a DuckDB file. |
| `analyze` | Solve an input-output analysis. |

When a day fails, `run` replays it and prints which rule raised the fault and at which row. To look closer:

```sh
cargo run --release -- debug --skip 6 --days 1 --watch Actor::cash@17
cargo run --release -- debug --skip 6 --timed
```

The first prints every change to one cell and the system that made it. The second measures each GPU launch. Both save a timeline in DuckDB.

## Find out why a day is slow

To measure one billion people in a million household groups, run this command twice with the same build and GPU.

```sh
cargo run --release --locked -- benchmark --sizes 1000000000 --groups 1000000 --warmup 4 --days 20 --label billion
```

Each measurement gets a new run ID. Compare the daily times for days 5 through 24, including the firm reviews on days 10 and 20. Each GPU device caches its compiled pipelines in memory. A day that uses a shader for the first time after a rebuild can include compilation time even after warmup.

The default checks balances and produces a report every day. Add `--audit-every 10` to keep daily conservation checks while collecting detailed statistics and checking every shipment slot on days 10, 20 and so on. Runs, benchmarks and replays also reconcile on the final day. Use `--audit-every 1` for the strictest daily checks.

For repeated experiments, see [GPU performance experiments](examples/performance.md). The guide covers in-memory replay, [audit intervals](examples/performance.md#compare-audit-intervals), A/B comparisons, submission reports and capture with external profilers.

To inspect a single day, run the profiler.

```sh
cargo run --release -- profile --people 1000000 --skip 6 --label day-seven
```

This runs six days, profiles the seventh and prints:

- how long the GPU was busy and idle, and what the CPU was doing while the GPU sat idle,
- the longest idle stretches, each with its phase, market and round,
- GPU, idle and CPU time for each phase, market and round, and for each system,
- crowded launches: 65,536 rows or more for each thread group, on fewer groups than the GPU has cores,
- shaders compiled during the day, which slow only the first day that needs them.

Use `cargo run --release -- export-timeline 7 day.json` with the printed run ID in place of 7. Open `day.json` in [Perfetto](https://ui.perfetto.dev) to see the same day as one timeline, with the CPU above the GPU. Click a launch to see its rows and thread groups.

The profiler covers Metal and Vulkan. Vulkan has been tested through `wgpu` on macOS and Windows. Keep in mind:

- A profiled day is slower, by about a tenth for a million people on an Apple M5 Pro. The results stay the same.
- Launches that ran side by side share their time. `alone ms` counts only the time a system had the GPU to itself.
- Rows are what the launch expected to handle. The real number can be lower.
- On Vulkan, copies between launches are not timed and count as idle.

`debug --timed` and `benchmark --meter durations` time each launch by itself. They give each system's own cost, but not the gaps.

## Measure the effects of grouping

```sh
cargo parity --label before
cargo parity --against 8
```

Replace 8 with the run ID from the first command. The first command runs 100,000 people for 60 days on eight seeds, ungrouped and in 10,000, 1,000 and 100 groups, and saves the comparison. It takes about two minutes on an Apple M5 Pro. The second repeats it after a change to the model, lists the gaps that moved, and fails if a headline gap grew.

The report has three parts:

- headlines, such as homelessness, shortages and jobs,
- every other number that differs by 5% or more and by more than chance explains,
- the error one day adds. On five days of each run, the ungrouped world is put into groups and both versions live the same day. For each household total that ends up different, the report names the systems that added the error, as a share of what usually moves in a day. Look for the cause of a gap there first.

Add `--settled 8` to let both versions live eight days before the day that is compared. That shows the errors that last, rather than the ones grouping causes on its first day.

`!` marks a gap beyond chance, and `?` one that could be chance. More `--seeds` tell smaller gaps from chance. A few of the hundreds of numbers will pass the test by luck.

### Measure population compression error

Use `cargo parity --order-groups each --groups 10000,1000,100` to keep orders separate both in ordinary runs and when tracing days from a saved world. Parity keeps firms separate. Add `--distribution-limit 10` to require savings CDF, production mix and production volume gaps to be strictly below 10% for every seed over the final `--averaged` days. The command prints the smallest tested household target that passes for every seed. A failing target still causes the command to fail. Each seed lists its final allocated household rows alongside the target. The `parity_distributions` table saves this count as `closing_rows` and records the three gaps as fractions.

Add `--consumption-limit 10` to check consumption volume across all goods and bread eaten per person in each savings fifth. All six gaps must stay strictly below 10% for every seed. The two limits can be used together. The report lists the five bread gaps from poorest to richest and saves them as fractions under `consumption.bread_by_savings`. The smallest target printed for the distribution check covers only savings and production.

The [GPU compression study](examples/compression.md) gives the equations, results and reproduction commands. The [scorer](examples/compression_error.rs) defaults to `--comparison paired --metric worst --limit 10`. Pair runs by seed in argument order. Each of nine components and the production mix gap must be strictly below 10% in every window of every seed. Each component has a mean, peak and failure count. Use `--metric all-windows` to require all 23 measures below the limit in each window, `--metric components` to test the ten means, `--metric distributions` for the savings CDF and production mix means, `--metric distribution-windows` to check both distributions in every seed and window, and `--metric all` to include all supplementary means. For each failed window the report lists every component at or above the limit, the cash threshold with the largest savings gap and the good contributing most to the production volume error.

## Ask a saved world

```sh
cargo run --release -- run --people 100000 --groups each --days 40 --checkpoint alone.json
cargo run --release -- compress alone.json --groups 1000 --output grouped.json
cargo run --release -- query alone.json grouped.json --fields Cash,RentArrears --by wealth
```

`compress` turns an ungrouped world into a grouped one at the start of a day. Every person, coin and good is kept, so both files can be run on from the same point with `run --restore`. It does not work with banks or payroll.

`query` prints how many people fall in each class, the total and the average of each field. A group counts as one: it is placed by its average cash or its main job, so a rich and a poor person in one group both land in the middle.

## Ask who decides alike

```sh
cargo run --release -- decisions
duckdb target/diagnostics.duckdb
```

`decisions` runs worlds where everybody is separate and records every decision, with its day, its size and the employer, shop or landlord it concerns. It needs [DuckDB](https://duckdb.org). These tables are in the file:

| Table | What it holds |
| --- | --- |
| `decisions` | One row for each time a person worked, bought, went hungry, moved, changed jobs, joined a union and so on. |
| `person_days` | Every person on every fifth day: savings, income, home, job and employer. |
| `firm_moves` | Every firm on every day, with the evening before beside it. |
| `firm_decisions` | One row for each time a firm worked, hired, laid off, changed a price or closed. |

Results are grouped by `run_id`, including when two runs share seeds. Two queries tell which attributes are worth grouping by. They print how much of each decision people or firms with the same attribute share on the same day, from 0 (no more than anybody else) to 100 (all or none of them). Any expression works:

```sql
FROM shared_by(employer);
FROM shared_by((money_band, work, housed));
FROM firms_shared_by((trade, last_staff > 0));
```

## Crates

A crate depends only on crates listed above it.

| Crate | What it holds |
| --- | --- |
| `words` | Number layouts and coded enums shared by the engine and the economy. |
| [`ir`](crates/ir/src/row.rs) | Typed row programs for scheduling and shader generation, unsigned arithmetic bounds and rewrite decisions. |
| `macros` | The model compiler, table declarations and compile-time proofs. |
| `schedule` | Models conflicts between GPU buffer ranges and groups compatible operations. |
| [`shader`](crates/shader/README.md) | Builds and validates Naga instructions and generates Metal for selected engine operations and model rules. |
| `diagnostics` | DuckDB runs, profiles, traces, benchmarks and grouping queries. |
| `timing` | Collects queue events, timing spans and optional GPU lane counts. |
| `compute` | The GPU device, general kernel compiler, Metal and wgpu runtimes, and parallel building blocks. |
| `core` | The simulation engine. |
| `domain` | Scenarios, goods, recipes, statutes, checkpoints. Plain Rust with no GPU code. |
| `analytics` | A separate input-output solver behind `analyze`. |
| `world` | The economy's tables and the `World` every subsystem shares. |
| `cartage` | Road transport. |
| `freight` | Rail transport. |
| `routing` | Picks road or rail for each delivery. |
| `agents` | What households and firms do on their own, and the public purse. |
| `markets` | Jobs, orders, shopping, prices, news and settlement. |
| `economy` | The order of a day. |
| `demography` | Births, aging and deaths. |
| `enterprise` | Founding, ownership, inheritance and acquisitions, and moves between groups. |
| `finance` | Banks, loans and household support. |
| `research` | Research, equipment wear, natural stocks and single-household strikes. |
| `labor` | Unions, strikes and violence against union members. |
| `simulation` | Owns the world, runs and audits each day, undoes a day that fails, reports results. |
| `viewer` | The desktop viewer. |

## Using the engine for another simulation

Start with the [model API](crates/core/README.md). Define entities as Rust structs in a `#[model]` module and write their turn rules as methods. The engine builds the GPU kernels, schedules updates and handles simultaneous contributions to shared destinations. The [complete example](crates/core/README.md#a-complete-turn) runs 10,000 farms with one direct Cargo dependency.

Bad Econ uses [named rules](crates/core/README.md#named-rules-for-larger-games) to keep its phases and seeded random choices stable across crates. See [how rivals compare offers](crates/markets/src/market/rivals.rs) and [how the compiler checks a settlement](crates/world/conservation.md). The economy, viewer and command line use the engine for simulation work. GPU code lives in the engine.

[Village](crates/core/examples/village.rs) demonstrates shared stores and periodic rules. [Groundwater](crates/core/examples/groundwater.rs) tracks water conservation. [Life](crates/core/examples/life.rs) and [Flock](crates/core/examples/flock.rs) show grid and spatial interactions. The [predator–prey model](crates/core/examples/savanna.rs) uses the lower-level interface for competing claims.

## Writing row systems

Write a single outer `if` when a rule applies only to certain rows. For example, [checkout](crates/markets/src/market/posting.rs) uses `if parcel.units() > 0` in both savings checks and delivery. The engine can collect qualifying row IDs on the GPU and run the expensive work just for them. Row IDs and random draws still refer to the original table.

Some rules must update every row before they can tell which rows need more work. Write those updates first, then put the expensive work in a final `if`. In [payroll](crates/markets/src/settlement/payroll.rs), every crew clears its accounts. Only paid crews need a wallet update. The engine can split the rule and carry the amount paid and the shortfall between passes on the GPU.

The [planner](crates/core/src/filter.rs) compares the generated shader work for the condition and the whole rule when it compiles a system. It keeps the condition inline for cheap rules, incomplete traces and kernels that depend on lane positions. See the [Metal replay](examples/metal-replay.md#automatic-row-packing) for the decision criteria and measured workgroups.

## Test

For a short edit and test cycle, use `cargo gpu-claims` to run the ownership and invoice tests on one GPU device. To narrow the run further, use `cargo gpu-core split_runs`. For another crate, use `cargo gpu-test -p bad_econ_simulation --lib returning_contracts`.

Run `cargo gpu-wealth` after editing household calculations. It times allocation, making change and deliveries on a million GPU rows and checks the results. It builds just the world crate and its dependencies. Use the [audited replay](examples/metal-replay.md#reproduce-the-household-comparison) to measure the full simulation.

These commands share the `gpu` profile in `target/gpu`. The first build compiles the dependencies. Subsequent edits use incremental Rust compilation with the compiler wrapper disabled for these commands. Workspace Rust code skips optimization, dependencies stay optimized and the GPU still runs the compiled shaders. Keep using `--release --locked` for timing and final verification.

`cargo build --profile quick` builds an optimized binary with incremental compilation. Turn off `rustc-wrapper` for it if you use a compiler cache.

| Command | What it runs |
| --- | --- |
| `cargo gpu-fast` | Six smoke tests. |
| `cargo gpu-full` | Every test in the workspace, one at a time. |
| `cargo gpu-tests` | The same tests in four parallel shards. |
| `cargo gpu-10m --label gpu-10m` | 10 million people for 60 days, with the final state checked against a second run. |

The three test runners in the table copy the test programs into a folder of their own first. On macOS, Metal lists the folder of the running program when it starts, and `target/debug/deps` can hold hundreds of thousands of files.

DuckDB stores each shard’s transcript in `test_logs`, individual output in `test_output` and timing history in `test_timings`. Add `--show-output` to also see it in the terminal, for passing tests too.

After an intended change to the model, rewrite [`tests/golden/`](tests/golden/) with `BAD_ECON_BLESS=1` and [`tests/reference/`](tests/reference/) with `BAD_ECON_BLESS_REFERENCE=1`.
