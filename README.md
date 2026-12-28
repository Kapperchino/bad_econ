# Spatial economy

A simulation of an economy on a map, written in Rust.

- People work, farm, shop, move, have children and die.
- Farms, mills, factories, shops, landlords and railways hire them, make goods and trade with each other.
- There are 23 goods and services, from grain and bread to steel, housing, rail transport and horse fodder.
- Each day is computed on the GPU, so the same model runs with a few households or with millions of people.
- Money and goods are whole numbers. The same scenario and seed always give the same result.
- An audit at the end of every day checks that no money or goods appeared or vanished. If it fails, the day is undone.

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
| `--groups N` | The most groups the people are divided into, or `each` to simulate every person alone. More groups give more detail and slower days. |
| `--firm-groups N` | The most rows the firms are divided into, or `each`. It can be as high as `--groups`. The default is one for every 24 groups of people, and at least 1,000. With few rows, shops are far apart and fewer people find work. |
| `--order-groups N` | How many groups people form when they shop or look for work, or `each` to let everybody go alone. The default is 40,000. |
| `--scenario PATH` | Load a scenario file instead of generating one, such as one from [`scenarios/`](scenarios/). |

A group holds a number of people with shared totals, and nobody in it is tracked. Its workers sit in up to 24 crews, one for each group of firms they work for, it can rent homes from up to eight landlords, and a group of farmers can use up to eight mills. Every other night the groups that would act most alike merge, and on the nights between, groups split off their poorest members or their jobless when that changes more than the cheapest merger would. The richest tenth and the owners of firms end up in much smaller groups than everybody else.

Firms share a row with firms of their trade, and an owner group holds firms of one trade. Rows go to the trades the rest of the economy depends on: shops, builders, landlords and railways share with the fewest others, then dealers, furniture makers, cloth mills and wheat farms, while flour mills, bakeries and heavy industry share with the most. Every 10 days the rows are reviewed: rows whose firms have all closed, or that lose the least by merging, take half of the row with the biggest and richest companies. Only firms with similar savings that are all working or all idle can merge. Firms on strike, building, or running a laboratory stay where they are. Once every row is used, a new firm joins the nearest open row of its trade; only a trade with no open firm left can still add a row.

The three group options do not depend on each other: some parts can be grouped while others are not. `--groups each` alone leaves all three ungrouped.

## Commands

Run them with `cargo run --release -- COMMAND`, and add `--help` for every option.

| Command | What it does |
| --- | --- |
| `run` | Advance some days without a window and print a report. It can save and restore checkpoints. |
| `scenario` | Print the full configuration of a scenario as JSON. |
| `debug` | Record chosen days closely: faults, changes to a cell, timings. |
| `profile` | Show where a day goes on the GPU and the CPU, and what the GPU waits for. |
| `compare` | Find the first stage where two recordings differ. |
| `tables` | List the tables and columns that `debug --watch` can name. |
| `explain-schedule` | Print the order of a day's steps and the reason for it. |
| `benchmark` | Measure startup and the time a day takes. |
| `parity` | Compare grouped worlds with ungrouped ones and name the systems behind the gaps. |
| `compress` | Put the people of a saved ungrouped world into groups. |
| `query` | Break down fields of saved worlds by wealth, job, housing, union or region. |
| `decisions` | Record what every separate person and firm decides into a DuckDB file. |
| `analyze` | Solve an input-output analysis. |

When a day fails, `run` replays it and prints which rule raised the fault and at which row. To look closer:

```sh
cargo run --release -- debug --skip 6 --days 1 --watch Actor::cash@17
cargo run --release -- debug --skip 6 --timeline day.json
```

The first prints every change to one cell and the system that made it. The second saves a GPU timeline for [Perfetto](https://ui.perfetto.dev).

## Find out why a day is slow

```sh
cargo run --release -- profile --people 1000000 --skip 6 --timeline day.json
```

This runs six days, profiles the seventh and prints:

- how long the GPU was busy and idle, and what the CPU was doing while the GPU sat idle,
- the longest idle stretches, each with its phase, market and round,
- GPU, idle and CPU time for each phase, market and round, and for each system,
- crowded launches: 65,536 rows or more for each thread group, on fewer groups than the GPU has cores,
- shaders compiled during the day, which slow only the first day that needs them.

Open `day.json` in [Perfetto](https://ui.perfetto.dev) to see the same day as one timeline, with the CPU above the GPU. Click a launch to see its rows and thread groups.

It covers Metal and Vulkan. The Vulkan side has only been tested through `wgpu` on a Mac so far. Keep in mind:

- A profiled day is slower, by about a tenth for a million people on an Apple M5 Pro. The results stay the same.
- Launches that ran side by side share their time. `alone ms` counts only the time a system had the GPU to itself.
- Rows are what the launch expected to handle. The real number can be lower.
- On Vulkan, copies between launches are not timed and count as idle.

`debug --timeline` and `benchmark --meter durations` time each launch by itself. They give each system's own cost, but not the gaps.

## Check that grouping changes nothing

```sh
cargo parity --output before.json
cargo parity --against before.json
```

The first command runs 100,000 people for 60 days on eight seeds, ungrouped and in 10,000, 1,000 and 100 groups, and saves the comparison. It takes about two minutes on an Apple M5 Pro. The second repeats it after a change to the model, lists the gaps that moved, and fails if a headline gap grew.

The report has three parts:

- headlines, such as homelessness, shortages and jobs,
- every other number that differs by 5% or more and by more than chance explains,
- the error one day adds. On five days of each run, the ungrouped world is put into groups and both versions live the same day. For each household total that ends up different, the report names the systems that added the error, as a share of what usually moves in a day. Look for the cause of a gap there first.

Add `--settled 8` to let both versions live eight days before the day that is compared. That shows the errors that last, rather than the ones grouping causes on its first day.

`!` marks a gap beyond chance, and `?` one that could be chance. More `--seeds` tell smaller gaps from chance. A few of the hundreds of numbers will pass the test by luck.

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
duckdb target/decisions.duckdb
```

`decisions` runs worlds where everybody is separate and records every decision, with its day, its size and the employer, shop or landlord it concerns. It needs [DuckDB](https://duckdb.org). These tables are in the file:

| Table | What it holds |
| --- | --- |
| `decisions` | One row for each time a person worked, bought, went hungry, moved, changed jobs, joined a union and so on. |
| `person_days` | Every person on every fifth day: savings, income, home, job and employer. |
| `firm_moves` | Every firm on every day, with the evening before beside it. |
| `firm_decisions` | One row for each time a firm worked, hired, laid off, changed a price or closed. |

Two queries tell which attributes are worth grouping by. They print how much of each decision people or firms with the same attribute share on the same day, from 0 (no more than anybody else) to 100 (all or none of them). Any expression works:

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
| `macros` | The engine's macros, such as `#[table]` and `#[system]`. |
| `schedule` | Finds GPU launches that can run side by side, for the patched CubeCL in `vendor/`. |
| `timing` | Notes when GPU work ran, for the profiler and the patched CubeCL in `vendor/`. |
| `compute` | The GPU device, kernel launching and parallel building blocks. |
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

## Test

`cargo build --profile quick` rebuilds in about 11 seconds after an edit instead of about 30, with the same results. Turn off `rustc-wrapper` for it if you use a compiler cache.

Tests run on the GPU.

| Command | What it runs |
| --- | --- |
| `cargo gpu-fast` | Six smoke tests. |
| `cargo gpu-full` | Every test in the workspace, one at a time. |
| `cargo gpu-tests` | The same tests in four parallel shards. |
| `cargo gpu-10m --output target/gpu-10m.json` | 10 million people for 60 days, with the final state checked against a second run. |

All but the last copy the test programs into a folder of their own first. On macOS, Metal lists the folder of the running program when it starts, and `target/debug/deps` can hold hundreds of thousands of files.

Each shard writes what its tests printed to `target/gpu-tests/shard-N.log`. Add `--show-output` to also see it in the terminal, for passing tests too.

After an intended change to the model, rewrite [`tests/golden/`](tests/golden/) with `BAD_ECON_BLESS=1` and [`tests/reference/`](tests/reference/) with `BAD_ECON_BLESS_REFERENCE=1`.
