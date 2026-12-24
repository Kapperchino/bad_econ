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

This opens an industrial economy with 10,000 people and seed 42, paused. Press **Space** to run it. The [viewer's README](crates/viewer/README.md) lists the keys and pages.

These options shape the world, in the viewer and in most of the commands below:

| Option | Purpose |
| --- | --- |
| `--people N`, `--seed N` | Starting population and the seed that generates the world. |
| `--economy agrarian` | A simpler food economy instead of the industrial one. |
| `--experiment NAME` | `baseline`, `shortage`, `transport` or `concentrated`. |
| `--labor individual` | Keep workers out of unions. |
| `--law NAME=SETTING` | Enact a statute at launch, such as `--law income_tax=120`. Repeat it for more. |
| `--groups N` | How many groups the people are divided into. More groups give more detail and slower days. |
| `--scenario PATH` | Load a scenario file instead of generating one, such as one from [`scenarios/`](scenarios/). |

[Scenarios, statutes and groups](crates/domain/README.md) are described with the domain crate.

## Commands

Run them with `cargo run --release -- COMMAND`, and add `--help` for every option.

| Command | What it does |
| --- | --- |
| `run` | Advance some days without a window and print a report. It can save and restore checkpoints. |
| `scenario` | Print the full configuration of a scenario as JSON. |
| `debug` | Record chosen days closely: faults, changes to a cell, timings. |
| `compare` | Find the first stage where two recordings differ. |
| `tables` | List the tables and columns that `debug --watch` can name. |
| `explain-schedule` | Print the order of a day's steps and the reason for it. |
| `benchmark` | Measure startup and the time a day takes. |
| `analyze` | Solve an [input-output analysis](crates/analytics/README.md). |

When a day fails, `run` replays it and prints which rule raised the fault and at which row. To look closer:

```sh
cargo run --release -- debug --skip 6 --days 1 --watch Actor::cash@17
cargo run --release -- debug --skip 6 --timeline day.json
```

The first prints every change to one cell and the system that made it. The second saves a GPU timeline for [Perfetto](https://ui.perfetto.dev).

## Crates

Each crate has a README with the rules it owns. A crate depends only on crates listed above it.

| Crate | What it holds |
| --- | --- |
| [`words`](crates/words/README.md) | Number layouts and coded enums shared by the engine and the economy. |
| [`macros`](crates/macros/README.md) | The engine's macros, such as `#[table]` and `#[system]`. |
| [`schedule`](crates/schedule/README.md) | Finds GPU launches that can run side by side, for the patched CubeCL in `vendor/`. |
| [`compute`](crates/compute/README.md) | The GPU device, kernel launching and parallel building blocks. |
| [`core`](crates/core/README.md) | The simulation engine, and the guide to writing your own simulation. |
| [`domain`](crates/domain/README.md) | Scenarios, goods, recipes, statutes, checkpoints. Plain Rust with no GPU code. |
| [`analytics`](crates/analytics/README.md) | A separate input-output solver behind `analyze`. |
| [`world`](crates/world/README.md) | The economy's tables and the `World` every subsystem shares. |
| [`cartage`](crates/cartage/README.md) | Road transport. |
| [`freight`](crates/freight/README.md) | Rail transport. |
| [`routing`](crates/routing/README.md) | Picks road or rail for each delivery. |
| [`agents`](crates/agents/README.md) | What households and firms do on their own, and the public purse. |
| [`markets`](crates/markets/README.md) | Jobs, orders, shopping, prices, news and settlement. |
| [`economy`](crates/economy/README.md) | The order of a day. |
| [`demography`](crates/demography/README.md) | Births, aging and deaths. |
| [`enterprise`](crates/enterprise/README.md) | Founding, ownership, inheritance and acquisitions, and moves between groups. |
| [`finance`](crates/finance/README.md) | Banks, loans and household support. |
| [`research`](crates/research/README.md) | Research, equipment wear, natural stocks and single-household strikes. |
| [`labor`](crates/labor/README.md) | Unions, strikes and violence against union members. |
| [`simulation`](crates/simulation/README.md) | Owns the world, runs and audits each day, undoes a day that fails, reports results. |
| [`viewer`](crates/viewer/README.md) | The desktop viewer. |

## Test

Tests run on the GPU.

| Command | What it runs |
| --- | --- |
| `cargo gpu-fast` | Six smoke tests. |
| `cargo gpu-full` | Every test in the workspace, one at a time. |
| `cargo gpu-tests` | The same tests in four parallel shards. |
| `cargo gpu-10m --output target/gpu-10m.json` | 10 million people for 60 days, with the final state checked against a second run. |

All but the last copy the test programs into a folder of their own first. On macOS, Metal lists the folder of the running program when it starts, and `target/debug/deps` can hold hundreds of thousands of files.

After an intended change to the model, rewrite [`tests/golden/`](tests/golden/) with `BAD_ECON_BLESS=1` and [`tests/reference/`](tests/reference/) with `BAD_ECON_BLESS_REFERENCE=1`.
