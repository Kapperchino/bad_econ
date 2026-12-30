# Building a GPU simulation

Start with a model that uses the same kind of data as yours. Run these commands from the repository root.

| Model | What it demonstrates | GPU command |
| --- | --- | --- |
| [Life](examples/life.rs) | Synchronous updates on a grid | `cargo run --locked --profile gpu -p bad_econ_core --example life -- 128` |
| [Groundwater](examples/groundwater.rs) | A conserved quantity, automatic row packing and daily totals | `cargo run --locked --profile gpu -p bad_econ_core --example groundwater` |
| [Flock](examples/flock.rs) | Spatial searches, parameters and motion | `cargo run --locked --profile gpu -p bad_econ_core --example flock -- 4096` |
| [Savanna](examples/savanna.rs) | Several populations, competing claims, births and deaths | `cargo run --locked --profile gpu -p bad_econ_core --example savanna -- 128` |

Use `bad_econ_core::prelude::*` for the model API. Define the state with `#[table]`, express each update as a `#[system]`, and supply initial rows and steps to `WorldBuilder`. The builder opens a GPU device with `open(seed)`. A day is one simulation step. Its physical duration belongs to the model.

## A separate Cargo project

For a project beside a checkout named `bad_econ`, use this manifest and copy [Life](examples/life.rs) to `src/main.rs` as a starting point. Use the [repository's Rust toolchain](../../rust-toolchain.toml). The generated kernels refer to `bad_econ_compute` and `cubecl` directly. Cargo reads dependency patches from the root of the consuming workspace, so keep the five patches there and update them with the [engine's manifest](../../Cargo.toml).

```toml
[package]
name = "my_simulation"
version = "0.1.0"
edition = "2024"

[dependencies]
anyhow = "1"
bad_econ_core = { path = "../bad_econ/crates/core" }
bad_econ_compute = { path = "../bad_econ/crates/compute" }
cubecl = { version = "=0.12.0-pre.4", default-features = false, features = ["std", "wgpu", "tile"] }

[patch.crates-io]
cubecl-common = { path = "../bad_econ/vendor/cubecl-common" }
cubecl-cpp = { path = "../bad_econ/vendor/cubecl-cpp" }
cubecl-opt = { path = "../bad_econ/vendor/cubecl-opt" }
cubecl-metal = { path = "../bad_econ/vendor/cubecl-metal" }
cubecl-wgpu = { path = "../bad_econ/vendor/cubecl-wgpu" }
```

Run `cargo run --release -- 128` in the new project. Inside this repository, a new crate under `crates/` can inherit those four dependencies with `.workspace = true` and use the existing patches.

## Model rules and engine decisions

In [Groundwater](examples/groundwater.rs), rain initially reaches every seventeenth site. Each hour, one eighth of the surface water moves underground, rounded down to whole units. A step covers 24 hours. The engine estimates the work of the loop, selects the wet sites on the GPU and checks the sum of both stores. The model reads just the two daily totals. Once every site holds less than eight units on the surface, the totals stop changing.

- Define a [quantity](src/policy.rs) such as water, energy or mass with `Quantity`. Mark the columns that hold it with `#[policy(Conserved<Water>)]`. Use `Produces<Water>` and `Consumes<Water>` for external flows. Reset per-step counters with `Reset<Daily>`. The engine checks the totals when the step completes.
- Use `Draw<Purpose>` for reproducible random choices. Use row IDs for identity within a step. The [planner](src/filter.rs) preserves the original row when it packs an expensive guarded update. The [packing criteria](../../examples/metal-replay.md#automatic-row-packing) affect execution cost only.
- Keep units, equations, scores and boundary conditions in the model. The generic arithmetic proofs in `#[proven]` and column policies are available by default. The economy's `#[balanced]` macro checks specific column names and units, including payroll and goods. Existing users of that macro can enable `features = ["economy-ledger"]` on `bad_econ_core`.

## Splitting a row update

A row system can do work for every row and finish with an expensive `if` without an `else`. For example, a hydrology model could add rainfall to each site's surface store and clear the rain gauge before simulating infiltration at wet sites. A local such as `let initial: Ticks = cell.surface();` can supply both the condition and the infiltration calculation.

The [compiler](../macros/src/system/split.rs) identifies which locals the final block uses. The [planner](src/filter.rs) checks the table accesses and estimated work. When it splits the rule, the first pass updates every row once and saves qualifying row IDs and the required values. The second pass uses those IDs for table access and random draws. The GPU keeps the count and the saved values for this launch only.

The first pass can write its own row, read other tables through `Reading` views and report arithmetic faults. Use explicit types for values that cross the split. The compiler supports `u32`, `i32`, `u64`, `f32`, `bool` and `Ticks`. It also recognizes suffixed numeric literals and boolean literals. Unsupported captures, ambiguous writes and lane-dependent operations keep the original code in one pass.
