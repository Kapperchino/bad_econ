# Building a game simulation

Define entities and turn rules in a Rust `#[model]` module. The engine handles storage, scheduling and GPU execution. Your game loop supplies inputs, advances time and reads the results. See [how the engine works](engine.md) for compiler decisions and diagnostics.

## A complete turn

Each farm sends one unit of grain to its village if it has more than two units. The engine sums simultaneous deliveries and checks that the total grain stays at 50,000.

```rust
use bad_econ_core::model::{Result, model};

#[model]
mod valley {
    pub struct Village {
        #[conserved(grain)]
        #[observe(stores)]
        pub stores: u64,
    }

    pub struct Farm {
        pub home: u32,
        #[conserved(grain)]
        pub grain: u64,
    }

    impl Farm {
        fn contribute(&mut self, villages: &mut [Village]) {
            if self.grain > 2 {
                self.grain.transfer(&mut villages[self.home as usize].stores, 1u64);
            }
        }
    }
}

fn main() -> Result<()> {
    let mut game = valley::builder();
    game.create(4, |_| valley::Village { stores: 0 });
    game.create(10_000, |index| valley::Farm {
        home: (index % 4) as u32,
        grain: 5,
    });

    let mut world = game.open(7)?;
    let turn = world.advance()?;
    assert_eq!(turn.metrics["stores"], 10_000);
    let villages = world.entities::<valley::Village>()?;
    assert!(villages.iter().all(|village| village.stores == 2_500));
    Ok(())
}
```

`game.open(7)` sets the seed. `advance` runs one turn and returns the requested metrics. `entities` downloads all rows of one type. For a smaller read, use a [projection](#reading-results).

## A separate Cargo project

Use the [repository toolchain](../../rust-toolchain.toml) and copy the example into `src/main.rs`. A project beside a checkout named `bad_econ` needs one dependency.

```toml
[package]
name = "my_simulation"
version = "0.1.0"
edition = "2024"

[dependencies]
bad_econ_core = { path = "../bad_econ/crates/core" }
```

Inside this workspace use `bad_econ_core.workspace = true`.

## Writing rules

A struct defines a population. Fields can hold numbers (`u32`, `i32`, `u64`, `f32`), booleans, plain enums, `Vec2`, `Vec3` and links such as `Ref<Village>` or `Option<Ref<Village>>`. Initializers receive a zero-based row index. Supply row numbers for links.

A method with no return value runs once per selected entity. A read-only method returning a value defines a calculation. Keep file access, rendering and arbitrary Rust library calls in the host loop.

| Goal | Model code | Behavior |
| --- | --- | --- |
| Update the current row | `self.energy -= cost` | Later statements see the new value. |
| Read another population | `sites: &[Site]` | An invalid index fails the turn. |
| Contribute to another row | `sites[i].stock += amount` | Use a mutable slice. Contributions settle before dependent rules run. Direct assignment to a different row is rejected. |
| Compete for a link | `flock[i].hunter.claim()` | A seeded draw selects a winner. Read it in a subsequent rule. |
| Make a seeded choice | `self.random(0)` | The seed, day, rule, row and draw number determine the result. Use a different number for another draw. |
| Change the population | `self.spawn(Self { age: 0 })`, `self.despawn()` | Births precede removals at the turn boundary. New entities participate next turn. |

Conflicting rules follow declaration order. Lifecycle rules run after ordinary rules. Mark a parent link `#[cascade]` to remove children with their parent. Compaction can change row numbers. Mark `Farm` with `#[identified]` to add a persistent `stable_id`, then use `world.find::<Farm>(id)?` to locate it.

## Scheduling work

Days start at zero. Use `#[at(5)]` for one day or `#[every(3, starting = 2)]` for days 2, 5, 8 and so on.

| Need | Declaration | How to use it |
| --- | --- | --- |
| One deadline per row | `#[timer] pub launch: u32` | Initialize to zero. `self.launch.schedule(3)` replaces the deadline. `#[when(launch)]` clears it before running. |
| Several deadlines | `#[queue] pub arrivals: [u32; 4]` | `schedule` fills a free slot. The handler runs once per due slot. Overflow rolls back the turn. |
| Deadlines with payloads | `#[queue] pub freight: [Scheduled<u64>; 3]` | Call `schedule(delay, cargo)` and read `payload()` in the handler. |
| Structured messages | `#[event]` on a population | Call `self.send(delay, message)` and receive with `#[on(recipient)]`. A delay of zero or one delivers next turn. |
| Respond to a change | `#[when_changed(station.cost)]` | Run on the first visit and when the value through the link changes. |

Use `cancel()` to clear a timer. A zero-delay timer fires at the next invocation of its handler, potentially in the same turn. For jobs with their own lifecycle, see [Shipyard](examples/shipyard.rs).

## Searching and summarizing collections

Start with `rows.iter()`, a half-open `u32` range, or `rows.related(|row| row.owner)` for rows pointing to the current entity through a required reference. Chain lazy adapters such as `filter`, `map`, `take` and `skip`. Keep predicates and scores free of side effects.

In [Colony](examples/colony.rs), each depot finds its least charged rover. The result carries the original row index.

```rust
let next = rovers.iter()
    .filter(|r| r.base.row() == self.index())
    .min_by(|r| r.batteries);
if next.found() {
    self.batteries.transfer(&mut rovers[next.index].batteries, self.batteries);
}
```

### Ranking and grouping

| Operation | Example |
| --- | --- |
| Count or sum | `rows.iter().filter(\|r\| r.ready).count()`, `rows.iter().map(\|r\| r.stock).sum::<u64>()` |
| Select one | `find`, `min_by`, `max_by`. Check `found()` before reading `index` or `key`. |
| Rank | `offers.iter().bottom_k_by(\|o\| o.price, 3)`. Read `count()` and `at(rank)`. Ties favor the lowest source index. |
| Group | `offers.iter().group_by(\|o\| o.item, ITEMS).min_by(\|o\| o.price)`. Read `at(item)`. |
| Combine sources | `join` follows a typed link, `join_by` matches keys and `zip` pairs positions up to the shorter length. |
| Distribute | `allocate(amount, total, \|row\| row.weight)` divides an integer amount using [cumulative shares](engine.md#exact-weighted-allocation). |

Use `for_each` for independent writes and ordered `for` loops when later iterations need earlier results. [Irrigation](examples/irrigation.rs) combines a structured reduction with exact distribution.

## Model rules and engine decisions

Declare inputs with `#[settings]`. Supply them through `game.parameters(...)` and replace them before a turn with `world.tune(...)`. Run several turns with `world.run(20)?`. Use `let save = world.checkpoint()?;` to save the population, seed and time. Restore with `world.restore(&save)?` and replay the same settings and inputs to reproduce choices.

### Resource accounting

Mark every store of a quantity with `#[conserved(grain)]`. Each turn checks that opening stock plus production equals closing stock plus consumption. Pair `produce` and `consume` with matching `#[produced(grain)]` and `#[consumed(grain)]` counters on the same entity. Counters use the stock's integer width and reset each turn.

Use `transfer` between stores of the same quantity. For an exchange, place requirements and transfers inside `self.transaction(|| { ... })`. A failed reservation or unmet requirement moves nothing. Incoming credits cannot fund the same transaction's debits. Use `batch_transaction` to serve several buyers from remaining stock or `batch_lots` for partial fills. See [Shipyard](examples/shipyard.rs) and the [economy ledger](../world/conservation.md).

### Following changes through a model

The engine can skip a pure assignment when its inputs and output are unchanged. It can follow links to refresh affected rows or maintain filtered totals by difference. A daily action such as incrementing a counter still runs. Use `#[when_changed(sum(Ticket.station.price, active))]` to react to a station's total for active tickets. See [Microgrid](examples/microgrid.rs) and [Metering](examples/metering.rs).

### Reading results

Use `#[observe(stores)]` for a total. For a view, select just the fields the game needs. This example assumes an identified `Station` with a `passengers` field.

```rust
use bad_econ_core::model::projection;

let display = projection!(Station, |stable_id, passengers| (stable_id, passengers));
let pending = display.request(&world, 0..1)?;
world.advance()?;
let previous = pending.wait()?;
```

The snapshot captures the requested range before the turn. `read` returns stored values, `evaluate` refreshes required derived fields without advancing time, and `changed_rows` downloads differences in row order.

For rendering, `frame(&world)?` uses the `#[visible]` field when present. Access the buffer through `frame.metal()?` or `frame.wgpu()?`. Respect its offset, synchronize across queues and retain the frame until drawing finishes.

## Spatial and road searches

Use `self.neighbors()` on a grid or a position marked `#[sight(1.0)]` with `nearby`, `nearest` or `in_region`. Small graph queries include `shortest_path`, `reachable`, `component` and `max_flow`. For repeated routes, [Network](src/model/network.rs) caches search trees by origin.

## Named rules for larger games

Use free `#[model]` functions to register rules across crates. The first entity reference selects the population. The function name identifies the rule for scheduling, diagnostics and seeded draws.

```rust
use bad_econ_core::{model, table, world::WorldBuilder};
use bad_econ_core::model::prelude::*;

#[table]
pub struct Camp {
    supplies: u32,
    population: u32,
}

#[calculation]
fn ration(supplies: u32, people: u32) -> u32 {
    min(supplies, people)
}

#[model]
fn eat(camp: &mut Camp) {
    camp.supplies -= ration(camp.supplies, camp.population);
}

fn camps() -> WorldBuilder {
    let mut game = WorldBuilder::default();
    game.populate::<Camp>(10, |rows, i| {
        rows.set_supplies(i, 50);
        rows.set_population(i, 4);
    }).step(eat);
    game
}
```

Use `items.at(id)` for an opening snapshot and `items.edit(id)` for checked writes. Competing writes to the same cell raise `DoubleClaim`. A rule can take `At<Good>` to run per key. See [offer selection](../markets/src/market/rivals.rs) for a production rule.

### Sharing work across ranked records

Use `Ranks<K>` for 2–16 fixed ranks in one row. Each rank calls `sum` and `allocate` in the same order. Use `once` inside `query` for a shared write. See [savings settlement](../../examples/distributed-wallets.md).

## Examples

From the repository root, run `cargo run --release --locked -p bad_econ_core --example village`. Other examples cover [grid updates](examples/life.rs), [water flow](examples/groundwater.rs), [flocking](examples/flock.rs), [competing claims](examples/savanna.rs) and [epidemics](examples/epidemic.rs). Use [the execution plan](engine.md#inspect-a-run) to investigate unexpected results.
