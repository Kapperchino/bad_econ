# Building a game simulation

Write the state as structs and the rules as methods inside `#[model]`. The engine generates the storage, schedules the rules and runs them on the GPU. Your game loop supplies input and decides when to advance the world, draw a frame or save a checkpoint.

## A complete turn

This model runs a farm for each of 10,000 households. Each turn, a farm with spare grain sends one unit to its village. Many farms can contribute to the same village.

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
                self.grain -= 1;
                villages[self.home as usize].stores += 1;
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

The engine sums contributions at each destination and checks that the combined amount of grain stays at 50,000. The game can read just the requested totals from the turn report. `entities` downloads the full population into a `Vec` of the original structs, which is useful when the renderer needs individual positions or the player opens a detailed view.

## Examples

Run these commands from the repository root.

| Example | Game mechanics | Command |
| --- | --- | --- |
| [Village](examples/village.rs) | Farm levies, shared stores, weather and periodic distribution | `cargo run --locked --profile gpu -p bad_econ_core --example village` |
| [Life](examples/life.rs) | Simultaneous updates on a wrapping grid | `cargo run --locked --profile gpu -p bad_econ_core --example life -- 128` |
| [Groundwater](examples/groundwater.rs) | Integer water flow, conservation and daily totals | `cargo run --locked --profile gpu -p bad_econ_core --example groundwater` |
| [Flock](examples/flock.rs) | Local searches, motion and steering | `cargo run --locked --profile gpu -p bad_econ_core --example flock -- 4096` |
| [Savanna](examples/savanna.rs) | Predator–prey simulation using the lower-level interface for competing claims | `cargo run --locked --profile gpu -p bad_econ_core --example savanna -- 128` |

## Writing rules

Each ordinary struct in a model defines an entity type. Use named fields with `bool`, `u32`, `i32`, `u64`, `f32`, `Vec2` or `Vec3`. Use `create` to set the initial population, or `grid(LatticeShape::new(width, height), ...)` for a grid. The initializer receives a zero-based index.

A method with no return value defines a rule. The scheduler applies it to each entity of that type. Use `&mut self` to change the entity. A method taking `&self` and returning a value is a calculation you can call from a rule, such as `self.share(due)` in Village. Keep such calculations local to the entity and their explicit arguments.

| Need | Model code | Behavior |
| --- | --- | --- |
| Update the current entity | `self.energy -= cost;` | Subsequent statements see the updated field. |
| Read another population | `sites: &[Site]` and `sites[i].weight` | The engine checks the index. An invalid read fails the turn. |
| Send resources | `sites: &mut [Site]` and `sites[i].stock += amount;` | All contributions are summed before a dependent rule runs. Direct assignment to another entity is rejected. |
| Find grid neighbors | `for other in self.neighbors()` | Read the eight surrounding cells as they were when the rule began. |
| Find nearby entities | `for other in self.nearby(self.position, radius)` | Mark the position with `#[sight(1.0)]`. The loop skips the current entity and provides `other.offset()` and `other.distance_squared()`. |
| Make a seeded choice | `self.random(0) < probability` | The draw depends on seed, turn, rule, entity index and draw number. Change the number for a separate draw. |
| Read time and position | `self.day()` and `self.index()` | Both start at zero. Entity indices can change when entities leave. |
| Run periodically | `#[every(3)]` | The rule runs on the first turn and then every third turn. |
| Create an entity | `self.spawn(Self { age: 0, seeds: 1 });` | Supply an entity literal with all fields. A rule can spawn another type from the same model. |
| Remove an entity | `self.despawn();` | The engine compacts the population at the turn boundary. |

The scheduler respects declaration order for conflicting rules and can combine independent work. Methods containing a spawn or removal run after ordinary rules. Each such method can issue one spawn or removal per source entity, outside loops. New entities join the next turn. Use `self.day()` for timing inside these methods. See the [grove example and replay test](src/model/tests.rs).

## Model rules and engine decisions

Declare a `#[settings]` struct in the model. Add it as a method parameter wherever a rule needs it. Set the initial value with `game.parameters(...)` before opening the world. For example, a player action can change the weather in [Village](examples/village.rs) with `world.tune(harvest::Season { rain: 0.8 })` before the next `world.advance()?`.

- Use `world.run(20)?` to simulate several turns between frames. One engine day is one game turn of whatever duration the model assigns.
- Use `#[observe(food)]` to read a sum as `turn.metrics["food"]`. Each observation name belongs to one field.
- Use `#[conserved(food)]` on every store of a resource. The engine checks the opening total plus production against the closing total plus consumption. Fields marked `#[produced(food)]` and `#[consumed(food)]` are counters that reset at the start of every turn. Totals support unsigned integer and boolean fields.
- Use `let save = world.checkpoint()?;` and `world.restore(&save)?;` to restore population state, seed and time. Keep the player's settings and input history alongside the save. Replaying the same inputs reproduces the same choices.

## A separate Cargo project

The model API needs a single direct dependency. For a project beside a checkout named `bad_econ`, copy the complete turn above to `src/main.rs` and use the manifest below. Cargo reads patches from the consumer's workspace root. Keep the five patched dependencies in sync with the [engine's manifest](../../Cargo.toml) and use the [repository's Rust toolchain](../../rust-toolchain.toml).

```toml
[package]
name = "my_simulation"
version = "0.1.0"
edition = "2024"

[dependencies]
bad_econ_core = { path = "../bad_econ/crates/core" }

[patch.crates-io]
cubecl-common = { path = "../bad_econ/vendor/cubecl-common" }
cubecl-cpp = { path = "../bad_econ/vendor/cubecl-cpp" }
cubecl-opt = { path = "../bad_econ/vendor/cubecl-opt" }
cubecl-metal = { path = "../bad_econ/vendor/cubecl-metal" }
cubecl-wgpu = { path = "../bad_econ/vendor/cubecl-wgpu" }
```

Run `cargo run --release`. Inside this workspace, use `bad_econ_core.workspace = true` in the new crate's dependencies.

## What the engine compiles

The [model compiler](../macros/src/model.rs) translates the methods into the same table and system operations used by the economy. Rule bodies support scalar and vector arithmetic, field access, branches, loops and model calculations. Keep file access, allocation, strings, rendering and arbitrary library calls in the surrounding Rust game loop. Use the lower-level `#[table]` and `#[system]` interface for operations such as exclusive claims, custom sorted pipelines and specialized settlement protocols. That interface also uses `bad_econ_compute` and `cubecl` directly.

The [planner](src/filter.rs) can pack qualifying entities for expensive conditional updates. It can also [split a rule](../../examples/metal-replay.md#automatic-kernel-splitting) that updates every entity and ends in an expensive `if`. When the access checks and cost estimate allow a split, the first pass saves qualifying indices and intermediate values. The second pass uses the original indices for table access and random draws. Give locals used in both passes explicit scalar types, such as `let initial: u64 = self.surface;`. Unsupported captures and lane-dependent operations keep the original rule in one pass.

The generic arithmetic proofs in `#[proven]` and [column policies](src/policy.rs) are available by default. The economy enables the `economy-ledger` feature for its own `#[balanced]` checks.
