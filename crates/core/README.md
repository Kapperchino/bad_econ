# Building a game simulation

See [Engine optimization and coverage](engine.md) for the 38 engine capabilities, their limits and how to inspect a decision on your GPU.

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

The engine sums contributions at each destination and checks that the combined amount of grain stays at 50,000. The game can read just the requested totals from the turn report. `entities` downloads the full population into a `Vec` of the original structs, which is useful when the renderer needs individual positions or the player opens a detailed view.

## Examples

Run these commands from the repository root.

| Example | Game mechanics | Command |
| --- | --- | --- |
| [Shipyard](examples/shipyard.rs) | Buy kits from shared warehouses, queue construction and launch ships on their due dates | `cargo run --locked --profile gpu -p bad_econ_core --example shipyard` |
| [Metering](examples/metering.rs) | Time one changed reading per day across a million meters | `cargo run --release --locked -p bad_econ_core --example metering` |
| [Microgrid](examples/microgrid.rs) | Install solar panels in pairs and recalculate local power after a storm or a change in demand | `cargo run --locked --profile gpu -p bad_econ_core --example microgrid` |
| [Irrigation](examples/irrigation.rs) | Distribute a finite water supply among plots by demand and account for every unit | `cargo run --locked --profile gpu -p bad_econ_core --example irrigation` |
| [Colony](examples/colony.rs) | Convert ore into batteries and supply the rover with the lowest charge at each depot | `cargo run --locked --profile gpu -p bad_econ_core --example colony` |
| [Village](examples/village.rs) | Farm levies, shared stores, weather and periodic distribution | `cargo run --locked --profile gpu -p bad_econ_core --example village` |
| [Life](examples/life.rs) | Simultaneous updates on a wrapping grid | `cargo run --locked --profile gpu -p bad_econ_core --example life -- 128` |
| [Groundwater](examples/groundwater.rs) | Integer water flow, conservation and daily totals | `cargo run --locked --profile gpu -p bad_econ_core --example groundwater` |
| [Flock](examples/flock.rs) | Local searches, motion and steering | `cargo run --locked --profile gpu -p bad_econ_core --example flock -- 4096` |
| [Savanna](examples/savanna.rs) | Competing claims, grazing, hunting, births and deaths | `cargo run --locked --profile gpu -p bad_econ_core --example savanna -- 128` |
| [Epidemic](examples/epidemic.rs) | Movement, exposure, health states and a census | `cargo run --locked --profile gpu -p bad_econ_core --example epidemic -- 10000` |

## Writing rules

Each ordinary struct in a model defines an entity type. Use named fields with `bool`, `u32`, `i32`, `u64`, `f32`, `Vec2` or `Vec3`. An enum of plain variants defines a state column. A link to another population is a `Ref<T>` or `Option<Ref<T>>`. When creating entities and reading them back, these fields hold a row number or an optional row number. Use `create` to set the initial population, or `grid(LatticeShape::new(width, height), ...)` for a grid. The initializer receives a zero-based index.

A method with no return value defines a rule. The scheduler applies it to each entity of that type. Use `&mut self` to change the entity. A method taking `&self` and returning a value is a calculation you can call from a rule, such as `self.share(due)` in Village. Read-only calculations can also take entity slices. The compiler inlines these helpers into a calling rule when the helper takes only slices after the receiver. Pass the calling rule’s slice parameters by name.

| Need | Model code | Behavior |
| --- | --- | --- |
| Update the current entity | `self.energy -= cost;` | Subsequent statements see the updated field. |
| Read another population | `sites: &[Site]` and `sites[i].weight` | The engine checks the index. An invalid read fails the turn. |
| Send resources | `sites: &mut [Site]` and `sites[i].stock += amount;` | All contributions are summed before a dependent rule runs. Direct assignment to another entity is rejected. |
| Transfer a conserved amount | `self.cash.transfer(&mut banks[i].balance, amount);` | The compiler checks that both fields conserve the same quantity. The engine evaluates the destination and amount once before making the debit. |
| Produce or consume stock | `self.batteries.produce(3);` or `self.ore.consume(2);` | Change the conserved stock and its matching production or consumption counter by the same amount. |
| Claim an available link | `flock[i].hunter.claim();` | The engine chooses a winner with a deterministic draw among claimants. Read the result in a subsequent rule. |
| Look up a grid cell | `let i = land.cell(x, y);` | Use the result to read or contribute to a cell in another population. |
| Find grid neighbors | `for other in self.neighbors()` | Read the eight surrounding cells as they were when the rule began. |
| Find nearby entities | `for other in self.nearby(self.position, radius)` | Mark the position with `#[sight(1.0)]`. The loop skips the current entity and provides `other.offset()` and `other.distance_squared()`. |
| Make a seeded choice | `self.random(0) < probability` | The draw depends on seed, turn, rule, entity index and draw number. Change the number for a separate draw. |
| Read time and position | `self.day()` and `self.index()` | Both start at zero. Entity indices can change when entities leave. |
| Exchange several resources | `let funded = self.transaction(...);` | Check all requirements and reservations together. The result tells the rule whether the trade succeeded. |
| Run once | `#[at(5)]` | Run on zero-based day 5. |
| Start a recurring rule later | `#[every(3, starting = 2)]` | Run on days 2, 5, 8 and so on. |
| Schedule per entity | `self.launch.schedule(3);` | A rule marked `#[when(launch)]` consumes the timer three days later. |
| Run periodically | `#[every(3)]` | The rule runs on the first turn and then every third turn. |
| Create an entity | `self.spawn(Self { age: 0, seeds: 1 });` | Supply an entity literal with all fields. A rule can spawn another type from the same model. |
| Remove an entity | `self.despawn();` | The engine compacts the population at the turn boundary. |

The scheduler respects declaration order for conflicting rules and can combine independent work. Methods containing a spawn or removal run after ordinary rules. An immutable method can emit several spawns and a removal under different conditions. The compiler splits read-only local bindings, nested `if` and `else` branches and separate event sites into individual updates. The compiler gives each event its own stream. Split branches share the original method’s seeded draws, so a random choice between two spawns still selects exactly one. All events see the original population, then births are applied in statement order before removals. A mutable method can emit several events and finish with direct writes to its own fields. The final emission applies the writes once. A half-open loop with literal bounds can emit up to 64 events per expansion. For example, `for offset in 0u32..3u32 { self.spawn(Part { serial: self.stock - offset }); }` can be followed by `self.stock -= 3;` inside a stock check. Use a population for runtime-sized batches. New entities join the next turn. Use `#[when(timer)]` or `self.day()` for timing inside these methods. See the [grove example and replay test](src/model/tests.rs).

Use `#[cascade]` on a `Ref<Parent>` or `Option<Ref<Parent>>` to remove the child when its parent disappears. Cascades continue through dependent populations and preserve references to surviving rows. The compiler rejects cycles in these declarations.

## Scheduling work

Use `#[at(day)]` or `#[every(interval, starting = day)]` for a whole update rule. Days start at zero, and the interval must be positive. A skipped rule costs no GPU dispatch.

To let entities start work at different times, declare a `#[timer]` field of type `u32` and initialize it to zero. Calling `self.launch.schedule(delay)` replaces the deadline. Calling `self.launch.cancel()` clears it. The stored value is the due day plus one, which matches the day number on a turn report. Zero means idle. A deadline that cannot fit fails the turn.

A `#[when(launch)]` method takes `&mut self`. It runs when the timer is due or overdue and clears it before executing the body, so the handler can schedule another event. A zero delay fires at the next invocation of that handler, which can be later in the same turn. Give independent events separate fields. For a construction or delivery queue, store each job as an entity with its own timer, payload and links. The [Shipyard](examples/shipyard.rs) uses this pattern for projects. Checkpoints and rollback include pending work.

Use `#[when_changed(cost)]` on a mutable rule to react on each row’s first visit and subsequently only when its cost differs from the previous visit. Watch an integer or boolean field. The engine stores that value before running the body, so changes made by the handler are visible on the following visit. Use `#[when_changed(station.cost)]` to watch a field through a `Ref<Station>`. The handler compares values, so reassignment to another station with the same cost does not trigger it.

A watch can follow multiple required links. For example, `#[when_changed(city.region.rate)]` on a home watches its region's rate. The engine walks the reverse indexes on the GPU to find the affected cities and homes. Use `#[when_changed(sum(Ticket.station.price))]` on a station to watch the sum of prices of tickets pointing to it. The compiler infers the ticket slice and relationship index. The sum accepts unsigned integers and booleans, accumulates into a checked `u64` and starts at zero for an empty group. Multiple affected tickets queue their station once.

Combine dependencies in one rule with `#[when_changed(cost, sum(Ticket.station.price, active))]`. Here `active` must be a boolean on `Ticket`. A change to either the price or the filter can affect the sum. Each dependency tracks edits separately. The GPU adds affected rows to one shared list, suppresses duplicates and compares the current values with the previous visit. A change of relationship layout requires a full comparison. If the same field is reached along incompatible paths the compiler uses a full comparison as well.

In [Microgrid](examples/microgrid.rs), a storm and a demand increase happen on the same day. Each island updates its supply once that day. Only the island hit by the storm needs another update when its panels reconnect. The printed dispatch counts show when each island recalculated its supply.

The compiler records writes to watched fields on the GPU. Multiple writes to a row occupy one slot per subscription. The next handler can use that list directly or expand it through the reverse relationship index. The handler checks the final value against its last observation, so writing and then restoring the original value has no effect. The first visit, a change in relationship layout, a restore or an untracked write can require a full pass. The dispatch count accounts for the number of lanes working on each selected row.

### Several deadlines per entity

Use `#[queue] pub arrivals: [u32; 4]` for up to four pending deadlines handled by the same method. Initialize it with `[0; 4]`. Each `self.arrivals.schedule(delay)` fills a free slot. Read `self.arrivals.pending()` for the number waiting, or use `self.arrivals.cancel()` to clear all slots. The host array exposes the same one-based due days as individual timers.

A `#[when(arrivals)]` rule clears all currently due slots and runs once per expired deadline. The handler can enqueue new work, including a zero-delay event, without reentering itself during that drain. An overfull queue raises `SeatsExhausted` and rolls back the turn. Use separate job entities for distinct payloads or for jobs that spawn or remove entities. See the [queue and replay scenarios](src/model/tests/timing.rs).

Use `#[queue] pub freight: [Scheduled<u64>; 3]` to carry an integer with each deadline. The supported payloads are `u32`, `i32` and `u64`. Initialize an empty queue with `[Scheduled::default(); 3]`. Call `self.freight.schedule(delay, cargo)`, read `self.freight.payload()` in the corresponding `#[when(freight)]` handler, and cancel pending events with `self.freight.cancel(cargo)`. The handler processes a snapshot of due events in slot order. Cancellation and rescheduling inside it affect the next drain. For a variable number of jobs, use a job population with its own timer and a link to the recipient.

### Structured messages

Use an `#[event]` population for a queue that grows as senders create messages. The event can carry ordinary model fields and typed references. A delay of zero or one delivers on the next turn. Larger delays count from the sending turn. The engine adds `deliver_on` and `cancelled` fields, so leave those names free.

```rust
use bad_econ_core::model::model;

#[model]
mod deliveries {
    #[event]
    pub struct Shipment {
        pub recipient: Ref<Port>,
        pub cargo: u64,
        pub order: u32,
    }

    pub struct Fleet {
        pub destination: Ref<Port>,
    }

    pub struct Port {
        pub inventory: u64,
    }

    impl Fleet {
        fn sail(&self) {
            self.send(2u32, Shipment {
                recipient: self.destination,
                cargo: 40u64,
                order: self.index(),
            });
        }
    }

    impl Shipment {
        fn recall(&mut self) {
            if self.order == 3 {
                self.cancelled = true;
            }
        }
    }

    impl Port {
        #[on(recipient)]
        fn unload(&mut self, shipment: Shipment) {
            self.inventory += shipment.cargo;
        }
    }
}
```

Declare cancellation rules before the receivers that should see them. Every subscribed method sees the due, uncancelled messages for its recipient. The engine removes expired and cancelled messages at the lifecycle boundary and includes outstanding deliveries in checkpoints. Each send site uses the same restrictions as a spawn. To send several messages from a row, use separate statements in a read-only method, optionally inside different read-only guards.

## Searching and summarizing collections

In [Colony](examples/colony.rs), each depot chooses one of its own rovers. A `Ref<Depot>` links each rover to its base. The query returns the original rover index so the depot can use it directly for the transfer.

```rust
use bad_econ_core::model::model;

#[model]
mod supply {
    pub struct Depot {
        #[conserved(charge)]
        pub batteries: u32,
    }

    pub struct Rover {
        pub base: Ref<Depot>,
        #[conserved(charge)]
        pub batteries: u32,
    }

    impl Depot {
        fn supply(&mut self, rovers: &mut [Rover]) {
            let next = rovers.iter()
                .filter(|r| r.base.row() == self.index())
                .min_by(|r| r.batteries);
            if next.found() {
                self.batteries.transfer(&mut rovers[next.index].batteries, self.batteries);
            }
        }
    }
}
```

### Lazy iterators

Start with `rows.iter()` for an entity slice, packed list or sparse list, or use a half-open `u32` range. A named iterator describes a computation. It visits no rows until a consumer such as `sum`, `find`, `for_each` or a `for` loop requests them. An immutable iterator can feed several consumers. Each starts at the beginning. The compiler can share a traversal and identical maps and filters between consecutive independent reductions. A branch that never consumes the iterator does no work on its rows.

```rust
use bad_econ_core::model::model;

#[model]
mod dispatch {
    pub struct Vehicle {
        pub ready: bool,
        pub capacity: u32,
    }

    pub struct Depot {
        pub limit: u32,
        pub seats: u32,
        pub backup: u32,
    }

    impl Depot {
        fn inspect(&mut self, vehicles: &[Vehicle]) {
            let ready = vehicles.iter().filter(|v| v.ready);
            let seats = ready.map(|v| v.capacity).take(self.limit).sum::<u32>();
            let mut available = ready.skip(self.limit);
            let backup = available.next();
            self.seats = seats;
            self.backup = backup.index_or(u32::MAX);
        }
    }
}
```

- Chain `map`, `filter` and `filter_map` in evaluation order. A rejected row never reaches later adapters. Keep predicates, keys and mapped calculations free of writes.
- `take(n)` and `skip(n)` count the elements reaching that stage. `take(0)` visits no elements. `take_while(test)` stops on the first failed test. `skip_while(test)` includes that first failing element and stops testing the remaining ones.
- `first()`, `last()`, `next()`, `nth(n)` and `find(test)` return a match with the original index. `last()` consumes the remaining iterator in order. `nth(0)` selects the next element. With `let mut`, the cursor remembers its position and adapter state across calls, including exhaustion. Inspect the source row via the returned index.
- On dense collections, ranges, sorted views and indexed relationships, the compiler can resolve `first()`, `last()`, `nth(n)` and `count()` directly through any sequence of `skip` and `take`. For example, `offers.iter().skip(start).take(limit).last()` checks the bounds and returns the original row index or an absent match. A count alone can skip sorting by a direct column or pair of columns. Look for `direct lookup` in the execution plan.
- Ungrouped `find`, `any` and `all` stop as soon as the result is known. They use ordered traversal, so a later row cannot cause a fault in an unused predicate. A grouped query still needs to discover each row's group. Global sorting and allocation require their complete input when consumed.

### Reductions

- **Count** with `.filter(|r| r.ready).count()` for a `u32` result.
- **Sum** with `.map(|r| r.stock).sum::<u64>()`. The checked total uses the same width as the mapped values, either `u32` or `u64`.
- **Check a condition** with `.any(|r| r.ready)` or `.all(|r| r.ready)`. Empty inputs give false for `any` and true for `all`.
- **Find the first match** with `.find(|r| r.ready)`.
- **Choose a minimum or maximum** with `.min_by(|r| r.cost)`, `.max_by(|r| r.score)`, `.map(|r| r.cost).min()` or `.map(|r| r.score).max()`. `min_by_key` and `max_by_key` accept the same key closures as `min_by` and `max_by`. Keys are `u32`. The lowest original index wins ties.
- **Skip expensive scores** with `.min_by_bounded(|r| r.base_cost, |r| delivered_cost(r))`. Both closures return `u32`. The first must give a lower bound on the second for every candidate. For example, a base cost is a valid bound when delivery only adds nonnegative charges and the sum cannot wrap. Each lane scores its first candidate and skips later scores whose bounds cannot beat its current minimum. The result uses the same empty and tie rules as `min_by`. Keep both closures read-only. The engine cannot check a bound for a skipped score.
- **Select per group** with `.group_by(|r| r.item, ITEMS).min_by(|r| r.price)`. Use `winners.at(item)` for a match.
- **Total per group** with `.group_by(|r| r.item, ITEMS).map(|r| r.units).sum::<u64>()`. Use `totals.at(item)` for a `u64` total. Grouped `count()` also returns `u64` per item.

Selections return a match. Check `found()` before reading `index` or `key`, or use `index_or(fallback)` and `key_or(fallback)`. A range passes its actual values to the closure and reports indices relative to its start. Group counts are positive compile-time constants. A row with a key outside `0..ITEMS` or a sum that overflows fails the turn. The engine restores the previous state.

The compiler can share one traversal between independent queries over the same source. If you repeat a count, sum, minimum or maximum, it can reuse the first result across other simple reductions and immutable calculations. This works when the source, filters, maps, reduction and captured values agree, even if the closure parameters have different names. Rebinding a captured value, writing state or calling an unknown function can end reuse. A query that needs an earlier result runs after that result is ready. The engine distributes eligible searches across lanes and performs dependent writes once. It can also execute a query serially inside a rule with earlier writes. In inline models, compare a required reference with the current row in the first filter, as in `r.base.row() == self.index()`. The engine can use the relationship index in either operand order. You can combine the comparison with a boolean field such as `r.active` using `&&` in either order. Changing a link invalidates the index. Further filters run on the matching rows.

### Ordinary loops

In a model rule, put a mutable accumulator directly before a loop. For example, the following rule counts unfinished jobs at each site. The compiler can use the relationship index and fuse independent reductions over the same rows.

```rust
use bad_econ_core::model::model;

#[model]
mod building {
    pub struct Site {
        pub remaining: u32,
    }

    pub struct Job {
        pub site: Ref<Site>,
        pub finished: bool,
    }

    impl Site {
        fn survey(&mut self, jobs: &[Job]) {
            let mut remaining = 0u32;
            for job in jobs {
                if job.site.row() == self.index() {
                    if !job.finished {
                        remaining += 1;
                    }
                }
            }
            self.remaining = remaining;
        }
    }
}
```

The compiler recognizes zero-based `u32` and `u64` additions, `max` from `0u32`, `min` from `u32::MAX` and boolean searches such as setting a flag from false to true under a condition. Use a slice, an iterator over rows, or a half-open `u32` range. The body can wrap a single update in read-only filters. Ordinary integer accumulation keeps its original wrapping behavior. Use an explicit `.sum::<u32>()` or `.sum::<u64>()` for checked arithmetic. Loops with a running dependency such as `code = code * 10 + digit` keep source order. Ordinary loops inside calculations retain the calculation's calling convention.

### Ranking and grouping

For an entire population, use `let by_price = offers.iter().sort_by_key(|o| o.price);` and consume the sorted view with `for`, `fold`, `take` or another consumer. Use a direct `u32`, `i32` or `u64` column, or a pair of these columns such as `sort_by_key(|o| (o.priority, o.price))`. The first column takes precedence. A write to either column invalidates the ordering. The engine builds a reusable GPU index with stable original-row ties and invalidates it on writes. This path has no per-rule candidate limit. On a direct slice iterator, an integer expression such as `sort_by_key(|o| o.price * o.units)` generates a derived key column and a rule to populate it before use. Computed keys default to `u32`. Use an outer `as i32` or `as u64` cast for another width. Supported expressions use only the row’s fields, integer literals, integer casts, addition, subtraction, multiplication and bitwise AND, OR or XOR. The bounded selectors below can use other calculations.

- Use `.top_k_by(|p| p.score, 3)` for the three highest scores or `.bottom_k_by(|p| p.cost, 3)` for the lowest costs. Use `.sorted_by(|p| p.cost, LIMIT)` for all matches in ascending order. Sorting more than `LIMIT` matches fails the turn with `SeatsExhausted`.
- All three return ranked matches. Read `ranked.count()` for the number retained and `ranked.at(0)` for the best. Ties use the lowest source index. Missing positions have `found() == false`. Keys are `u32`. Use small positive compile-time limits because the engine keeps that many candidates per lane.
- Use `.distinct_by(|p| p.team.row(), TEAMS)` for the first row of each key. `result.at(team)` is that team's match and `result.count()` counts occupied keys. Keys must fit in `0..TEAMS`.
- Use `.partition(|p| p.ready).count()` to count both sets at once. `totals.at(0)` counts false and `totals.at(1)` counts true. Partition and `group_by` both support `find`, `any`, `all`, `min_by`, `max_by`, `count` and mapped `sum::<u64>()`. Empty groups give false for `any`, true for `all` and an absent match for `find`.

A global search such as `bids.iter().filter(|b| b.supply > 0).min_by_key(|b| b.price)` can share the best bids across all consumers. The [ranking pass](../macros/src/model/query/ranking.rs) recognizes a direct `u32` key in another population, optionally filtered by a boolean field or a nonzero `u32` field. It supports minima, maxima and the best or worst one to eight rows. The compiler chooses the largest compatible limit in the query block, so requesting the minimum before the bottom two can use one index. The GPU retains the winners of each block. The generated consumer reads its result directly from the root of the ranking tree, including the original row IDs and scores. A change to price or eligibility triggers a key check and repairs affected blocks. A change to an unrelated field preserves the index.

In an ordinary daily rule, filters and scores can themselves be calculations. For example, a desk can ask for the cheapest available quote and a backup.

```rust
let eligible = quotes.iter().filter(|q| q.open).filter(|q| q.available >= 2u32);
let best = eligible.min_by_key(|q| q.cost + q.fee);
let pair = eligible.bottom_k_by(|q| q.cost + q.fee, 2);
self.best = best.index_or(u32::MAX);
self.backup = pair.at(1).index_or(u32::MAX);
```

The engine tracks the eligibility and score of each quote separately. Changing availability can update a single eligibility flag. A change to the fee can refresh the score without recalculating eligibility. The index still checks for changes to winners and challengers. A condition such as `q.available > self.limit` can differ between desks and keeps its own traversal. See the [GPU search scenario](src/model/tests/collections.rs) for edits, an empty market and checkpoint restore.

For computed scores the compiler can sometimes prove that an inexpensive part of the calculation rules out a candidate. For instance, `(b.price & 65535u32) + (penalty & 255u32)` cannot overflow a word. When both terms are supported row expressions, the first can bound the minimum from below. A possible overflow prevents that rewrite. Use `world.execution_plan()?` to check for `incremental ranking` and `inferred score bound`.

### Combining inputs

Use `let pairs = orders.iter().join_by(offers.iter(), |o| o.item, |s| s.item);` for a many-to-many equality join. The right key is a single `u32` column. The engine indexes that column, finds each left key by binary search and streams matching right rows in original order. Duplicate keys produce every matching pair, and missing keys produce none. For example, `pairs.filter(|(o, s)| s.price <= o.limit).count()` counts affordable pairs. Left filters run before the lookup. A mutable cursor remembers both the left row and the next matching right row. Calling `next()` twice can return the same left index when two right rows match.

Use `semi_join_by` with the same arguments to select each left row with a match exactly once. Use `anti_join_by` to select each left row without a match. Both produce the original left row and avoid enumerating duplicate matches.

Use `rows.iter().flat_map(|row| 0u32..row.count)` to expand each row into a variable-length integer range. Subsequent filters, maps and consumers receive the integers. A cursor can pause within a range. As with joins, the match index refers to the source row.

Use `left_join_by` with the same keys as `join_by` to retain every left row. The closure receives `(left, matched)`. Use `matched.found()` or `matched.index_or(fallback)` to handle a missing partner. A missing partner produces exactly one entry. Duplicate keys produce one entry per matching right row. Reversing the two inputs gives a right outer join.

Use `full_join_by` on two population iterators to keep unmatched rows from both sides. Both elements of the pair are matches with `found()` and `index_or(fallback)`. A left row appears once per matching right row, or once with an absent right match. Unmatched right rows follow in their original order. Use unsigned keys and put filters on the resulting pairs.

Use `(2u32..4u32).chain(7u32..9u32)` to traverse consecutive ranges. You can also concatenate collection iterators with matching element types. A nested expression such as `parents.iter().flat_map(|p| children.iter().filter(|c| c.key == p.key).map(|c| c.price))` visits the child collection in order for each parent. Nest additional `flat_map` calls inside the closure for deeper searches. Each level can filter and map values, capture prior rows and resume a cursor inside the innermost iterator. Prefer an indexed join for a large equality search.

Use `let entries = prices.collect::<[u32; 64]>();` to materialize a variable number of numeric values locally. Only the collected prefix is available from `entries.iter()`. Exceeding the capacity faults the turn. Keeping the iterator lazy avoids this storage when a single pass is enough.

For a runtime-sized collection inside an ordinary model update use `let amounts = sales.related(|sale| sale.shop).map(|sale| sale.price).collect::<Vec<u64>>();`. The engine stores the amounts on the GPU. Repeated calls to `amounts.iter()` reuse those values. Indexed groups share one buffer sized to the number of sales. Direct and sorted population iterators reserve a full source range per owner, so prefer a lazy reduction for large cross products. The buffer follows population growth, compaction and restore. Each owner fills its range on a single lane.

If the next statement consumes a collection exactly once with `sum`, `count`, `any` or `all`, the compiler can pass values straight to that consumer. Simple maps and filters can appear on either side of `collect`. This works for numeric arrays when a literal range fits their capacity, and for numeric vectors mapped from a population or relationship. Reading a packed index after filtering still requires the collection. The compiler also reuses scratch storage after the last iterator read of a vector when the next collection uses the same source and element type. Look for `one traversal`, `streamed`, `shared` and `reused vector slot` in `world.execution_plan()?` to see which choices applied.

You can also collect a mapped join, zip, concatenation or one level of population expansion into a `Vec`. For instance, `parents.iter().join_by(children.iter(), |p| p.key, |c| c.key).map(|(p, c)| p.index() + c.index()).collect::<Vec<u32>>()` keeps duplicate matches. The engine reserves space for all possible pairs per owner, plus space for unmatched rows on outer joins. Prefer a lazy consumer for a large join. Checked size and device limits protect the temporary allocation.

Use `events.iter().window_sum_by(8, 3, |event| event.group, |event| event.amount)` to emit a running sum for each event over its group's last three values, including the current one. The group and window capacities are positive compile-time constants. The group key is a zero-based `u32`, and the amount and running sum are `u64`. Groups can be interleaved. The same arguments work with `window_min_by`, `window_max_by`, `window_mean_by` and `window_lag_by`. The integer mean rounds down over the entries seen so far, up to the window width. Lag returns the value one window width earlier in the same group and returns zero until that value exists.

Use `players.iter().join(clubs.iter(), |p| p.club).max_by(|(p, c)| p.score * c.multiplier)` to follow a typed `Ref<Club>` for each player. This is a direct lookup per player. The match index identifies the player. Inside the closure, `p.index()` and `c.index()` address their respective populations. An invalid link fails the turn.

Use `orders.iter().zip(prices.iter()).map(|(order, price)| order.units * price.amount).sum::<u32>()` to combine two collections by position. The shorter collection sets the length. You can zip two ranges or a range and a collection. A sparse `Listed` source keeps its original slot positions and skips unoccupied slots. Use `Packed` when you need consecutive positions.

When zipping an indexed relationship with a range, each side keeps its own index. For example, `visitors.related(|v| v.place).zip(0u32..512u32)` pairs up to 512 visitors with positions starting at zero. In `.map(|(visitor, offset)| ...)`, `visitor.index()` gives the original visitor row and `offset` gives the position within that place.

Use `.filter_map(|x| if x.active { Some(x.stock) } else { None })` to compute a value only when the predicate holds. The compiler recognizes this conditional form, including a surrounding closure block. Use `.filter(...).map(...)` for separate predicate and mapping functions.

For a sparse range, `.candidates::<C>(&choices)` can precede `min_by`, `max_by`, their `_key` forms or `for_each`. The source implements `Candidates::next(start)` and returns the first eligible position at or after `start`, or the length when exhausted. The engine skips gaps on a single lane and splits the positions across lanes for a cooperative search. A tie keeps the earliest eligible position. See the [fuel search](../markets/src/households/consumption.rs) for an example with two offers per shop.

### Calculations that search a collection

Call free calculations inside an inline model directly. The compiler follows calls between those functions and supplies the query context and fault tracking. It does the same for local functions declared inside a named rule. Inside a `#[calculation]` implementation, calls to other methods on `self` inherit the caller’s context. A separately compiled calculation can be called directly from a model rule across a module or crate boundary. For assignments such as `self.balance = pricing::total(self.units);`, the engine checks the resolved function identity during GPU tracing. In an inline model it also follows explicit imports, aliases, immutable locals, calls on struct literals and arithmetic combining several results. The caller writes the result once. Short-circuit expressions and closures do not grant helpers a group automatically. Scalar calls and calls outside recognized uniform sites retain serial execution and fault attribution. An explicit `query(...)` selects the cooperative entry point when the caller can provide a uniform execution context. For free functions use the module-qualified path with this form.

```rust
use bad_econ_core::model::model;

#[model]
mod deliveries {
    pub struct Depot {
        pub trucks: u32,
        pub load: u64,
    }

    fn capacity(count: u32) -> u64 {
        (0u32..count).map(|i| 4u64 + (i % 3) as u64).sum::<u64>()
    }

    impl Depot {
        fn load_trucks(&mut self) {
            let room = capacity(self.trucks);
            self.load = room;
        }
    }
}
```

A calculation that only folds values in sequence needs no query context. Call it like any other calculation. For instance, `(2u32..5u32).fold(0u32, |total, digit| total * 10 + digit)` returns 234. An empty range returns the initial value. Use an ordered fold when reordering the inputs could change the result.

### Summaries and distribution

The [irrigation example](examples/irrigation.rs) first calculates how much water each canal's plots requested. It then divides the available supply in proportion to demand. A canal debits its reserve once after issuing the credits.

- **Structured reductions** use `.reduce(initial, |totals, row| { ... })` with a `#[value]` record marked `#[aggregate]`. Use zero for summed fields and maxima, and `u32::MAX` for minima. Each partial result starts with that identity. The engine sums `u32`, `u64` and `Ticks` fields and combines `#[minimum]` or `#[maximum]` fields as unsigned 32-bit keys. Use a wide enough accumulator for each partial result. The final merge checks overflow.
- **Independent updates** use `.for_each(|row| { ... })`. Write to the corresponding row or send contributions to another population. Do not depend on updates from other iterations. Use separate rules for a later read of the settled contributions.
- **Exclusive prefixes** use `.scan(|row| weight).for_each(|row, before| { ... })`. The first prefix is zero. Each later prefix is the sum of the preceding weights in source order.
- **Weighted shares** use `.allocate(amount, total_weight, |row| weight).for_each(|row, share| { ... })`. Supply `u64` amounts and weights. The sum of all weights can be a `u32` count or a `u64` total. The engine assigns the difference between consecutive rounded cumulative amounts. Zero-weight rows receive zero. With a positive matching total the shares add up to the supplied amount. Pass zero as the amount when all weights are zero.
- **Amounts with the same weights** can travel together. For example, `.allocate((water, grain), population, |v| v.residents as u64)` reads the weight once and uses a single cumulative weight for both water and grain shares, in that order. Each amount keeps its own rounding. Later closures receive one argument per share.
- **Dependent shares** can use earlier results. For example, a second `.allocate(cost, units, |row, share| share)` distributes the cost according to the units already assigned. Each closure takes the original element followed by the results of the earlier steps. Finish an ordered chain with `for_each` or `reduce`. Use a dense range, entity slice or packed list for ordered chains.

The [household checkout rules](../markets/src/market/posting.rs) use this API for purchases and shared payments. The [GPU regression cases](src/model/tests.rs) include partial groups, zero weights, unequal zip lengths, rollback and deterministic selection.

### Ordered distribution

Use a tuple pattern in a `for` loop when applying each share changes state needed by subsequent iterations. The engine runs consecutive scans and allocations in order, with no collective arguments in the calculation. See [household purchases](../world/src/purses/savings.rs) for one mapped input driving two dependent allocations.

For example, to split two supplies among three villages with equal populations, the following loop assigns water shares of 3, 3 and 4 and grain shares of 2, 2 and 3. Each share uses the same village count.

```rust
let supplies = (0u32..3u32).allocate((10u64, 7u64), 3u32, |_| 1u64);
for (village, water, grain) in supplies {
    self.deliver(village, water, grain);
}
```

When weights need to be calculated first, `distribute` compiles a preparation pass, a cached total and a settlement pass. This example shares a supply across an active prefix of eight slots. If the primary weights sum to zero, it divides the supply equally.

```rust
use bad_econ_core::model::model;

#[model]
mod supply {
    pub struct Depot {
        pub supply: u64,
        pub active: u32,
    }

    pub struct Slot {
        pub weight: u64,
        pub delivered: u64,
    }

    impl Depot {
        fn fill(&self, slots: &mut [Slot]) {
            let count = min(self.active, 8u32);
            let shares = (0u32..8u32)
                .take(count)
                .distribute(self.supply, |i| slots[i].weight)
                .or_else(count as u64, |_| 1u64);
            for (i, amount, _) in shares {
                slots[i].delivered += amount;
            }
        }
    }
}
```

A distribution with a literal or direct index weight, including a cast of the index, can use runtime range bounds when its fallback is also direct or absent. The engine reconstructs these weights as it distributes shares. For other weights use literal or `const` range bounds so the compiler can size the snapshot taken before the loop body changes any state. `take` sets the active length. The third loop binding is the original total, including zero when fallback weights were used. The fallback takes its total and a weight function and runs only for a zero primary total. Supply matching totals and use values whose intermediate arithmetic fits in `u64`. Rules check prefix and weight sums. Ordinary calculation helpers retain native integer arithmetic. See [basket delivery](../world/src/purses/cohorts.rs) for a prefix scan that feeds the weight function.

### Execution choices

The compiler plans queries before their first dispatch. It keeps ordered folds serial, expands short eligible ranges, combines compatible traversals and replaces eligible global rankings with direct reads of the winning rows and scores. It estimates the work of bounded queries from the source length, indexing cost, filter expressions, reduction and mapped calculations. For a zip it uses the shorter known bound.

For a population whose size can change, the compiler emits thresholds for that specific query. The launcher compares the current source length with those thresholds. For a reverse relationship it uses the average number of members per owner rounded up. A few rows stay on one lane. Larger searches can use a subgroup, and sufficiently expensive reductions can use a whole workgroup on a compatible device. Cooperative sparse-list scans and ordered commits use workgroups. The [station lookup](../freight/src/transport/railway/mod.rs) illustrates how a direct assignment can run on the writing row. Keep arbitrary side effects out of query expressions, including calls to helpers with hidden writes.

In a named rule the compiler recognizes a final range loop or conditional containing loops and delegated calculations, including a final write through a temporary row after a query. It inserts group synchronization for that write. For more complex sequences of related queries with shared control flow, use `query(|| { ... })`. Every participant follows the same decisions. Place a side effect that must occur once in `once(|| { ... })`. When a following iteration needs to see the writes, use `commit(|| { ... })` at a uniform point in the model rule. See [farm consolidation](../agents/src/property/enclosure.rs). For a named rule where each owner processes a group of members, `#[members(Basket)]` describes the member population. The planner uses the single-lane strategy when the member count is no greater than the owner count. [Individual and pooled shopping](../markets/src/market/purses.rs) now use one search rule. In a `#[calculation]` implementation, place `#[model]` on a named rule that takes a bundle as `&self`. The compiler supplies that bundle and follows calls to its other calculations. A typed local such as `let tree: RouteTree<'_> = RouteTree::of(...);` lets a rule resolve a guarded method call on a borrowed value. A calculation can forward its group to a method on the typed local immediately before its final expression. The engine checks the method identity during expansion. In inferred loops the compiler assigns posts through `Post<T>` and a final row settlement to one participant. See [broker commissions](../markets/src/market/exchange/brokerage.rs).

A rule can request `Draw<P>` with a named `Purpose` to get a reproducible random stream. Use `draw.word(index)` for a 32-bit integer or `draw.unit(index)` for a float in `[0, 1)`. When one rule visits several subjects, `draw.for_subject(subject, index)` and `draw.unit_for_subject(subject, index)` key the same operations to the supplied subject. For example, [research](../research/src/labs.rs) draws once per project even when a lab pursues several projects. The seed, day, rule, purpose, subject and draw index determine each result. Changing iteration order or workgroup width preserves it.

The optional attribute `#[draws_with(Standing, find_crowds)]` preserves a previous random stream when that table or its index is supplied. It keys draws to the simulation configuration independently of lane selection.

Inspect `world.execution_plan()?` immediately after opening the world to see the selected lane mode and the thresholds for size-dependent decisions. Growth, removals and restore can change the selection before the next dispatch. The engine uses the current shape and device capabilities. It needs no timing trials, sampling turns or saved performance measurements. `bad_econ_core::world::Profile::of(&mut world, days)?` remains available for explicit diagnostics. The [GPU scenario](src/model/tests/engine.rs) follows the same query from 65,536 members to 512 to 8 and back after a restore.

The engine compiles each selected GPU kernel on first use. On native Metal, [the Naga backend](../shader/README.md) generates shaders for selected engine operations, model functions and model methods. Eligible model rules share a [typed program](../ir/src/row.rs) between scheduling and shader generation. The engine can fuse writes to the same rows, including keyed updates, and read a related table through a direct reference. The [general kernel compiler](../macros/src/kernel) lowers other systems to WGSL for Naga. The [runtime](../compute/src/runtime) submits the resulting programs through Metal or wgpu. A change in table length can select a different query strategy, but filling the last workgroup exactly requires no separate kernel. See [GPU specialization](engine.md#just-in-time-gpu-specialization) for cache behavior and safety checks.

### Incremental execution for named rules

A standalone `#[model]` function can use the same dependency tracking through `world.play().run(...)` and a compiled schedule. For example, a reading can feed several displays.

```rust
#[model]
fn update_reading(gauge: &mut Gauge) {
    if gauge.id().row() == 5 {
        gauge.reading += 1;
    }
}

#[model]
fn refresh_display(dial: &mut Dial, gauges: Gauges) {
    dial.value = gauges.at(dial.gauge).reading();
}
```

Here `Dial.gauge` is a required `Ref<Gauge>`. The first refresh visits every dial. Repeating it with unchanged inputs and outputs skips the launch. After the update, the GPU uses a reverse index to find the dials connected to gauge 5. Several writes to the same gauge queue it once. A later rule can consume a sparse refresh in turn. The engine allocates a GPU change list when a compatible writer first needs it.

The engine traces the compiled operations inside helpers. Each output must belong to the current row, and a rule that reads an output always runs. Clocks, draws, dynamic settings, mutable resources, possible faults and settlement effects keep their normal execution. The engine can reuse compatible fused rules and partitioned per-key writers with proven independent outputs. A change to a row refreshes its keys together when the key count divides the workgroup width. Rules with explicit filters, narrow outputs or outputs stored in separate table partitions retain their own plans.

A named rule can traverse `items.related(|item| item.owner)` when `owner` holds a required reference to the current entity. A direct sum such as `account.total = items.related(|item| item.owner).filter(|item| item.posted).map(|item| item.amount as u64).sum::<u64>();` can use the same incremental totals as a method in an inline model. The same applies to a count such as `account.posted = items.related(|item| item.owner).filter(|item| item.posted).count();`.

The engine follows current-row reads and unambiguous paths through scalar required references. Other inputs, including arbitrary neighbor lookups, can invalidate the entire result. Changing a link, replacing an output or restoring a checkpoint can require a full refresh. A writer can update up to two change lists per launch. Readers without a complete list refresh in full.

Use `world.execution_plan()?` for a scheduled rule or `world.explain_rule(&world.instance(refresh_display))` for a direct call. The report lists dependencies and counts full refreshes, sparse refreshes and skipped launches. For model code the report also includes the [compiler analysis](engine.md#rule-and-calculation-analysis) for the rule and any calculations it expanded, including helpers from other crates. Check the `conservative` entries for calls the source analysis could not resolve. A direct call can have a compiler report even if the rule runs every turn. It returns `None` when neither reuse information nor a compiler summary is available.

## Resource accounting

For `stock.produce(amount)`, declare one integer `#[produced(resource)]` field on the same entity as the `#[conserved(resource)]` stock. For `stock.consume(amount)`, use `#[consumed(resource)]`. Use the same integer width. The compiler resolves the counter by resource and direction. It rejects a missing or ambiguous counter. The method evaluates the amount once, changes the stock and records the flow. In Colony, a depot with enough ore consumes two units and produces three batteries. Guard the inputs before making the changes when a shortage should skip the recipe. A failed turn rolls back both sides of a transfer and all changes to the counters.

### Transactions

The [Shipyard](examples/shipyard.rs) reserves a kit and pays its supplier together. Put `require(condition)` and conserved transfers in `self.transaction(|| { ... })` outside loops. Use the returned boolean to start a timer or make another change only on success.

The compiler checks the resource on each side of a transfer. It evaluates the requirements before preparing the transfers, snapshots amounts and destinations once, and reserves repeated debits against the same opening balance. Incoming credits cannot fund a debit in that transaction. An unmet requirement, insufficient stock or lost turn at a shared supplier returns false and moves nothing. Invalid references and accounting faults still rewind the whole turn.

A source may belong to the current entity or to a partner reached through a direct `Ref` on that entity, such as `stores[self.supplier.row()].kits`. Use a mutable slice, one debit link per partner population, and a separate population from the current entity. Use a single transaction per rule for each partner population. Any number of entities can credit the same destination.

The compiler can fuse adjacent daily transaction rules on the current entity or on the same single partner through the same link. Each transaction still checks its own balances and reports its own result. When a partner is shared, the same buyer holds its turn for both transactions. A trade that needs a deposit from a previous rule waits for settlement.

When multiple entities link to the same partner, the engine rotates the opportunity to debit that partner in original row order, using the zero-based day modulo the number of linked rows. A transaction must hold the turn at every partner it debits. With several partner populations, the engine starts all rotations at the same initiating row and selects the first linked row at or after it, wrapping at the end. This gives each initiating row a common turn even if its positions differ between lists. If the selected row is ineligible, its turn goes unused. For high-volume matching across many buyers and sellers, use the engine's [settlement operators](src/settlement.rs).

### Serving multiple requests in one turn

Use `self.batch_transaction(|| { ... })` to let one supplier serve several customers in the same turn. It accepts the same transfers and requirements as `self.transaction`. The engine groups customers by their supplier link, starts at a rotating position and evaluates every linked customer in sequence against the remaining stock. Other suppliers can proceed independently. A failed request leaves the remaining balance available to the next customer.

A batch can debit several partner populations. The first partner debited in the closure drives the batch. Each secondary supplier reserves its stock for one primary supplier at a time. It chooses the first linked buyer at or after the rotating daily start, wrapping if necessary, and serves that buyer’s primary supplier. Several buyers of the selected primary can fill orders. A supplier can have stock left over when a buyer loses a reservation elsewhere. Use one batch per mutable update rule and keep random draws, other partner debits, lifecycle changes and cooperative queries in separate rules.

Use `let lots = self.batch_lots(requested, || { ... });` for a partial fill. Supply a `u32` upper bound. Each transfer in the closure gives the amount **per lot**. Repeated debits of a field share one balance. The engine fills the largest whole number of lots affordable by every party and returns zero on an unmet requirement or a lost reservation. A request for nine lots at five coins and three goods per lot with sixteen coins and thirteen goods fills three lots. See the [multi-supplier and partial-fill scenarios](src/model/tests/engine.rs).

Use `reserve(banks[self.bank.row()].funds, 2u32);` inside a transaction to protect the first two units of a debited balance. The floor applies once across repeated debits and is excluded from the available lot count. The compiler checks that the reserved account is actually debited through the same link.

For stable lowest-key-first ordering use `self.batch_transaction_by(self.priority, || { ... })` or `self.batch_lots_by(limit, self.priority, || { ... })`. Ties follow the original customer order. With a single supplier population the engine sorts by supplier and priority, then processes suppliers in parallel. With multiple supplier populations the engine examines a workgroup-sized block of ranked orders at a time. Orders with disjoint suppliers can settle together. Each competing order waits for earlier claims on its suppliers before checking the remaining balances. Rules with additional population reads use a serial fallback. The rotating batch is still available for independent supplier groups.

Keep separate trades in separate methods when each needs its own success flag or lot count. The compiler can fuse adjacent daily batch rules that use the same mutable supplier slice, link and order. It can serve both requests on one visit to a customer when they debit different supplier stocks. If the requests compete for the same stock, the supplier serves the entire first round before starting the next one in the same launch. Different priorities, a change to the ordering key or a need to settle incoming credits can require separate launches. The [transaction scenario](src/model/tests/transactions.rs) exercises both forms of fusion with scarce stock and protected balances.

## Model rules and engine decisions

Declare a `#[settings]` struct in the model. Add it as a method parameter wherever a rule needs it. Set the initial value with `game.parameters(...)` before opening the world. For example, a player action can change the weather in [Village](examples/village.rs) with `world.tune(harvest::Season { rain: 0.8 })` before the next `world.advance()?`.

- Use `world.run(20)?` to simulate several turns between frames. One engine day is one game turn of whatever duration the model assigns.
- Use `#[observe(food)]` to read a sum as `turn.metrics["food"]`. Each observation name belongs to one field.
- Use `#[conserved(food)]` on every store of a resource. The engine checks the opening total plus production against the closing total plus consumption. Fields marked `#[produced(food)]` and `#[consumed(food)]` are counters that reset at the start of every turn. Totals support unsigned integer and boolean fields.
- Use `let save = world.checkpoint()?;` and `world.restore(&save)?;` to restore population state, seed and time. Keep the player's settings and input history alongside the save. Replaying the same inputs reproduces the same choices.

## Derived values and game views

The compiler recognizes daily assignments with a read-only calculation and disjoint input and output fields. It can reuse a previously computed field in later expressions across unrelated assignments, until a dependency or that field changes. The scheduler can fuse a producer with its row-local consumers and track the combined inputs and outputs. The compiler follows dependencies through pure helpers, immutable locals and multiple assignments. Within an inline model it can follow a read-only method through scalar arguments, conditional results and calls to local functions. An unsigned bound established inside one branch applies only there. Shadowing a local starts a new binding. The scheduler can skip the dispatch while all input columns, output columns and population sizes remain current. This includes simple immutable reductions. A write invalidates the column revision. For subscribed named writers the GPU compares the old and new words and omits unchanged values from the row list. For an eligible inferred update with a single local change path and one output, the GPU switches to direct traversal when half the rows are active. Other eligible updates switch at three quarters. Explicit change handlers always visit only the selected rows. A single changed parent whose dependents occupy consecutive rows can select the whole range by its first row and count.

A rule can reuse settings supplied with `parameters` until the next `world.tune(...)`. A closure supplied with `world.supply` is evaluated dynamically. A per-play override runs with its own settings. Stateful updates, random draws and elapsed time keep their normal schedule. The compiler can lift a leading expensive immutable calculation or a multi-field eligibility test into an internal derived column. The body still runs each turn for every eligible row. Restore, rollback and population changes invalidate affected cached data.

### Following changes through a model

In the [tariff scenario](src/model/tests/engine.rs), each home has a link to its provider. A rate change affects the homes served by that provider, their bills and the totals of the towns where they live. The rules are ordinary assignments.

```rust,ignore
impl Home {
    fn price(&mut self, providers: &[Provider]) {
        self.charge = providers[self.provider.row()].rate * 3;
    }

    fn invoice(&mut self) {
        self.bill = self.charge as u64 + 1u64;
    }
}

impl Town {
    fn subtotal(&self, homes: &[Home]) -> u64 {
        homes.iter()
            .filter(|home| home.active && self.index() == home.town.row())
            .map(|home| home.bill)
            .sum::<u64>()
    }

    fn total(&mut self, homes: &[Home]) {
        self.revenue = self.subtotal(homes) * 2u64;
    }

    fn reserve(&mut self, residents: &[Home]) {
        self.reserve = self.subtotal(residents) / 2u64;
    }
}
```

The compiler sees that `Home::town` is a required reference to `Town`. It can look up the homes in the town and apply the active flag before adding their bills. Writing `homes.related(|home| home.town).filter(|home| home.active)` gives the same plan. You can also split these tests across successive filters. Earlier filters must use simple calculations on the source row that are safe to skip for other towns.

When a daily rule writes a field conditionally, the compiler follows that field through eligible assignments. It records the affected row numbers on the GPU, follows required references in reverse and combines overlapping changes. In this example both town rules use one subtotal. The compiler can reuse a field that already stores the result or introduce an internal column when sharing a calculation saves enough work. A conflicting write ends that reuse.

A direct `sum::<u64>()` of an unsigned or boolean field or a `count()` grouped by a required reference can use incremental updates. An optional boolean filter gives excluded members zero weight. When a member moves, the engine subtracts the previous contribution from the former group and adds the current contribution to the new one. This works even when the amount and filter change on the same day.

The [customer example](src/model/tests/engine.rs) uses a compound predicate and a calculated amount. A second method joins customers to their current tariff.

```rust,ignore
impl District {
    fn measure(&mut self, customers: &[Customer]) {
        self.demand = customers.iter()
            .filter(|row| row.quantity >= 3)
            .filter(|c| !c.cancelled && c.district.row() == self.index())
            .map(|c| c.quantity as u64 * 2u64)
            .sum::<u64>();
    }

    fn total(&mut self, customers: &[Customer], tariffs: &[Tariff]) {
        self.bill = customers.related(|c| c.district)
            .join(tariffs.iter(), |c| c.tariff)
            .map(|(c, t)| c.quantity as u64 * t.price as u64)
            .sum::<u64>();
    }
}
```

Here both `district` and `tariff` are required references. The compiler creates internal fields for eligibility and amounts. Builders and spawn expressions still use the declared fields. A new tariff price invalidates the amounts of customers on that tariff. Moving a customer transfers the previous and new amounts between districts. The engine handles these updates using its ordinary change tracking. You can inspect the selections and fallbacks in [DuckDB](../../examples/diagnostics.md#inspect-incremental-work).

The engine skips updates for unchanged contributions, including an inactive member moving between groups. Reactivating the member adds its current contribution to its current group. The cache sizes below exclude the change journals and the output columns.

| Aggregate | Bytes per member | Bytes per group |
| --- | ---: | ---: |
| Count | 4 | 4 |
| Sum of one-word values | 8 | 12 |
| Sum of two-word values | 12 | 12 |

Each source journal reserves one bit per row rounded up to whole 32-bit words, one four-byte row ID per possible edit and a 16-byte dispatch header. A full reset clears only the header and bits. The next edits overwrite the used part of the list.

The cache requires at least one workgroup of members per group on average, a full-width output and unpartitioned inputs. Sums check overflow after all edits. Smaller groups can recount the affected owners. Untracked writes, changed table shapes, external edits to the result and restores trigger a fresh calculation.

Use `world.execution_plan()?` to see which fields are followed locally, through links or by group. A rule can track any number of distinct scalar inputs when the compiler can prove a single path to each field. If two different paths reach the same field, the rule falls back to checking whether the whole result is current. Use `#[when_changed(...)]` when changes themselves have gameplay effects, such as charging a fee once when a price changes.

The [metering benchmark](examples/metering.rs) compares inferred updates with an explicitly scheduled recount using `#[every(1)]`. Half of the one million meters are active. In the first scenario one meter changes its reading each day. In the second it also moves to another network. Each scenario warms up for four days, then alternates which model runs first across six 12-day batches. Times include reading the totals. The example checks them against the expected amounts after each timed batch. DuckDB stores separate measurements for each workload.

### Reading results

Use `rows.related(|row| row.owner)` on a slice to traverse an indexed reverse relationship. The selected field must be a `Ref` to the current population. The example below exposes only the persistent station ID and total passengers to the UI.

```rust
use bad_econ_core::model::{Result, model, projection};

#[model]
mod rail {
    #[identified]
    pub struct Station {
        pub passengers: u32,
        pub rating: u32,
    }

    pub struct Ticket {
        pub stop: Ref<Station>,
        pub seats: u32,
    }

    impl Station {
        fn booked(&self, tickets: &[Ticket]) -> u32 {
            tickets.related(|ticket| ticket.stop)
                .map(|ticket| ticket.seats).sum::<u32>()
        }

        fn count(&mut self, tickets: &[Ticket]) {
            let total = self.booked(tickets);
            self.passengers = total;
        }
    }
}

fn main() -> Result<()> {
    use rail::{Station, Ticket};
    let mut game = rail::builder();
    game.create(2, |_| Station { passengers: 0, rating: 5 });
    game.create(100, |row| Ticket { stop: (row % 2) as u32, seats: 3 });
    let mut world = game.open(42)?;
    let mut display = projection!(Station, |stable_id, passengers| (stable_id, passengers));
    world.advance()?;
    let first = display.changed(&world)?.unwrap();
    let pending = display.request(&world, 0..1)?;
    world.advance()?;
    assert_eq!(pending.wait()?, first[..1]);
    assert!(display.changed(&world)?.is_none());
    assert_eq!(world.find::<Station>(first[1].0)?, Some(1));
    Ok(())
}
```

- `#[identified]` adds an engine-managed `stable_id` column. Its `u64` values survive row compaction and checkpoint replay. Use `world.find::<Station>(id)?` to locate a surviving entity. For multiple IDs use `world.find_many::<Station>(&ids)?` or `display.by_id(&world, &ids)?`. GPU binary searches keep request order and return `None` for removed entities.
- `projection!` takes a population and a capture-free expression with field names as parameters. Use `read` for every row, `range` for a contiguous subset, or `request` and `wait` to overlap GPU readback with other work. The asynchronous snapshot is taken when requested.
- `display.evaluate(&mut world)?` runs the daily derived steps needed for the view and reads the result without advancing the clock. It leaves ordinary actions and timed or gated steps alone. A fused step can update additional derived columns. Use `read` for the currently stored values.
- `changed` returns `Some(rows)` on first use and after invalidation. An unchanged projection returns `None` without a GPU download.
- `changed_rows` compares raw projected values on the GPU and downloads the changed records in index order. Its result contains the new row count and a list of `ChangedRow { index, value }`. Resize the host copy to the new length and apply the changes by index. Include `stable_id` to identify moves after compaction. This cursor is independent of `changed`.
- `frame(&world)?` follows the entity's `#[visible]` boolean or single-word integer field. Without a visibility field the engine writes all rows directly. Repeated requests reuse the frame until its columns change. New values with unchanged visibility reuse the packed row positions.
- `changed_buffer(&world)?` returns an optional GPU frame of changed rows in projection order. Its cursor is independent of the host downloads. Read the current population length from `frame.capacity` to discard old trailing instances after compaction. This operation compares all rows, including hidden ones.
- `visible_buffer(&world, "visible")` filters on a nonzero single-word column and returns a GPU `Frame`. Word zero holds the instance count. Each record occupies `frame.stride` words, beginning with the row index followed by the selected fields in projection order. The host expression is only applied for downloads. Use `frame.metal()?` on native Metal or `frame.wgpu()?` with a shared wgpu device. Keep the managed resource alive until the draw completes and respect its offset. Synchronize before consuming it from a different queue.
- `world.execution_plan()?` shows stage dependencies, fusion, execution modes, thresholds and skipped dispatches. `world.inspect_turn()?` advances one turn with timing and fault collection. Check the recording’s `outcome` and `culprit()` for a failed turn. Its witnesses can identify the responsible system, source file and line, first row and recorded cell values.

## Spatial and road searches

Use `let next = self.nearest(self.position, radius);` with a `#[sight]` field to search the engine’s spatial index. The result excludes the current row. It provides `found()`, `index_or(fallback)` and `distance_squared`. Equal distances favor the lower row.

For a small directed graph, use `roads.shortest_path(NODES, start, goal, |road| road.from, |road| road.to, |road| road.cost)`. Supply a positive compile-time node count and zero-based endpoints with unsigned costs. The engine relaxes edges in source order until distances settle. `route.next` identifies the first hop and `route.distance_or(fallback)` supplies the total. Unreachable paths and costs reaching or exceeding `u32::MAX` have no result. Invalid node IDs fail the turn. The engine allocates two local arrays per search. For larger graphs see the shared graph facilities below.

For a box around an entity, use `for other in self.in_region(self.position, Vec2::new(4.0f32, 1.0f32)) { ... }`. The vector supplies the inclusive half extents along each axis. The spatial index narrows the search before checking each offset.

For directed reachability use `roads.reachable(NODES, start, goal, |e| e.from, |e| e.to)`. The smallest node ID in a weakly connected component is `roads.component(NODES, start, |e| e.from, |e| e.to)`. For a small capacity network, `roads.max_flow(NODES, start, goal, |e| e.from, |e| e.to, |e| e.capacity)` computes the maximum directed flow as a `u64`. It combines parallel edges and stores a square residual matrix locally.

For larger routing queries from game code use `Network::<road::from, road::to, road::cost>::new(nodes)?` from `bad_econ_core::model` with three `u32` column markers. `network.route(&world, start, goal)?` returns an optional path with `next` and `distance`. Use `network.routes(&world, start, &destinations)?` for one origin and many destinations. It gathers the results on the GPU in input order, including duplicates, and downloads them in batches. A search stores its tree in a device buffer. Later destinations for the same origin reuse that tree. The cache limits resident origins to about 64 MiB of trees, retaining at least one. With 32–512 edges, at most 512 nodes and enough shared memory, a fresh search fits into one workgroup. The GPU keeps edges and paths locally and decides when to stop. Other searches use a single lane on small graphs or edge-parallel relaxation at 512 nodes or 128 edges. Equal-cost paths favor the smaller first hop. When only costs decrease, the search reuses cached distances as upper bounds and recomputes first hops. Unchanged costs keep the cached paths. Cost increases, endpoint writes and changes to the number of edges rebuild the trees.

## A separate Cargo project

The model API needs a single direct dependency. For a project beside a checkout named `bad_econ`, copy the complete turn above to `src/main.rs` and use the manifest below. Use the [repository's Rust toolchain](../../rust-toolchain.toml).

```toml
[package]
name = "my_simulation"
version = "0.1.0"
edition = "2024"

[dependencies]
bad_econ_core = { path = "../bad_econ/crates/core" }
```

Run `cargo run --release`. Inside this workspace, use `bad_econ_core.workspace = true` in the new crate's dependencies.

## Named rules for larger games

A game can spread its rules across crates and register them with an existing schedule. Use a free function with `#[model]` for each rule. The first entity reference supplies the population. A mutable reference gives the rule permission to update that row. The function name identifies the rule to the scheduler, profiler and seeded random draws. Inline methods normally use a name derived from the entity and method. Use `#[named(roam)]` on a method to preserve an existing name when moving it into a model.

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

For access through a generated table handle, use `let mut item = items.edit(id);`. The edit accepts a required reference or a unique reference. The engine checks bounds and follows the reference through helpers and single-assignment locals. Use `items.at(id)` to read an opening snapshot when the same field is also written.

| What the compiler can establish | How the engine protects writes |
| --- | --- |
| One writer per row, with edits at the current row index | No ownership buffer is needed for that table in a single-part launch. |
| Every edit writes a common field and key, possibly through another table at the same index | One claim protects the row. |
| Every branch that writes a row also writes a common field and key | Claim the row on the first write. Read-only branches leave it available. |
| Different branches may write independent keys, or the accesses are mixed | Check individual cells. |

A competing writer to the same cell raises `DoubleClaim`. The execution plan reports the inferred row strategy. Combined systems and multipart launches can require additional checks.

Declare a domain error by implementing `bad_econ_core::fault::Fault` on a unit struct. In a rule or calculation use `if requested > available { bad_econ_core::fault::reject::<CapacityExceeded>(); }`. The engine discovers the fault during tracing and includes it in turn rollback and inspection. Use `bad_econ_core::fault::checked(amount)` to consume a checked arithmetic result and report overflow. For a sequence of speculative amounts, create a `fault::CheckedAmounts::empty()` and use `amounts.take(expression)` to collect each checked result. Use `amounts.is_valid()` to choose a fallback locally. Use `amounts.finish()` when a failure must also invalidate the turn. See [loan decisions](../finance/src/bank.rs) and [commission estimates](../markets/src/market/exchange/desks.rs).

Use a single summary row to record the total number of orders and the longest queue in a settlement pass. A `mut progress: Progress` parameter provides `progress.report(orders, longest)`. The writer adds the order count and keeps the greatest depth since `world.clear_progress()`. Read both with `Progress::read(&world)?`, which also checks for faults. See [settlement evidence](../markets/src/settlement/evidence.rs). A second view created with `world.isolated(tables)` shares the existing tables and has separate progress and errors.

A named rule also accepts slices such as `profiles: &[Profile]`. The [rental rule](../agents/src/property/landlords.rs) uses a profile lookup to decide which actors to reset. For a slice, import the generated collection type, such as `Profiles`. Keep generated row types in scope when importing a table from another module. For example, import both `Camp` and `CampRow`. The [claim benchmark](../../examples/claim_cost.rs) demonstrates named rules with indexed fields.

| Goal | Engine API |
| --- | --- |
| Select a different population or process a list | `#[model(Firm)]` or `#[model(Listed<Trades>)]` |
| Run once per key | Add an `At<Good>` parameter and access `row.stock[good]`. Multiple keys use `row.shipments[good][day]`. |
| Share a calculation | Use `#[calculation]` on a function or an implementation and `#[value]` on an intermediate struct. |
| Select optional data | Declare an `Option<T>` member in a `#[bundle]` and use `if let Some(value)` or `match`. The engine specializes the rule for the available tables. |
| Share configuration | Mark a field with `#[deref]` inside a bundle or a value. The engine generates the forwarding implementations for both representations. |
| Initialize temporary values | `let mut dead = filled::<u32>(0, const { CAUSES });` creates one counter per cause. The length must be known when the rule is compiled. |
| Divide a search | Add `group: Group` and iterate with `group.split(start, end)`. Use `group.minimum`, `group.sum` or `group.min_by` to combine results. |
| Share a contiguous block | `group.block(count)` gives the start and end of the current portion. |
| Divide a payment with a prefix sum | Use `group.rounds(start, end)` and supply zero for inactive items. Every participant reaches each sum, even in the last partial round. |
| Choose an execution strategy | Ordinary rules work one row at a time. A `Group` enables the engine's search strategy. The lower-level `collective` and `together` options are available for specialized rules. |

Use `#[fixed]` for a setting that determines the shape of the calculation. The compiler resolves `const { ... }` using those settings. A loop over a fixed range such as `for input in const { 0..INPUT_SLOTS }` can use the input number in other constant expressions. Ordinary ranges work for counts that change as the game runs.

The [railway search](../freight/src/transport/railway/rail_network.rs) keeps route choices in the game and uses engine methods for the distribution of work. The [checkout rules](../markets/src/market/posting.rs) use the same primitives to split a purchase among shoppers. Use `#[balanced]` for the economy's checked settlements. Field updates in those settlements pass through the [same ledger proofs](../world/conservation.md) before scheduling.

The pipeline planner removes zero-width ordering passes and consecutive identical stable sorts. Scheduled pipelines share temporary buffers across launches. A pipeline whose output is returned to its caller keeps independent storage for that result.

### Sharing work across ranked records

A named rule can take `Ranks<K>` to process a fixed set of ranks belonging to one row. The key defines how many records the row has. The engine chooses the GPU execution width and excludes spare workers from totals and allocations.

This example divides an order among three tiers with weights 1, 2 and 3. Each tier receives the difference between two rounded cumulative shares. The sum of the shares equals the order quantity.

```rust
use bad_econ_core::{
    groups::Ranks, model, model::prelude::*, table,
    table::{Key, KeyCount},
};

pub struct Tier;

impl Key for Tier {
    const COUNT: KeyCount = KeyCount::Fixed(3);
}

#[table]
pub struct Order {
    requested: u32,
    allocated: u32,
}

#[bad_econ_core::filter(over = Order)]
fn pending(row: OrderRow) -> bool {
    row.requested() > 0
}

#[model]
#[filter(pending)]
fn apportion(row: &mut Order, tiers: Ranks<Tier>) {
    let weight = tiers.position() + 1;
    let total = tiers.sum(weight);
    let share = tiers.allocate(row.requested, weight, total);
    let allocated = tiers.sum(share);
    query(|| {
        once(|| {
            row.allocated = allocated;
        });
    });
}
```

A ranked key currently supports any fixed count from 2 through 16. `#[filter(pending)]` applies to whole rows. The same rank operations must run in the same order for every participant. Use `once` inside `query` for a write shared by the entire row.

For ordered merges, implement `Portions` to describe the pieces each input supplies. Its `count()` must be a fixed value that can be evaluated when the engine compiles the rule. Use `part(index)` to select a piece and `RankedItem::present` to skip empty ones. These calculations should be free of side effects. The engine visits pieces in input order and keeps equal keys in insertion order.

Implement `RankedItem::measure` to produce the data needed to compare adjacent items. The engine calculates this once per item in a merge round, then `loss` compares two measurements. Declare the item, its measurement and any nested records with `#[value(exchange)]`. The compiler generates a common source address for all their fields and preserves both halves of every `u64`.

`compact` reserves position zero for unranked items. When the remaining positions overflow, it combines the adjacent pair with the smallest nonnegative loss. Equal costs favor the earlier position. The combination must preserve the ordering of the remaining items. When storing results, write only positions within the ranked key. See [savings settlement](../../examples/distributed-wallets.md) for a working example.

## What the engine compiles

The [model compiler](../macros/src/model.rs) translates the methods into the same table and system operations used by the economy. Rule bodies support scalar and vector arithmetic, field access, branches, loops and model calculations. Keep file access, allocation, strings, rendering and arbitrary library calls in the surrounding Rust game loop. For custom sorted pipelines and specialized settlement protocols, combine named rules with the engine's table, list and transaction APIs. The engine provides the macros and the generated code's dependencies through `bad_econ_core` alone.

## Reusable operations for named rules

Use `let steps = world.steps();` and `steps.run("choose_routes", || ...)` to label an operation in a profile. The operation returns its usual result. Labels are collected only while tracing.

- For small collections of temporary records, add `#[ranked(Bands, CAPACITY)]` to a `#[value]` struct. The compiler creates one array per field. Use `Bands::empty()`, initialize slots with `set(slot, &value)` and read initialized slots with `get(slot)`. `insert(at, end, &value)` shifts the records in `at..end` right by one. `remove(at, end)` shifts the records in `at + 1..=end` left by one. The caller tracks the live length and supplies valid slots with `at <= end < CAPACITY`. The last slot after removal is scratch space. The generated shifts copy each field directly. Nested records use `#[columns(Name)]` on their type and `#[nested(Name)]` on the field. Inside a `#[calculation]`, use `bands.edit_at(rank, |band| { band.income += wage; })` to change individual fields of an initialized slot. The compiler evaluates the index once and projects each scalar field, including paths such as `band.hunger.days`, directly onto its array. Use a named collection or `self` and refer to individual fields inside the closure. For a complete record use `get` and `set`. When you change just one field between a `get` and a `set` on the same slot, the GPU compiler can drop stores of unchanged fields. It needs to prove that no intervening operation could have changed them. See [household bands](../world/src/purses/cohorts.rs).
- If addition is valid for every field of a `#[ranked]` or `#[columns]` record, mark the record and any nested column records with `#[additive]`. This generates `a.joined(&b)`, `bands.add_at(target, &value)` and `bands.add_slot(target, source)`. The last two add one field at a time in the target slot. Both slots must be initialized for `add_slot`. A distinct source remains available until you remove it. These methods use the fields' regular addition semantics. Use explicit checked arithmetic for quantities that can overflow.
- For ordered groups with changing sizes, create `let mut range = Repartition::empty(count);` from `bad_econ_core::groups`. Call `range.include(index, old_size, new_size)` for every slot in order, starting at zero and including zero sizes. When `range.first < range.past`, realign the slots in `range.first..range.past`. This preserves the matching prefix and suffix when member order stays fixed. See [updating a range of groups](engine.md#updating-a-range-of-groups).
- For routes, implement [Graph](src/graph.rs) to provide edges and read or store tentative paths. `SearchPlan::for_nodes` selects local or table storage. `shortest_paths` minimizes nonnegative penalty first and distance second, with node index as the tie breaker. Costs reaching the supplied limit or overflowing are unreachable. Stored predecessors use edge ID plus one, with zero for no edge. See [railway access and costs](../freight/src/transport/railway/rail_network.rs).
- For repeated totals, define a static [SummaryPlan](src/world/summary.rs) with the destination column and one source per output row. `Report` rows refresh on full reports, `Always` rows on every call and `Columns` rows after writes to any listed dependency. A full report refreshes every row. The measurement callback receives one refresh flag per row. Route changes through the engine's write tracking for cache invalidation. See [ledger measurements](../markets/src/accounting/audit/metrics.rs).

The [planner](src/filter.rs) can pack qualifying entities for expensive conditional updates. It can also [split a rule](../../examples/metal-replay.md#automatic-kernel-splitting) that updates every entity and ends in an expensive `if`. When the access checks and cost estimate allow a split, the first pass saves qualifying indices and intermediate values. The second pass uses the original indices for table access and random draws. Give locals used in both passes explicit scalar types, such as `let initial: u64 = self.surface;`. Unsupported captures and lane-dependent operations keep the original rule in one pass.

The generic arithmetic proofs in `#[proven]` and [column policies](src/policy.rs) are available by default. The economy enables the `economy-ledger` feature for its own `#[balanced]` checks.
