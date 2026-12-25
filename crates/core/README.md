# bad_econ_core

The simulation engine. It runs any simulation made of tables of rows. You say what one row does in one step, in ordinary Rust, and the engine turns that into GPU programs, runs them over every row at once and undoes a day that fails. It holds nothing about the economy, which starts in [bad_econ_world](../world/README.md).

[examples](examples) has four complete programs, `flock`, `epidemic`, `life` and `savanna`. Each takes a size as its argument:

```sh
cargo run --release -p bad_econ_core --example flock -- 1000000
```

## Modules

Start with [prelude.rs](src/prelude.rs), which holds most of what a simulation imports, and [world/builder.rs](src/world/builder.rs).

| Module | What it holds |
| --- | --- |
| `table` | Tables, columns, keys, links to rows, boards. |
| `system` | `Clock` and `Draw`, and the system types of [bad_econ_compute](../compute/README.md). |
| `near`, `overall`, `state`, `index`, `gift` | What a system can ask for besides rows. |
| `schedule` | Stages, phases, `Series`, and the order and merging of launches. |
| `groups` | Groups of rows, of any size down to a single row. |
| `list`, `tally`, `play` | Lists and totals passed between rules, and `Play`. |
| `stream`, `pipeline`, `operator` | Emitted records, chains of steps over them, and building blocks over whole lists such as the market `Ladder`. |
| `policy`, `fault` | Conserved quantities, daily resets and faults. |
| `world` | `World`, `WorldBuilder`, stores, saving, growth, births and deaths, recordings. |

[bad_econ_macros](../macros/README.md) describes `#[table]`, `#[system]` and the other attributes.

## A first simulation

In this epidemic people infect whoever is near and recover. [epidemic.rs](examples/epidemic.rs) has the rest, including `wander`.

```rust
use bad_econ_core::prelude::*;

pub struct Exposure;

impl Purpose for Exposure {
    const NAME: &'static str = "exposure";
}

#[states]
pub enum Health {
    Susceptible,
    Sick,
    Immune,
}

#[table]
pub struct Person {
    #[sight(1.0)]
    position: Vec2,
    health: Health,
    days_left: u32,
}

#[parameters]
pub struct Disease {
    contagion: f32,
    lasting: u32,
}

#[system(over = Person)]
fn catch(
    mut person: PersonRow,
    people: Persons,
    near: Near<person::position>,
    draw: Draw<Exposure>,
    disease: Disease,
) {
    match person.health() {
        Health::Susceptible => {
            let mut spared = 1.0f32;
            for other in near.within(person.position(), 1.0) {
                if people.at(other.id).health() == Health::Sick {
                    spared *= 1.0 - disease.contagion;
                }
            }
            if draw.unit(0) > spared {
                person.set_health(Health::Sick);
                person.set_days_left(disease.lasting);
            }
        }
        Health::Sick => {
            person.sub_days_left(1);
            if person.days_left() == 0 {
                person.set_health(Health::Immune);
            }
        }
        Health::Immune => {}
    }
}
```

```rust
let mut builder = WorldBuilder::default();
builder
    .parameters(Disease { contagion: 0.05, lasting: 14 })
    .populate::<Person>(1_000_000, |people, row| people.set_position(row, home(row)))
    .step(wander)
    .step(catch);
let mut world = builder.open(7)?;
world.run(365)?;
let people = world.read::<Person>()?;
```

- Steps run as if one after another, in the order you add them. Within a step every row acts at the same moment.
- A row sets only its own columns. To reach other rows, take a `Give`, a `Raise` or a `Claim`, which settle once every row has acted, or see [Rows of other tables](#rows-of-other-tables).
- The same seed gives the same result. Decimals can differ in the last digits between GPUs.

| Parameter | What it gives |
| --- | --- |
| `PersonRow` | The row the system runs for. Take it as `mut` to change it. |
| `Persons` | Every row of a table: the table's name with an `s`. |
| `Near<person::position>` | Rows within a distance, your own included unless you add `.except(person.id())`. The column needs `#[sight(..)]` with the distance rows usually look. |
| `Overall<person::wealth>` | The sum, mean, least and most of a column. |
| `Census<person::health>` | How many rows are in each state. |
| `Partition<person::employer>` | The rows that link to a given row. |
| `Give<sheep::harm>` | Adds to a column of any rows: `harm.give(id, 3)`, as often as you like. |
| `Raise<sheep::fright>` | Raises a `u32` column of any row to the largest level offered: `fright.raise(id, 3)`. |
| `Claim<sheep::hunter>` | Asks for another row: `hunter.claim(id)`. One claimant wins, drawn by lot, and its link is in the column for the next step. |
| A `#[parameters]` struct | Settings. `world.tune(..)` changes them between runs. |
| `Draw<Exposure>`, `Clock` | Repeatable random numbers for a named purpose, and the day. |

On a board, open the table with `lattice` instead of `populate`. `cells.around(id)` visits the eight neighbours, `cells.adjacent(id)` the four that share an edge, and `cells.beside(id, right, down)` any other. Edges wrap around. [life.rs](examples/life.rs) is a short example.

## Births and deaths

A system that emits `Despawn` removes rows. One that emits a `#[record]` founds a row for each:

```rust
#[record]
pub struct Lamb {
    mother: Ref<Sheep>,
}

#[system(over = Sheep)]
fn starve(sheep: SheepRow, mut gone: Emit<Despawn<Sheep>>) {
    if sheep.energy() <= 0.0 {
        gone.emit(Despawn::<Sheep>::new(sheep.id()));
    }
}

#[system(over = Sheep)]
fn breed(mut sheep: SheepRow, mut lambs: Emit<Lamb>) {
    if sheep.energy() > 2.0 {
        sheep.set_energy(sheep.energy() * 0.5);
        lambs.emit(Lamb { mother: sheep.id() });
    }
}

#[system(over = Stream<Lamb>)]
fn raise(lamb: Lamb, mut child: SheepRow, flock: Sheeps) {
    child.set_energy(flock.at(lamb.mother).energy());
}
```

- Register them with `builder.despawn::<Sheep>(starve).spawn::<Sheep, _, _>(breed, raise)`.
- Both happen at the end of the day, births first. The rows that remain close up, so row numbers change.
- An `Option<Ref<T>>` to a removed row is cleared. A plain `Ref<T>` to one fails the day with `DanglingReference`. `#[removed(..)]` on the column chooses otherwise.

When many rows want a limited amount, such as orders for a shop's stock, emit a `#[record]` and let a `Pipeline` share it out with `allocate`.

## Rules in several passes

Some rules need one group of rows to finish before the next begins: people write orders, then shops add them up. A `Series` runs systems in turn and passes on what they collect. These types are in `list`, `tally` and `schedule`, not in the prelude.

```rust
struct Orders;

impl List for Orders {
    type Row = Order;
}

struct Sales;

impl Tally for Sales {
    type By = Shop;
}

#[system(over = Person)]
fn buy(person: PersonRow, mut orders: Listing<Orders>) {
    if person.hungry() {
        orders.list(Order { shop: person.shop(), loaves: 2 });
    }
}

#[system(over = Listed<Orders>)]
fn ring_up(id: RowId, orders: Listed<Orders>, mut sales: Post<Sales>) {
    if orders.holds(id.row) {
        let order = orders.at(id.row);
        sales.post(order.shop.row(), order.loaves, 1);
    }
}

#[system(over = Shop)]
fn bake(mut shop: ShopRow, sales: Sums<Sales>) {
    shop.set_ordered(sales.first(shop.id().row()));
}
```

`builder.schedule().stage("bread", Series::of(buy).then(ring_up).then(bake))` adds the rule.

| Collect with | Read with | What it holds |
| --- | --- | --- |
| `Listing<L>` | `Listed<L>` | At most one record from each row. `over = Listed<L>` runs for every place in the list, so ask `holds` first. |
| `Post<T>` | `Sums<T>` | Two sums for every row of another table. A row can post as often as it likes. |
| `Fill<S>` | `Columns<S>` | Totals over all rows. |
| `Enter<R>` | `Shares<R>` | Running totals, for splitting an amount in proportion. |

When ordinary Rust has to decide something between the passes, use a `Play`. It runs systems straight away and hands you the lists:

```rust
let play = world.play();
play.run(buy).run(ring_up);
let orders = harvest::<Order>(&world.device, &play.list::<Orders>())?;
if orders.len() > 100 {
    play.run(bake);
}
```

- A list can go to an operator, and `hand_over` gives the result back to the play. [Road haulage](../cartage/src/haulage.rs) clears a market this way.
- A system with a `ListMany<L>` lists any number of records from each row. Only `play.list_many::<L>(system)` runs it, once to count and again to write, so it must not change tables.
- To run the same rules for several groups, give each its own play and write `Play::together(&plays).run(rule)`. That is one launch when the rule only fills lists and totals, and one after another when it changes tables. If every play changes different rows, `run_apart` allows one launch there too.

## Working on groups of rows

When many rows act alike, a rule can run once for a group of them instead of once for each. The rows of a group have attributes in common, which you declare with `attributes!`. See [bad_econ_words](../words/README.md) for what `Strict`, `Loose` and `Fine` mean.

```rust
attributes! {
    pub enum Company {
        Town: Strict,
        Wealth: Fine,
    }
}

pub struct Party;

impl TableName for Party {
    const NAME: &'static str = "Party";
}

#[table]
pub struct Diner {
    traits: Indexed<Each<Company>, u32>,
    party: Link<Party>,
}

impl Member for Diner {
    type Attribute = Company;
    type Traits = diner::traits;
    type Group = diner::party;

    fn values(attribute: Company, world: &World) -> usize {
        match attribute {
            Company::Town => world.table(Town::NAME).rows,
            Company::Wealth => 1 << 10,
        }
    }
}

let parties = Groups::gather::<Diner>(&world, people, Fineness::reaching(40_000, people), |day| {
    day.run(describe_diners);
});
let evening = world.beside(parties.tables());
```

- `describe_diners` is your rule over `Diner`. It sets the traits of every row and links those that take part to any party. The engine then puts the right link there.
- `values` says how many values an attribute can have.
- Groups are as fine as the number you ask for allows. Only a group of more than four times the average size is cut by number.
- `Split` divides an amount among members in proportion to their weights. The parts always add up to the amount.

Some things are true of some members and not of others, such as who is ill. Keep a count of them in the row, so that the group need not split:

- `turnout(draw, people, odds, of)` is how many of `people` do something that each does with odds of `odds` in `of`. For one person it is a single draw. Up to 16 people are drawn one by one. Larger groups are drawn in 16 parts, with the right average and a spread as wide as for single people while the event is rare.
- `picked(draw, chosen, marked, people)` is how many of the `marked` are among `chosen` people picked at random. Use it when part of a group leaves.

### Grouped or not

A rule reads the members of a group through `GroupMembers`, and is written once:

```rust
#[system(over = Party)]
fn order(id: RowId, diners: GroupMembers<Diner>, ..) {
    for seat in diners.first(id.row)..diners.past(id.row) {
        let person = people.at(Ref::<Person>::beside(diners.member(seat)));
    }
}
```

- With `Fineness::Alone` nothing is described, sorted or linked. Each row is its own group, with the same number, and `GroupMembers` compiles down to that row.
- `Fineness::reaching` gives `Alone` when there may be as many groups as members.
- Each `gather` has a fineness of its own, so one part of a simulation can be grouped while another is not.
- Without groups there is a group for every row, also for rows that would have joined none. The rule has to pass over those itself.

### Groups that last

A row of a table can stand for a group from one day to the next. When some of its members do something the rest do not, they have to leave. Implement `Grouping` for a bundle that reads the table:

- `role` says what a row does today: `Apart` takes no part, `Vacant` is empty, `Whole` stays together and may take in others, `Parting` has members who leave, and `Leaving` has members who must have a row of their own.
- `members` is how many there are, and `value` is an attribute as the leaving members will have it.

`regroup::<G>(&day, Regrouping::Daily(Room::new(groups, members, reserve)))` then finds those who leave a matching group or an empty row, and merges matching groups when fewer than `reserve` rows are empty. It posts the result by row:

- `Sums<Transfers<G>>`: `first` is the row to take members from, `second` the row to join. Both count from 1, and 0 means none.
- `Sums<Engagements<G>>`: `first` is not 0 for a row that others join or leave.

Your own rules move the contents. With `Regrouping::Never` nothing runs and both sums are 0.

## Driving a day yourself

`world.run(days)` is enough when every step is a rule. A program that has to think between steps implements `Driver` for the type that holds its `World` and runs the day phase by phase:

```rust
fn plan(town: &Town) -> Result<CompiledSchedule<Town>> {
    let mut schedule = Schedule::<Town>::default();
    schedule
        .phases(["work", "evening"])
        .stage("earn", earn)
        .during("work")
        .stage("feast", feast)
        .during("evening");
    schedule.compile(&town.world)
}

fn day(town: &mut Town, schedule: &CompiledSchedule<Town>) -> Result<()> {
    schedule.run_phase("work", town)?;
    let people = town.world.rows::<Person>() + newcomers(&town.world.read::<Person>()?);
    town.world.grow([Growth::to::<Person>(people)]);
    schedule.run_phase("evening", town)?;
    town.world.check()
}

fn live(town: &mut Town, schedule: &CompiledSchedule<Town>) -> Result<()> {
    match day(town, schedule) {
        Ok(()) => {
            town.world.moment.day += 1;
            town.world.save()
        }
        Err(error) => match town.world.rewind()? {
            Rewound::Roomier => live(town, schedule),
            Rewound::Alike => Err(error),
        },
    }
}
```

- Phases run in the order you list them. Within a phase, a stage that writes a column runs before those that read it. Two stages that write the same column need `.after(..)` or `.before(..)`, or `resolve_conflicts(ConflictRule::Registration)`, which keeps the order you added them in. `builder.step` sets that rule for you.
- `save` remembers the world as it is. It has to come before the first day. `builder.open(seed)` makes the first one for you.
- `rewind` goes back to the last save: contents, numbers of rows, identities, settings and the date. `Rewound::Roomier` means the day failed for want of room in a column or a part. The engine has made more, so run the same day again. What your program itself remembers is yours to put back.
- `check` tells you whether a rule raised a fault. Only `world.run` checks [conserved quantities](#conserved-quantities), so compare `world.totals()` yourself.
- `read` brings a table to the host. `read_columns` brings only the columns you name, as they are now (`Version::Live`) or as they were saved (`Version::Audited`).
- `checkpoint` and `restore` turn a world into something `serde` can write to disk and back.

## Tables and stores

- `world.keep(table)` adds a table that is saved and rewound with the rest. `world.adopt([table])` adds one that is not, such as a list you work out again every day. `world.beside([table])` gives a second view of the same world with that table in it.
- Every table normally has its own GPU buffer, and the GPU limits how many buffers one rule can use. Tables you declare with `builder.stored_in::<Person>("town")` and the same name share one. They can still have different numbers of rows.
- Columns that few rows use can lie apart. Declare `#[table(part(Business))]` and put `#[part(Business)]` on the column. A row takes a place in the part when it first holds something there.
- In a `#[table(narrow)]`, columns of `u64` and `Ticks` take one word until a value outgrows it. `#[wide]` gives a column two words from the start.
- When a part is full or a narrow column is outgrown, `world.run` undoes the day, makes room and runs it again.

## Rows of other tables

| In a rule | What it shows |
| --- | --- |
| `mut person: PersonRow` | Your own row, with the changes you have made so far. |
| `people.at(id)` | Any row as it was before the step, to read. |
| `people.live(id)` | Any row as it is at this moment, to read. Use it only for cells that no other row changes in the same step. |
| `people.claim(id)` | Another row to read and change like your own. |

`claim` takes a `Unique<Person>`, which promises that no two rows of the step name the same person. A column can hold one, and `Unique::assume(id)` makes one when you know it is true. In this crate's tests, and in crates that turn on the `testing` feature, a broken promise fails the day with `DoubleClaim`. Elsewhere nothing checks it.

## Runs and overlays

A run lets you pick one of several neighbouring columns of one type by number. An overlay adds columns to the rows of another table from some row on, so the first rows do not pay for them:

```rust
#[table]
pub struct Person {
    cash: u32,
    #[run(Hours, 3)]
    morning: u32,
    afternoon: u32,
    evening: u32,
}

#[table(within = Person)]
pub struct Trader {
    takings: u32,
    shift: u32,
}

#[system(over = Trader)]
fn pocket(mut person: PersonRow, mut trader: TraderRow) {
    person.add_cash(trader.takings());
    person.add_hours(At::<Hours>::new(trader.shift()), 4);
    trader.set_takings(0);
}
```

- The columns of a run keep their own names too.
- `traders.of(id)` reads the overlay of a person, `live_of(id)` reads it at this moment, `beside(&person)` gives the overlay of a row you hold, and `claim_of(id)` claims it. A person without one reads as zeros, and writes to it are dropped.
- An overlay lies in one store with its table. Say from which row on it applies when you lay the store:

```rust
let person = Plot::of::<Person>(&world.extents, people);
let trader = Plot::of::<Trader>(&world.extents, traders).from_row(people - traders);
world.keep(Store::laid(&world.device, "Person", [person, trader]));
```

## Conserved quantities

```rust
#[table]
pub struct Account {
    #[policy(Conserved<Money>)]
    balance: u64,
    #[policy(Produces<Money>)]
    #[policy(Reset<Daily>)]
    minted: u64,
}
```

`Money` is a type of yours that implements `Quantity`. After each day `world.run` checks that what is held plus what was consumed equals what was held the day before plus what was produced. If not, the day is undone. `Produces` and `Consumes` columns count one day, so give them `Reset<Daily>`, which sets a column to zero before the day starts.

## How the engine runs a day

- It traces each system to learn which columns it reads and writes. It merges steps over the same table into one launch when neither reads what the other changes in other rows.
- `world.run(days)` sends up to 64 days to the GPU at once and checks them together. If one fails, it goes back and replays them to stop at the exact day. Worlds with births, deaths, host code or gates run day by day.
- `DayProfile::of(&mut world, |world| world.run(1).map(drop))` shows when the GPU was busy or idle and why, and `timeline()` turns it into a timeline for [Perfetto](https://ui.perfetto.dev). `device.within(Scope::Market, || "labor".to_string(), || ..)` labels everything launched inside it.
- `Profile::of(&mut world, 10)` shows how long each system takes on its own. `world.schedule()` has `explain()`, which shows what runs together and why. `world.inventory()` lists the tables with their rows, bytes and columns.

## When something goes wrong

A failed day is undone and fails the same way again, so you can run at full speed and look closely only afterwards. A `Recording` runs some days under a `Lens` and keeps what happened:

```rust
if world.run(365).is_err() {
    let lens = Lens::default().faults();
    let recording = Recording::of(&mut world, lens, |world| world.run(1).map(drop))?;
    println!("{recording}");
}
```

```text
failed: day 4 raised Overdrawn
  day 4 / pay + visit: pay + visit raised Overdrawn, in pay, at Purse row 170 first, 10 times in all
```

| Lens | What it adds |
| --- | --- |
| `Lens::default()` | The stages, launches, reads and writes, in order and with their times. |
| `.faults()` | Which rule raised a fault, the first row that did, how many times, and the row's values after the launch. If the GPU stops answering, the launch that stopped it. |
| `.watching(..)` | Every change to a cell, or to a whole row with `Watch::row::<Account>(17)`, and who made it. |
| `.balances()` | Each launch that moves the balance of a `Conserved` quantity. The one that is never evened out is the leak. |
| `.contents()` | A fingerprint of every saved column a launch writes. `left.divergence(&right)` then finds the first stage where two recordings differ. |
| `.timed()` | The GPU time of each launch. |

- Recording does not change what the rules compute.
- Naming the row that raised a fault takes one more GPU buffer. If a rule has none left, the recording names the launch but not the row.
- A recording can be saved and loaded with `serde`. `recording.timeline()` saved as JSON opens in [Perfetto](https://ui.perfetto.dev).
