# Codebase guide

This guide explains how the simulation is built: the crates, the data it keeps, how one day is computed on the GPU, and the detailed rules of the model. Read the [README](README.md) first for what the project is and how to run it. The coding rules for contributors are in [AGENTS.md](AGENTS.md).

- [The big picture](#the-big-picture)
- [Repository layout](#repository-layout)
- [Crate layers](#crate-layers)
- [Core concepts](#core-concepts)
- [One simulated day](#one-simulated-day)
- [GPU compute layer](#gpu-compute-layer)
- [Crate by crate](#crate-by-crate)
- [Transport](#transport)
- [Viewer](#viewer)
- [Command line](#command-line)
- [Scenario files](#scenario-files)
- [Testing and benchmarks](#testing-and-benchmarks)
- [Model reference](#model-reference)
- [Conventions](#conventions)

## The big picture

- A **scenario** describes a world: a seed, a map, a population, firms and policies. It is plain data, generated from command-line options or loaded from JSON.
- A scenario produces an opening **state**: one row per actor (a household or a firm), one column per field, every cell a `u64`.
- The **simulation** uploads that state to the GPU and keeps it there. Each day it launches a fixed sequence of compute kernels that read and write the state in place.
- A day is nine **phases**. In each phase five **subsystems** get a turn: economy, demography, enterprise, research and finance.
- The last phase is an **audit**. It totals cash and goods on the device, compares them with what the scenario started with, and saves an audited copy of every buffer. A fault at any earlier point restores the last audited copy.
- The CPU orchestrates and observes. It reads back a few control words per phase and one small summary per day, the `ObservationSnapshot`. That snapshot is what the command line prints and the viewer charts.

```text
ScenarioConfig ──► Scenario ──► State (day 0) ──► Simulation::new(scenario, device)
                                                          │
   ┌──────────────────────────────────────────────────────┴─────────────────────┐
   │ World       scenario · device · clock · state tensors · audited copy        │
   │ Subsystems  economy · demography · enterprise · research · finance          │
   └──────────────────────────────────────────────────────┬─────────────────────┘
                                                          │ advance()
   Opening → Observation → Proposal → Commitment → WorkPayment
     → ProvisionPurchase → PhysicalClose → AccountsDecisions → Audit
                                                          │
                              ObservationSnapshot · Checkpoint · state hash
```

## Repository layout

```text
Cargo.toml            workspace manifest and the bad_econ binary package
src/                  command-line program (main.rs) and benchmark helpers (cli.rs)
crates/               the library crates, one directory each
tests/                integration tests, compiled as one binary from tests/integration.rs
tests/golden/         recorded state hashes for the golden tests
tests/support/        shared fixtures and estimates
examples/             gpu_tests (sharded test runner), inspect_economy, audit_throughput, analytics_throughput
scenarios/            example scenario files and one analysis request
assets/               viewer artwork, fonts and sound cues
vendor/               patched copies of cubecl-common, cubecl-cpp, cubecl-opt, cubecl-metal and cubecl-wgpu
.cargo/config.toml    the gpu-* cargo aliases and RUST_TEST_THREADS=1
cubecl.toml           CubeCL compilation cache setting
rust-toolchain.toml   pinned toolchain
```

## Crate layers

Each crate depends only on crates above it in this table. Every crate below `core` also uses `core`, `compute` and `domain`, so the table leaves those out. Package names carry a `bad_econ_` prefix, so `crates/domain` is `bad_econ_domain`.

| Crate | Depends on | Role | Start reading at |
| --- | --- | --- | --- |
| `domain` | nothing | Scenarios, state, goods, checkpoints, observations and deterministic arithmetic. No GPU code. | `scenario.rs`, `state.rs`, `goods.rs`, `phase.rs` |
| `compute` | domain, macros | GPU device, the `#[system]` layer every kernel is written with, parallel primitives, word storage and audited snapshots. | `gpu/device.rs`, `system/` |
| `macros` | nothing | The `#[table]`, `#[relation]`, `#[extension]`, `#[record]` and `#[system]` macros. | `table.rs`, `system.rs` |
| `core` | compute, macros | Tables, streams, operators and the schedule compiler, and the system parameters that read them. It knows nothing about households, firms or goods. `Ladder` matches any wants with any supplies in bulk, from the nearest market outward, and `Climb` is the set of kernels for one step of it. | `table/`, `system/`, `schedule/`, `operator/`, `world/` |
| `analytics` | core, compute, domain | Input-output solver behind the `analyze` command. Independent of the simulation. | `request.rs` |
| `world` | core | The `World` every subsystem shares, the `Actor` and `Firm` tables, the `Subsystem` trait, the GPU ledger view, configuration, the actor registry protocol, the commercial exchange layout and the transport contract. | `world.rs`, `subsystem.rs`, `state.rs`, `transport/` |
| `cartage` | world | The road mode, `Roads`. | `road.rs`, `haulage.rs` |
| `freight` | cartage, world | The rail mode, `Railways`. | `transport/railway/mod.rs` |
| `routing` | cartage, freight, world | Composes the modes into `Modes` and builds their networks. | `modes.rs` |
| `agents` | world | What one actor does on its own: household food, heating and home production; firm production; property. | `households/`, `production/`, `property/` |
| `markets` | agents, routing, world | How actors meet: assignment, orders, pricing, settlement and accounting, plus consumption, employment and mobility. | `market/assignment.rs`, `market/mod.rs`, `settlement/` |
| `economy` | markets, agents, world | The economy subsystem: its systems and schedule, daily phases and market rounds. | `runtime.rs`, `systems.rs`, `phases/mod.rs`, `trade/` |
| `demography` | agents, world | Births, aging, food needs and deaths. | `runtime.rs`, `kernels.rs` |
| `enterprise` | markets, agents, world | Firm formation, management, ownership, dividends, estates and acquisitions. | `runtime.rs`, `lib.rs` |
| `finance` | world | Banks, loans and household support. | `lib.rs` |
| `research` | world | Research projects, equipment, natural stocks and strikes. | `lib.rs` |
| `simulation` | economy, demography, enterprise, finance, research, routing | The `Simulation`: owns the world and subsystems, runs each phase, commits registry growth and reports observations. | `lib.rs`, `runtime/lifecycle.rs` |
| `viewer` | simulation | The Bevy viewer. | `lib.rs`, `worker.rs`, `model.rs` |
| `bad_econ` (root) | simulation, analytics, optionally viewer | The command-line binary, examples and integration tests. | `src/main.rs` |

Lower crates are re-exported upward so that kernel code can use short paths. `agents` re-exports the `world` modules it uses, `markets` re-exports `agents` and most of `world`, and `economy` re-exports `markets`. When `crate::market::...` does not exist in the crate you are reading, check its `lib.rs`: inside `economy`, `crate::market` is `crates/markets/src/market`.

## Core concepts

### Actors, rows and identities

- An `Actor` is a household or a firm. `ActorKind` is `Household` or `Firm(Good)`, so a firm's kind names what it produces.
- `ActorRows` is the ordered actor table. Population rows come first and firms after them.
- `Identity` is a stable `u64` that scenario files, checkpoints and reports use. A `Row` is the current index into the state columns. Rows can change when the registry grows. Identities never do.
- People are separate records. Each `Person` has a `PersonIdentity` and belongs to a household.

### State

`State` in `domain/src/state.rs` is the whole simulation on the CPU side: the day, the actor table, the value columns, people, ownership, companies, the research snapshot and the commercial history.

- `values` is stored by column: `values[field * actors + row]`.
- `Field` names the columns. It starts with `Cash`, then one inventory column per good, then `Escrow`, `Slots`, `Wage`, `Price`, `Demand` and about 150 more.
- After the named fields come one block per good for goods used, in transit, consumed and produced. `StateLayout` adds the scenario-dependent columns, including the delivery ring with one slot per good for each travel day.
- Every value is a **tick**, a `u64`. Kernels work on 32-bit words, so on the device a tick is two words (`TickLayout { low, high }`).
- On the device the columns are spaced by `state_stride`, which can be larger than the actor count. Large worlds reserve spare rows this way so new actors can be added without moving columns.
- On the device the state has two parts. Columns that every actor can hold are stored for every row. Most retail columns and the broker accounts are stored only from the first firm row on, rounded down to a multiple of 256. `LedgerShape` in `world/src/shape.rs` converts between this and `State::values`, and rejects a state in which a household holds one of those columns. Deliveries stay with every actor, because a closing firm passes its shipments to its shareholders.
- `State::digest()` hashes the state. Golden tests and `--determinism verified` compare digests.

### Scenario, state and simulation

1. `ScenarioConfig` in `domain/src/scenario/config.rs` is the serialized form. Unknown fields are rejected, older versions are migrated on load, and `normalized` checks every bound.
2. `Scenario::new(config)` derives the actor rows, cohort layout, rail geography, state layout and opening totals. The generators are `Scenario::for_people`, `Scenario::industrial` and `Scenario::baseline`.
3. `Scenario::initial()` builds the day-0 `State` (`domain/src/scenario/opening.rs`).
4. `Simulation::new(scenario, device)` uploads it. `Simulation::from_checkpoint(checkpoint, device)` resumes instead.
5. `Simulation::checkpoint()` returns a `Checkpoint` of the last audited day. It carries the scenario and the state, and `restore` rejects a tampered file.

### Cohorts and individuals

- When a scenario sets `people`, the population is stored as **cohorts**. One population row stands for up to `cohort_sizes` people who share a budget, inventory, location and employer. Firms can hire part of a cohort. In output, `population.living` counts people and `households` counts accounts.
- When a scenario sets `households` instead, each household row has individual `Person` records. This is the older model, still used by the authored example scenarios.
- Existing scenario files and checkpoints keep their configured cohort sizes, including larger values used for billion-person runs.

### Determinism

- The economy uses integer arithmetic only. `domain/src/arithmetic.rs` holds the checked helpers, the price-step table and the profile name `DeterministicV1`.
- Nothing is random at run time. A `DrawKey { seed, day, phase, subject, purpose, index }` hashes to a `u64`, so every draw is a pure function of the seed and what it is drawn for.
- Kernels update thousands of actors in parallel. Where actors compete, for a job or the last loaf, the winner comes from seeded priorities and fixed tie-breaks such as the lower id, never from thread timing.
- The checks are the golden trajectories in `tests/golden.rs` and `benchmark --determinism verified`, which reruns from the same start and requires the same final state hash.

## One simulated day

`Simulation::advance()` runs one day. `simulation/src/runtime/lifecycle.rs` runs the nine phases in order, and each phase runs the stages that a compiled schedule placed in it.

- Each subsystem registers its own named stages, such as `collect_loans` or `plan_production`, through a `schedule` function. `simulation/src/runtime/day.rs` collects them and compiles the schedule when the simulation starts.
- Four anchor stages split each phase: `clear_faults`, `start_work`, `settle_work` and `check_faults`. `.within(phase, slot)` places a stage relative to them. `Slot::Prepare` is before the faults are cleared, `Open` is before the main work, `Main` is the work itself, and `Close` is after it.
- A stage is a `#[system]`, a pipeline, or a host function when the work needs readbacks or many launches. The compiler knows which columns and resources a system touches. A host stage names the systems it may launch, and its access is the union of theirs. Debug builds panic when a stage launches a system it did not name.
- Only the audit at the end of the day counts as touching everything.
- `.config::<T>(source)` supplies the value that systems take as `Config<T>`. `tiled(system, tiling)` registers a `threads` or `raw` system with the tiling to launch it over. The schedule refuses to compile when a system's config or tiling is missing.
- `.when(gate)` skips a stage on days when its gate says so. The rental stages use it while no landlord owns a business.
- Stages that conflict and have no declared order keep the order they were registered in.
- `cargo run --release -- explain-schedule` prints the compiled order and the reason for each step.

### The Subsystem trait

`world/src/subsystem.rs` defines the contract:

```rust
pub trait Subsystem {
    fn preserve(&self, _world: &World, _direction: CopyDirection) -> Result<()> { Ok(()) }
    fn record(&self, _world: &World, _direction: CopyDirection, _state: &mut State) -> Result<()> { Ok(()) }
}
```

- `Hosted` gives a stage the shared `World`, and `Hosts<R>` the `Turn` of one subsystem.
- `hosted_stage(systems, run)` gives a function the world to read and the subsystem's runtime to change. `recorded_stage` gives it the whole `Turn`, with the trace setting and the phase evidence, and is meant for markets.
- `.touching(resources)` adds what the systems cannot show: `economy_config`, `market_tables`, `control` and `evidence`. `Books` reads `economy_config`, because the rail and market tables inside it are written by other stages.
- `tables` lends the subsystem's tables to every stage the schedule launches.
- `preserve` saves or restores the subsystem's own audited buffers.
- `record` writes the subsystem's part of a downloaded `State`.
- `Option<T>` implements the trait, which is how the optional research and finance subsystems are held.

`World` in `world/src/world.rs` is what they share: the scenario, the device, CPU-side metadata, the clock, the economy tensors (`state`, `actors`, `config`, `spatial`, `control`) and the recovery buffers.

### What happens in each phase

| Phase | Economy | Other subsystems |
| --- | --- | --- |
| `Opening` | Lands the deliveries due today from transit into inventory and zeroes the daily counters (`economy/src/phases/opening.rs`). Clears seller feedback. | Finance opens its books. |
| `Observation` | Nothing per actor. | Demography observes each household. Enterprise assigns management. |
| `Proposal` | Carriers quote transport. Firms refresh input replacement quotes, pick production methods, plan shifts, post wages and bid for vacancies (`ActorDay::plan_production`). | Finance lends. |
| `Commitment` | The labor market: one round for retained workers, two for landless workers looking for a job, and a last one that also admits farm households. Each firm then turns its completed crews into batches (`produce_batches`). | |
| `WorkPayment` | The payroll market pays wages. Work is finished, merchants open for the day, firms expand and pay rent, transport operates (`ActorDay::finish_work`). | Demography applies diets under tiered rationing. |
| `ProvisionPurchase` | Every goods market clears. See below. | Finance pays support grants. |
| `PhysicalClose` | Production closes. Households heat their homes and eat (`ActorDay::close_production`). | Demography computes requirements before and mortality after. |
| `AccountsDecisions` | Firms total revenue and review prices (`ActorDay::update_accounts`). | Enterprise distributes profits to owners. |
| `Audit` | Transport closes its day. | The simulation observes, audits and commits registry changes. |

In every phase the economy's `Prepare` slot sets the day's heating need from the weather and refreshes construction demand, and research runs its systems in `Open` and `Close`. The property and landlord systems are stages of their own in `agents/src/property/`.

The per-actor economy logic is in `economy/src/phases/mod.rs`. `EconomyRuntime::schedule` in `economy/src/runtime.rs` registers the stages of each phase.

### Markets

Shopping, firm purchases, dealer restocking, broker introductions, hiring and road haulage all match through the market ladder (`core/src/operator/ladder.rs`). It takes a list of wants and a list of supplies and matches them in bulk, level by level:

1. Each spot on the map is its own market.
2. What is left over moves up to the town, then to two wider areas. Firms, workers and carters also get a level that covers the whole map.
3. Each want that is still open picks the nearest stall it can afford, for up to eight rounds. A stall is one price and one kind of seller on one spot.

A level splits into as many independent markets as it has places with trade, so a village is one market and a city is many. Within a market, running totals pair wants with supplies, so a million buyers on one spot clear in the same number of steps as ten. Cheaper sellers sell first, and buyers or sellers who could trade share a shortage in proportion to their amounts. Jobs and loads cannot be divided that way, so workers and clients take turns in a daily lottery.

A want carries a budget, a price limit, a freight rate and an access word. The access word says which kinds of seller it may use and which of those the price limit does not bind. A distributor's resale ceiling, for example, binds only when it buys from another distributor.

A day runs several hundred of these matches. Most cover a few thousand rows, where launches and readbacks cost more than the arithmetic, but with a million people a few cover 100,000 rows, where the arithmetic costs more. `core/src/operator/climb.rs` runs one step of the ladder, a climb, in seven launches and reads nothing back:

1. `Raise` lists the sellers with stock by place and numbers their stands.
2. `Seek` gives each buyer its stand. In a stall round with many stalls, a SIMD group of 32 threads splits the search for one buyer.
3. `LineUp` sorts the buyers by stand and totals both sides.
4. `Ration` works out where each row ends after a shortage is shared. The shared amounts add up to a closed form, so the totals are not scanned again.
5. `Meet` pairs the two sides, `Record` appends the trades to the book and `Settle` takes them off the open amounts.

`Raise`, `LineUp` and `Record` each run on a single workgroup, a crew of 256 threads. Above 8,192 rows they are shared between up to 32 crews (`core/src/operator/crews.rs`). Each crew handles its own part of the rows and leaves its totals in a table, and the next launch uses the totals of the crews before it to put every part in place. Buyers are lined up in three such launches: `Muster` sorts each crew's part by stand, `Merge` adds up the parts stand by stand, and `Seat` writes the joint line.

The device decides when a stall round ends, because a round without trades closes the rounds after it. The ladder reads back twice: the number of buyers and sellers when it opens, and the number of trades when it ends. When the last level has many stall rounds, only the first three are launched at first. The rest follow, with one more readback, if the third round still traded.

`Ladder::clear_together` clears many markets side by side under one set of rules. Each good is a stand with its own board and book, and the stands share the buffers of one `Square` (`core/src/operator/square.rs`). A table in the square says where each stand's rows begin, so one launch runs a step for every stand: each workgroup looks up the stand it belongs to. Stands whose sizes call for different steps get a square of their own, so each square launches only the steps its stands need.

`Bazaar::clear_all` clears several such groups at once, each under its own rules: households and firms use different levels and rank their buyers differently. The groups take their steps in turn and share the two readbacks.

Stands that share buyers and sellers must not promise the same coin or the same hour of work twice. Two tables keep count:

- `Pool` (`core/src/operator/pool.rs`) holds each buyer's cash. Goods have a priority, and the goods of one priority open together, a few rounds after the ones before them. A buyer's cash starts with its first need. When the next priority opens, each earlier good keeps what its unmet want may still cost and passes the rest on. A good can name an amount that has to be bought first: until a household has a day's bread, none of its cash moves on to fuel or anything later. Within one priority, cash is split by expected cost, and before the browsing rounds what is unspent is split again between the goods still wanted.
- `Room` (`core/src/operator/room.rs`) holds each seller's handling capacity and follows the same priorities. A good that opens later gets the staff time the earlier goods have not used, less a small allowance for their latecomers.

Then come two browsing rounds: a buyer who is still short looks at up to 128 random stalls anywhere on the map and picks the cheapest delivered offer.

Goods markets run in `economy/src/trade/`. `joint.rs` groups them into parties: one side of buyers, households or firms, with its goods in order of priority. `provision.rs` clears two fairs a day:

1. Necessities. Households buy grain and flour for their own kitchens and the bread they must eat, then, on freezing days, the fuel that keeps them from freezing. Firms buy construction work beside them.
2. Comforts and trade. Households buy the bread they would like, then fuel, then durable goods, then construction work. Firms buy all their other inputs beside them.

Households and firms clear side by side only where shops are separate from producers, because then no seller serves both sides. Elsewhere the firms clear on their own between the two fairs. Rent is collected after the second fair. A household's rent is held back from its fuel and durable budgets, so the money is still there.

For each party:

1. `Purses` (`markets/src/market/purses.rs`) estimates what every buyer wants of each good and what it should cost, and works out its share of the cash among goods of the same priority. The orders it works out are kept and reused when the buyers are listed. Merchants weigh a good by at most one day of its sales, or three days for staples.
2. `Assignment::side_by_side` (`markets/src/market/assignment.rs`) lists wants and stock for every good of every party and clears all the ladders at once. Shares go to the cheapest sellers first, so a shop's rank carries its full price, up to the price limit of 16,777,215. `handling.rs` gives a shop's handling capacity to its goods by expected sales.
3. Trades are posted in bulk, one good after another (`markets/src/market/posting.rs`). Trades are sorted by buyer, so one thread walks all the trades of one buyer. A good's orders are recorded right after its trades, because a dealer's sales are only known as a running total over all goods. A bread purchase also records the price paid and the shop.
4. Orders that can use a railway go into one manifest for all goods (`manifest.rs`). Track space is drawn by a daily lottery over whole orders, and orders that do not fit stay on the road.
5. Buyers who are still short report what they could pay for with all the cash they have left to the best seller they know, so that seller's demand forecast sees them. A shop that sold out of bread or flour also learns how much more the households it served wanted. A household still short of bread is marked with the reason: no stock in reach, too dear, or stock that went to others.

Kernels that run for several goods at once report faults to `Alarms` (`markets/src/market/alarms.rs`), one set of fault words per good. A shared fault buffer would make them wait for each other. `Alarms::sound` adds them to the control buffer at the end.

`ProvisionMarket::clear` clears a single market the same way, as a party of one good. Goods no longer settle order by order: `markets/src/settlement/` now holds only the hiring and payroll settlement.

Distributors buy from producers through `markets/src/market/producer_bids.rs`. Grain dealers collect from farms before anyone buys, so a farmer can spend the proceeds the same day. For other goods, the dealers restock last. Hiring is in `markets/src/market/hiring.rs`. A worker whose contract has ended stays with the old employer unless the ladder finds a better offer.

Labor and payroll go through `MarketClearing::clear_employment`. Retained workers and payroll propose directly, other workers are hired through the ladder, and both settle like any other order.

`ProvisionMarket::provision` in `economy/src/trade/provision.rs` runs the `ProvisionPurchase` phase:

1. Open the brokers' desks and quote transport.
2. Open a freight booking session with `Modes::open_trade`.
3. Clear the markets from `Scenario::goods_markets()`: grain collection, the necessities fair, the fair for comforts and trade, then household rent.
4. Close the booking session, apply seller feedback and haul freight with `Modes::haul`.

Bread and fuel clear in both fairs, as a `Minimum` visit and a `Choice` visit. Fuel is left out of the first fair unless it is freezing, and out of the second on days with no heating need.

### Faults, audit and rollback

Kernels cannot return errors. They set bits in a small control buffer instead.

- `ControlLayout` in `compute/src/storage/flags.rs` holds progress, one word per fault kind, a completion count and phase data.
- `FaultFlags` lists the kinds: arithmetic overflow, invalid coordinate, transit underflow or mismatch, unsettled commitments, payroll mismatch, research mismatch, property capacity and a request for more storage.
- `World::faults().check()` reads the words back and turns them into an error.

When a phase fails, `Lifecycle::advance_phase`:

1. Rewinds the clock to the last audited day.
2. Restores the audited copy of the state and calls `preserve(Restore)` on every subsystem.
3. Sets `RuntimeState::Fault { last_audited_day, message }`. A faulted simulation refuses to advance until it receives `SimulationCommand::Reset` or `Restore`.

The storage request is not an error: `CLAIM_CAPACITY` asks for more freight booking storage. `Lifecycle::with_replay` grows the buffer and replays the day from the audited state.

The `Audit` phase:

1. `Observer` in `simulation/src/reporting/observation.rs` runs the audit kernels in `markets/src/accounting/audit/` and reads one summary into an `ObservationSnapshot`.
2. `ObservationSnapshot::audit` checks conservation. Cash must equal opening cash. For every good, opening stock plus production must equal inventory plus transit plus goods used, consumed and spent on research.
3. The day counter advances and the next day's weather is set.
4. The registry commit runs. See below.
5. `StateTransfer::copy_audited(Save)` saves the new audited copy.

`Simulation::advance` checks faults in batches to avoid GPU readbacks. `Simulation::phase(phase, Trace::Record)` steps one phase at a time with immediate checks and records each decision in `PhaseEvidence`. Tests use it to compare recorded phases with whole days.

### Registry growth

The actor table changes at the audit boundary and nowhere else.

- During the day, kernels write requests: a new household, a move, a closure, an estate to settle, an expansion, or a new producer, distributor or store. Demography records births separately.
- `EnterpriseCommit::commit_enterprises` in `simulation/src/registry/commit.rs` collects them through `bad_econ_enterprise::propose` and decides between no change, births only, transitions, new entries or a full rebuild.
- `simulation/src/registry/` patches the actor table, spatial index and state columns in place when spare rows exist and rebuilds the tensors when they do not.
- The request and record formats that kernels write are in `world/src/registry/`.

## GPU compute layer

The simulation uses Burn and CubeCL. Functions marked `#[cube]` are Rust that CubeCL compiles to shaders for wgpu, with Metal on macOS and Vulkan elsewhere. `vendor/` holds patched CubeCL crates, wired in through `[patch.crates-io]`.

On Metal, `vendor/cubecl-metal/src/compute/stream.rs` queues launches and gives each one the first level that comes after everything it reads or overwrites. Launches on the same level run at the same time, so independent work overlaps without any marking in the simulation code. An idle GPU gets the queued work once it is four levels deep, and a busy one waits for deeper queues. Memory stays reserved until the launch that uses it is encoded, because two launches that share a scratch buffer would have to wait for each other.

### Device

`Device` in `compute/src/gpu/device.rs` wraps the CubeCL client.

- `Device::headless(workgroup)` opens the GPU. The workgroup size is the `--workgroup` option and defaults to 64.
- `tensor`, `record_tensor` and `empty` allocate buffers of 32-bit words.
- `read`, `read_range`, `read_ranges` and `read_ticks_into` read back to the CPU. Readbacks are metered, and benchmark reports include `readback_bytes`, because each one stalls the pipeline.
- `admit` and `reclaim_memory` enforce the `MemoryBudget` taken from the adapter. `MemoryEstimate::of(&scenario)` rejects a scenario that will not fit before anything is allocated.
- `capabilities` records the backend and the plane width. A few stages have plane variants that are used only when planes are 32 lanes wide.

### Systems

Every kernel in the workspace is a `#[system]` function together with the columns it touches. The macro generates its kernel, its bindings and its launch:

```rust
#[system(over = Actor, per = EachGood)]
#[access(writes(shipments, inventory, goods_transit), faults(TransitUnderflow))]
pub fn land_deliveries(mut row: ActorRow, good: At<EachGood>, clock: Clock) {
    let slot = clock.slot::<RingSlot>();
    let delivery = row.shipments(good, slot);
    if !equal(delivery, zero()) {
        row.add_inventory(good, delivery);
        row.sub_goods_transit(good, delivery);
        row.set_shipments(good, slot, zero());
    }
}
```

- `over = Table` runs once per row. With `per = Key` it runs once per row and key, and the keys of one row sit in adjacent lanes.
- `threads` runs once per thread of a tiling that the caller supplies. `raw` gives the body the whole `Partitioning`, for kernels that bind tile tensors or walk the space themselves.
- `Config<T>` is any launch argument. A system the schedule launches may only take constants that way (`impl Constant`). `Members` is the position of a thread in its workgroup.
- `Res<T>` and `ResMut<T>` are shared buffers that are not table columns. The schedule orders systems by them as it does by columns, and counts their bindings when it fuses. `BINDINGS` on the `Resource` says how many buffers the value holds.
- `filter = name` runs the system only over the rows that a `#[filter(over = Table)]` function admits. The rows are compacted once, dispatched indirectly, and kept until a column the filter reads is written.
- `#[access]` takes `reads`, `writes`, `faults`, `index`, and `every(Table)` for a system that chooses its columns at run time. Expanding a kernel that touches an undeclared column panics with the system and column name.
- A kernel is expanded only when it is missing from the shader cache. To check declarations, set `CUBECL_ENVIRONMENT` to an unused name. `BAD_ECON_TRACK_WRITES=1` also compares the state before and after every launch. It is slow, and tests that cap readback bytes fail under it.
- Economy systems take `Books` and `Control` from `world/src/host.rs` and are launched through `EconomyHost` or by the schedule.

The layer is in `compute/src/system/`, below the tables, so the parallel primitives use it too. `core` adds the parameters that need a `World`: rows, streams, indexes, faults, `Clock` and `Draw`. A system that needs none of them is launched with `dispatch(device, system, tiling, input)`:

```rust
#[system(threads)]
fn fill_keys(input: Config<KeyInput>, members: Members) { ... }

dispatch::<_, KeyInput>(device, fill_keys, Tiling::whole(ITEMS, rows, width), |_| KeyInputLaunch { ... });
```

#### Writing other rows

`Firms`, the parameter for a whole table, is read-only: `firms.at(row)` gives a view. Writing a row needs proof that no other thread holds it, as a `Unique<Firm>`:

- `row.own()` for the row the system runs over. It can travel in a record, and the system that reads the record may claim it.
- A `Unique<T>` column, for links that no two rows share.
- `Partition::own(owner, at)`, the members of a group whose owner this thread holds.
- `Unique::assume(row)` when the proof is outside the type system.

`firms.claim(unique)` then gives a writable row. Amounts that many threads post to one row go through `Pipeline::scatter`: `Posting::Credit` and `Debit` add and subtract the sum, `Lowest` and `Highest` keep the extreme. A system that runs once per key panics at expansion if it writes a column that has one cell per row.

#### Pipelines

A `Pipeline` is a stage made of streams: `from(system)`, `then`, `fill`, `sort_by`, `allocate` and `scatter`. `apply(operator)` runs any `Operator`, and `join(other).through(matching)` any `Matching` of two streams, such as `Clearing`. A later system reads the joined streams by position with `Records<R>`. `repeat_until_empty(limit, body)` launches rounds without waiting and stops once a round two behind reports an empty stream.

#### Identities, births and removals

A `#[identity]` column numbers rows for good. Rows keep their order, so the column stays sorted: `table.find(identity)` searches it in a kernel and `World::find` on the CPU. Births fill spare rows in place (`spare_percent`) and move the table only when it is full. All birth and removal pipelines of a day see the same state, and one readback fetches their counts.

#### Finding systems

Every `#[system]` registers itself under its module when the program links. `SystemSet::within("crate::module")` is all of them below a module, so a list of systems cannot go stale. `of`, `and`, `without` and `joined` build narrower sets.

#### Scratch memory

`schedule.transient::<T>(words)` declares a resource with no owner. The schedule allocates it at its first use, cleared, and lets another transient share the buffer after its last use. Reading one before it is written, or on days its writer may skip, is refused when the schedule compiles.

#### Tilings

A `Tiling` describes the work:

- `Tiling::over(dimension, extent, width)` describes the work: how many items, on which named dimension, in workgroups of which width.
- `.axis(dimension, extent)` declares further dimensions of the bound buffers.
- `.lanes(n)` launches several lanes per item.
- `.indirect(dispatches, slot)` takes the dispatch count from a GPU buffer, so the CPU does not read a queue length back.
- The `input` closure receives a `Binder` that binds tensors to the dimensions the kernel indexes.
- The `Device` keeps the prepared launcher of every tiling shape, so repeated launches of one shape do not plan it again.

### Storage

`compute/src/storage/` is the vocabulary that kernels and the CPU share.

- `words.rs`: `Ticks`, 64-bit unsigned arithmetic on pairs of 32-bit words. `plus`, `times` and `ratio` return `CheckedTicks`, a value with fault bits that the caller records into the control buffer.
- `rows.rs`: `word_layout!` declares a `#[repr(C)]` record and a word-offset constant per field, so both sides agree on a layout without repeating offsets.
- `codes.rs`: `word_codes!` enums that convert to and from `u32` codes.
- `flags.rs`: the control layout, `FaultFlags` and the kernel-side `KernelFaults`.
- `tiles.rs`, `segments.rs`, `layout.rs`: buffer views, contiguous ranges and word-size constants.

### Parallel primitives

`compute/src/parallel/` holds the building blocks that the market kernels compose: prefix scans (flat up to 65,536 elements, hierarchical above), reductions, sorting, scatter, grouping, search and bit utilities. `crew.rs` has the single-workgroup versions: one workgroup of 256 threads splits a list into chunks, so a short list is scanned or fully sorted in one launch. `KeyGroups::sort` picks that route for up to 8,192 items.

### Snapshots

`compute/src/gpu/snapshot.rs` implements the audited copy. `AuditedBuffer` holds the copy and `SnapshotCopy` saves it. On devices with 32-lane plane operations the save is sparse: it skips blocks of the delivery ring that are known to be empty.

### The ledger

Inside a kernel, state is read and written through `EconomyView` and `Ledger` from `world/src/state.rs`:

```rust
let cash = economy.ledger.value(Field::Cash, id);
economy.ledger.set(Field::BusinessOpeningCash, id, cash);
let stock = economy.ledger.good_value(GoodAccount::Inventory, kind.bits(), id);
```

When the good or slot is only known at run time, `LedgerField` in `world/src/field.rs` names the cell. It knows which columns it can reach, so these accesses are checked against `#[access]` too.

`EconomyConfig` in `world/src/configuration.rs` is the scenario as the GPU sees it. `EconomyParameters` in `world/src/parameters.rs` carries the phase, day, market, round and counts of one launch.

## Crate by crate

### domain

| Module | Holds |
| --- | --- |
| `scenario.rs`, `scenario/` | `Scenario`, `ScenarioConfig`, generation, the opening state, versions. |
| `state.rs` | `State`, `Field`, `StateLayout`, the state hash. |
| `actors.rs`, `cohorts.rs`, `population.rs`, `households.rs` | Actors, identities, cohort layout, authored populations, household policy. |
| `goods.rs`, `industry.rs`, `resources.rs`, `supply.rs`, `prices.rs` | The 22 goods and their inputs, production methods, the resource map, starting demand and prices. |
| `phase.rs`, `calendar.rs` | `Phase`, `Market`, the 365-day calendar, weather and harvest. |
| `demography.rs`, `employment.rs`, `payroll.rs`, `bargaining.rs` | People, mortality, hiring terms, taxes, bargaining. |
| `enterprise.rs`, `company.rs`, `commerce.rs`, `food.rs` | Firm lifecycle, ownership, companies, commercial networks, food policy. |
| `property.rs`, `landlords.rs`, `rent.rs`, `railway.rs`, `finance.rs`, `research.rs` | Configuration and records for the optional institutions. |
| `observation.rs`, `diagnostics.rs`, `inspection.rs` | `ObservationSnapshot`, economy diagnostics, single-actor inspection. |
| `checkpoint.rs`, `audit.rs`, `arithmetic.rs`, `ledger.rs`, `codes.rs`, `policy.rs` | Checkpoints, `StateAudit`, checked arithmetic and draws, tick layout, word codes, `PerMille`. |

### compute

| Module | Holds |
| --- | --- |
| `gpu/device.rs`, `gpu/memory.rs`, `gpu/capabilities.rs` | The device, memory budget and backend capabilities. |
| `system/` | `System`, `Config`, `Unit`, `Stage` and `dispatch`, `Tiling`, `Binder` and the named dimensions. |
| `gpu/snapshot.rs`, `gpu/tensor.rs`, `gpu/control.rs`, `gpu/clear.rs` | Audited snapshots, tensor copies, control-word decoding, clearing. |
| `gpu/random.rs`, `gpu/floats.rs`, `gpu/profiling.rs` | Kernel-side draws, float helpers, day-span timing. |
| `parallel/` | Scans, reductions, sort, scatter, group, search, single-workgroup crews. |
| `storage/` | Words, ticks, layouts, codes and fault flags. |
| `testing.rs` | One shared device for tests, behind the `testing` feature. |

### analytics

A standalone solver. An `AnalysisRequest` gives sparse goods and labor matrices, weights and final demand. `AnalysisRequest::run` returns goods values, gross requirements, occupational hours and optional research, reproduction, comparator and valuation results. It uses `f32` on the GPU and reports its profile as `CubekF32V2`. The simulation does not depend on it.

### world

| Module | Holds |
| --- | --- |
| `world.rs`, `subsystem.rs`, `clock.rs`, `recovery.rs`, `faults.rs` | `World`, `Subsystem`, `Slot`, `Turn`, the clock, audited buffers and fault checks. |
| `tables.rs`, `field.rs`, `shape.rs`, `host.rs` | The `Actor` and `Firm` tables, `LedgerField`, how columns are stored on the device, and `EconomyHost`, which launches systems. |
| `buffers.rs`, `state.rs`, `layout.rs`, `columns.rs`, `scratch.rs`, `flags.rs` | The economy tensors, `EconomyView` and `Ledger`, actor and summary layouts, scratch regions, control-word positions. |
| `configuration.rs`, `parameters.rs`, `policy.rs` | `Configuration` and `EconomyConfig`, `EconomyParameters`, constants such as `MATCHING_ROUNDS`. |
| `spatial.rs`, `regions.rs` | The spatial index and the 16×16 regional directory. |
| `towns.rs` | Groups occupied ground into towns and joins nearby towns into two wider levels. `TownIndex::markets` lists the levels the market ladder climbs and `TownIndex::nationwide` adds the whole map. Towns are regrouped every 30 days and saved in `State::ground`. |
| `firms.rs`, `fatigue.rs`, `bargaining.rs`, `dispatch.rs` | Shared firm helpers such as `ShiftBudget`, fatigue, bargaining tables. |
| `commerce/` | The tables behind producer bids and commercial networks: the broker list and the record of sellers who ran short. |
| `registry/` | Request and record formats for registry changes. |
| `transport/` | The transport contract. See [Transport](#transport). |

### agents

- `households/`: `food.rs` (rations and pantry), `heating.rs` (fuel choice), `home_production.rs` (household farms, baking and paid work).
- `production/`: `enterprises.rs` (firm policy, method choice, expansion), `farming.rs` (farm plans, planting and wheat offers), `milling.rs` (mill ratings and steam).
- `property/`: `mod.rs` (sites and plots), `landlords.rs`, `lettings.rs` (the daily lettings market), `rent.rs`.

### markets

- `market/`: `assignment.rs` (who buys from whom), `posting.rs` (bulk payments), `hiring.rs` (jobs), `proposals.rs`, `producer_bids.rs`, `orders/`, `sorting/`, `pricing.rs`, `distribution.rs` (merchants), `demand.rs`, `feedback.rs` (seller demand signals), `construction.rs`, `eligibility.rs`, `work.rs` (`MarketWork`, the market scratch buffers).
- `market/search/`: the proposals and success bitmap that keep hiring and payroll orders in settlement order (`mod.rs`, `success.rs`), and the sampled shop prices that households compare (`quotes.rs`).
- `market/exchange/`: commercial networks. `brokerage.rs` finds brokers for trades between strangers, `desks.rs` sets their rates and staffing, and `relationships.rs` keeps the portfolios. An `AddressBook` spreads a buyer's 32 portfolio slots over a SIMD group, so each trade is compared with all of them at once.
- `households/`: `consumption.rs`, `employment.rs`, `mobility.rs`.
- `settlement/`: hiring and payroll batches, grouped settlement where wages are bargained, events and tax withholding.
- `accounting/`: the audit and summary kernels behind the daily observation.
- `stage.rs`: `EconomyStage`.

### economy

- `runtime.rs`: `EconomyRuntime`, its `Subsystem` implementation and the stages it registers.
- `systems.rs`: the market systems, and which one each `EconomyStage` launches.
- `phases/`: `ActorDay` and the per-actor systems of each phase.
- `trade/`: `Markets`, `MarketContext`, `MarketClearing`, `MarketRound`, preparation, settlement, `ProvisionMarket`, the joint fairs (`joint.rs`) and feedback.
- `buffers.rs`: binds the economy buffers to a stage launch.

### demography, enterprise, finance, research

- `demography`: `lib.rs` has the person record layout and policy tables, `runtime.rs` has `DemographyRuntime`, `kernels.rs` has the daily stages (observation, diet, requirements, mortality), and `cohorts.rs` and `households.rs` are the two population models.
- `enterprise`: `runtime.rs` has `EnterpriseRuntime`. `management.rs` and `ownership.rs` declare the tables of owners and shares with the systems that pick each owner's active firm and pay dividends. `shares.rs` covers the split of an estate. `formation.rs` and `opportunities.rs` cover new firms, `acquisitions.rs` covers takeovers, `companies.rs` gives the monthly bids each company's sites so a bidder can check its size and lines, `settlement.rs` covers estates and `transitions.rs` covers lifecycle changes.
- `finance`: `tables.rs` declares banks, loans, contract terms and support claimants. The balances lie over the cells the saved state reserves for them. `bank.rs` has the systems that lend, collect and audit, `support.rs` the pipeline that shares out the treasury and `credit.rs` the lending limits. `lib.rs` has `FinanceRuntime`, its stages and its observation. It is the model for a subsystem built only from tables, systems and pipelines.
- `research`: `tables.rs` declares labs, methods, projects, machines, natural stocks and strikes. Each has a table of fixed rules and, where something changes, a table of state. The state tables share one buffer, so a day is saved with one copy. `labs.rs`, `equipment.rs`, `strikes.rs` and `audit.rs` hold the systems, `nonlinear.rs` the hazard curve. `encoding.rs` turns a configuration into rows and its hash, and `snapshot.rs` reads the saved form, which orders consumption by lab where the table orders it by good.

### simulation

- `lib.rs`: `Simulation`. Its public surface is `new`, `from_checkpoint`, `advance`, `phase`, `command`, `observe`, `inspect`, `download`, `checkpoint` and `set_shop_discovery`.
- `runtime/`: `lifecycle.rs` (running the phases, faults, replay), `day.rs` (the compiled schedule), `checkpoint.rs` (`StateTransfer`), `memory.rs` (`MemoryEstimate`), `mod.rs` (`RuntimeState`, `SimulationCommand`, `PhaseTiming`).
- `registry/`: registry growth, described above.
- `reporting/`: `observation.rs` (`Observer`) and `company_report.rs` (the viewer's company ranking).
- `economy_tests/`, `demography_tests.rs`, `enterprise_tests.rs`: unit tests that need a whole `Simulation`.

## Transport

The contract is in `world/src/transport/`, so markets and the economy never name a concrete mode.

- `route.rs` has the vocabulary: `Mode`, `Delivery { buyer, seller, trip }` and `Route { mode, operator, days, fee }`.
- `TransportMode` is the GPU side, a `#[cube]` trait: `networked`, `offer`, `demand`, `crews` and `revenue`.
- `TransportRuntime` is the daily lifecycle on the CPU: `run(stage)` for quotes, operations and close, `open_trade` and `close_trade` around the goods markets, `consign` to book rail capacity for the trades of a fair, `haul` after the market, and `reserve` to grow booking storage.
- `Transport` builds each mode's network data from a scenario and a state.

The implementations:

- `cartage` provides `Roads`: road tariffs, the freight payment split, cart crews, and the haulage that matches waiting loads with carters after the market. Network modes use it for their access legs.
- `freight` provides `Railways`: network construction, route and quote kernels, track crews and upkeep, and capacity booking during trade.
- `routing` composes them as `Modes = Both<Roads, Railways>`. `Both` implements both traits by delegating to its two members. `routing::route` starts from the road route and replaces it with a network offer only when that offer is both faster and cheaper. `Transports` builds every network.

Markets and the economy reach transport only through `routing`.

## Viewer

`bad_econ_viewer::run(scenario, workgroup, mode)` builds a Bevy app.

- The simulation runs on its own thread with its own headless `Device` (`worker.rs`).
- The UI sends `Control` messages over a channel: simulation commands, inspection requests, speed changes and comparison runs.
- The worker publishes into `SharedDisplay`, a mutex around the latest snapshot, the history, the inspection and the company list. It bumps a revision and wakes the event loop, so the UI redraws only when something changed.
- Speeds are one day every 2 seconds, one every half second, or no delay.

| Module | Holds |
| --- | --- |
| `model.rs` | Chart definitions. The `charts!` list builds the `Chart` enum and a `ChartSpec` per chart, each a set of lines computed from `ObservationSnapshot`. Add a chart here. |
| `ui.rs`, `presentation.rs` | Widgets and `UiAction`, and the dashboard rendering. |
| `graph.rs`, `graph/history.rs` | Plots and the time-range history. |
| `atlas.rs` | The regional survey with its site-density and bread-shortage layers. |
| `companies.rs` | The company ranking page. |
| `cabinet.rs`, `railway.rs`, `theme.rs` | The register cabinet and artwork, the governor dial that shows run state and speed, light and dark themes. |
| `feedback.rs`, `pacing.rs` | Sound cues and flashes, and the redraw cadence. |
| `verification.rs` | The scripted self-check behind `view-check`. |

`view-check` opens the same window, drives it with a synthetic pointer, captures screenshots and exits with an error if a step fails.

## Command line

`src/main.rs` defines the commands with clap. `run` is the default, so `cargo run --release -- --days 30` is the same as `cargo run --release -- run --days 30`.

| Command | Purpose |
| --- | --- |
| `run` | Advance the economy and report the last day. |
| `scenario` | Print the generated or loaded scenario configuration. |
| `benchmark` | Measure startup and daily throughput. |
| `analyze` | Run an analysis request. |
| `explain-schedule` | Print the compiled day schedule and why each stage is where it is. |
| `view` | Open the viewer. Needs `--features viewer`. |
| `view-check` | Drive the viewer through its self-check. Needs `--features viewer`. |

```sh
cargo run --release -- run --days 365 --output year.json
cargo run --release -- run --scenario scenarios/institutions.json --days 12
cargo run --release -- run --days 30 --trajectory days.jsonl --checkpoint save.json --checkpoint-every 10
cargo run --release -- run --restore save.json --days 30
cargo run --release -- scenario --people 50000 --output my-scenario.json
cargo run --release -- analyze --analysis scenarios/analysis.json
```

Options that choose the world, accepted by `run`, `scenario`, `view` and `view-check`. `benchmark` takes the same ones except `--people` and `--households`:

| Option | Purpose |
| --- | --- |
| `--scenario PATH` | Load a scenario file instead of generating one. |
| `--people N` | Starting population. Defaults to 10,000. |
| `--households N` | Generate the older household-based population instead. |
| `--seed N` | Generation seed. Defaults to 42. |
| `--economy industrial\|agrarian` | Defaults to `industrial`. |
| `--experiment NAME` | `baseline`, `shortage`, `transport` or `concentrated`. |
| `--worker-cohort-size N`, `--farmer-cohort-size N` | 10 through 100. Both default to 10. |

Options for `run`:

| Option | Purpose |
| --- | --- |
| `--days N` | Days to advance. Defaults to 10. |
| `--output PATH` | Write the final report as JSON instead of printing it. |
| `--trajectory PATH` | Write one `ObservationSnapshot` per day as JSONL. |
| `--checkpoint PATH` | Save a checkpoint at the end. Add `--checkpoint-every N` to also save every N days. |
| `--restore PATH` | Resume from a checkpoint instead of a scenario. |

The `run` report holds the last snapshot, the opening totals, the per-phase timings of the last day, readback bytes and memory use.

`run`, `benchmark`, `analyze` and the viewer commands also take `--workgroup N`, the GPU workgroup size. It defaults to 64.

Options for `benchmark`:

| Option | Purpose |
| --- | --- |
| `--sizes A,B,C` | Populations to generate. Defaults to `10000,100000,1000000`. |
| `--scenario PATH`, `--restore PATH` | Benchmark one scenario file or checkpoint instead. |
| `--days N`, `--warmup N` | Measured days and warm-up days. Default to 10 and 2. |
| `--determinism verified` | Rerun from the same start and require the same final state hash. |
| `--output PATH` | Write the reports as JSON. |

The experiments change the generated world:

| Experiment | Effect |
| --- | --- |
| `baseline` | The default. |
| `shortage` | Firms start with no stock buffer. |
| `transport` | Shipments travel more slowly. |
| `concentrated` | Generated actors and the first resource patch are placed at the center of the map. |

Other tools are cargo examples:

```sh
cargo run --release --example inspect_economy -- --households 1000 --days 365
cargo run --release --example audit_throughput -- --output target/audit.json
cargo run --release --example analytics_throughput -- --output target/analytics.json
```

## Scenario files

A scenario file is a serialized `ScenarioConfig`. `cargo run --release -- scenario` prints one that you can edit.

| File | Contents |
| --- | --- |
| `baseline.json`, `shortage.json`, `transport.json`, `concentrated.json` | The agrarian economy with one million people and 10,000 firms, one per experiment. |
| `industrial.json` | A small industrial economy with rent, a food policy and research. |
| `custom-population.json` | Three authored households and three firms. |
| `institutions.json` | Payroll taxes, bargaining, finance and research on an authored population. |
| `property.json` | Companies, land and housing. |
| `railway.json` | A railway on an authored population. |
| `analysis.json` | Not a scenario. It is the request for `analyze`. |

The main groups of fields:

- **World**: `economy`, `seed`, `people` or `households`, `cohort_sizes`, `landless_share`, `firms`, `map_size`, `resources`, `experiment`.
- **Distance**: `search_radius`, `commute_speed`, `shipment_speed`, `railway`.
- **Production**: `capacity`, `packet_output`, `packet_minutes`, `shifts`, `work_cap`, `buffer_days`, `coverage`.
- **Money and prices**: `household_cash`, `firm_cash`, `wage`, `prices`, `minimum_price`, `distribution_rate`, `forecast_weight`.
- **Behavior**: `behavior`, `household_policy`, `demography`, `food`, `household_production`, `entrepreneurship`, `expansion`.
- **Authored actors**: `population`, `distributors`, `stores`, `ownership`, `companies`, `land_access`, `working_conditions`.
- **Optional institutions**: `payroll`, `rent`, `property`, `finance`, `research`, `bargaining`, `commercial_networks`.

One field is simulation state and can change between days. `behavior.shop_discovery` is the chance per mille that a household notices each other reachable bread seller. `Simulation::set_shop_discovery` changes it and checkpoints keep it.

## Testing and benchmarks

Every test opens the real GPU. `.cargo/config.toml` sets `RUST_TEST_THREADS=1` because the tests share one device.

| Alias | Runs |
| --- | --- |
| `cargo gpu-fast` | Six named smoke tests from the integration binary: railway freight, demography rollback, fault rollback, checkpoint tampering, steel production and actor rows. |
| `cargo gpu-full` | `cargo test --workspace --all-features --lib --tests` with one test thread. |
| `cargo gpu-tests` | The same set through `examples/gpu_tests.rs`. |
| `cargo gpu-10m` | The 10-million-person benchmark. |

`gpu-tests` builds the test binaries, lists every test, and balances them across four shards using the timings in `target/gpu-test-times.json`. Each shard runs in its own thread and writes `target/gpu-tests/shard-N.log`. The run fails if any test failed or did not run. Pass `--shards N` to change the count.

Where the tests live:

- `tests/` holds the integration tests, one module per topic, compiled as a single binary through `tests/integration.rs`. `tests/support/fixtures.rs` has `ScenarioFixture`, a builder that turns one mechanism off at a time: no births, fixed prices, no entrepreneurs.
- `crates/simulation/src/economy_tests/`, `demography_tests.rs` and `enterprise_tests.rs` test kernels that need a whole `Simulation`.
- Smaller crates keep `#[cfg(test)]` modules beside their code.
- Tests get their device from `bad_econ_compute::testing::device(workgroup)`, which opens the GPU once per process.

Golden tests in `tests/golden.rs` hash the state and the snapshot after each day and compare them with `tests/golden/*.json`. They cover generated economies, each experiment, the scenario files, recorded phases against whole days, and a checkpoint resume against an uninterrupted run. After an intended change to the model, regenerate the files:

```sh
BAD_ECON_BLESS=1 cargo test --locked --test integration -- --test-threads=1 golden::
```

Reference tests in `tests/reference.rs` compare a digest of every changed column after each phase, for three days of five scenarios, with `tests/reference/*.json`. When a change alters results by accident, the first differing phase and column point to the cause. Regenerate them with `BAD_ECON_BLESS_REFERENCE=1`.

A few tests are `#[ignore]` because they are slow or large: a billion people as cohorts, five harvests at 10,000 people, a buffer above 2 GiB, and two throughput benchmarks.

Benchmarks:

- `benchmark` splits startup into scenario, device and simulation setup and reports the median and slowest measured day.
- `gpu-10m` measures 60 days after four warm-up days with 10 million people, seed 40, and both cohort sizes set to 10. It checks the final state against a separate run. The report counts calls to CubeCL read APIs made through the simulation device helpers on the benchmark thread during the measured days. For other cohort sizes, pass `--worker-cohort-size` and `--farmer-cohort-size` to `benchmark` directly.
- Set `BAD_ECON_PROFILE_DAY_SPAN=1` to make `benchmark` print a `DAY_SPAN` record with the device time and fixed-price output of each day listed in `BAD_ECON_PROFILE_DAY` (comma-separated, default 30).
- To time day advancement in the viewer worker with one million people, run the release benchmark below. It measures 60 days after two warm-up days and includes publishing each daily snapshot. Rendering and playback delays are outside the timer.

```sh
cargo test --locked --release -p bad_econ_viewer --lib benchmark_million_people_viewer_days_on_gpu -- --ignored --nocapture
```

## Model reference

These are the detailed rules of the model, grouped by topic. Each topic names the code that implements it. Paths are relative to `crates/`.

### Work and migration

Code: `markets/src/households/employment.rs` (wages, vacancies, end of the working day), `markets/src/households/mobility.rs` (moving), `markets/src/market/proposals.rs` (job proposals), `world/src/fatigue.rs`, `domain/src/employment.rs` (hiring terms), `domain/src/shifts.rs` (working days by trade).

- **Wages.** Generated industrial employers raise wages by one tick when yesterday’s vacancies persist into today’s hiring plan. The higher rate must fund the planned shifts and leave committed working capital available. At monthly review, they can cut offers by one tick when orders are weak and stock is excessive. Firms reserve rent and arrears before posting a wage. A temporary cash shortage caps the offer for a shift. When cash recovers, the firm can again offer its standing wage.
- **Shifts.** Generated industrial economies give each trade its working day around 1850, and every worker in a recipe's crew works one shift of the trade. Textile mills and farms work 10½ hours: the 1850 Factory Act set six to six with an hour and a half for meals, and farm labourers kept the same summer hours. Collieries, ironworks, flour mills and warehouses work 12 hours. Building, woodworking, engineering and glassworks work 10, the London builders' maximum from 1834. Bakehouses, needlework and shops work 14. A worker's day is capped at the longest shift plus a full commute, and the rest of the day is reserved. Other scenarios keep one packet per worker, and railway carting crews still work 60-minute shifts.
- **Recipes.** Each industry in a generated industrial economy has one recipe per building and day (`BuildingRecipe` in `domain/src/recipes.rs`), like a production method per building level: the building's crew each works a shift, and the batch turns its inputs into its output. Labour settlement only counts the shifts a firm hires (`CrewShifts`). After the labour market, each firm turns every completed crew into a batch, as far as its input stock allows, and carries the leftover shifts into the next day (`ActorDay::produce_batches`). Units are abstract. Each input's amount is set so that it costs its share of the output's value at opening prices, using shares for Britain around 1850: iron ore 20% and coal 35% of bar iron (Kane's Staffordshire cost sheet); flax 35% of linen (McCulloch, 1854); raw cotton 30% and dyes 3% of cotton cloth (Ellison and McCulloch put cotton at 26–37% between 1844 and 1861); cloth 40% and linen 10% of clothes (materials were 56% of the clothing trades in 1907); clothes 45% and dyes 3% of luxury clothes (raw silk was 40% of silk goods in 1836); timber 40% of furniture (materials 43% in 1924); timber 17% of a builder-day (timber-like imports were 16.5% of construction in the 1841 input-output table). Tools (iron 50%, wood 5%), glass (coal 15%), locomotives (steel 45%, tools 5%), luxury furniture (furniture 45%, glass 5%) and tools in furniture (3%) are estimates where sources give only group totals. Outputs follow 1851 census employment against opening demand: a colliery of 100 makes 9,700 units a day, an ironstone mine of 30 makes 950, a sawmill of 4 makes 2,550, a bakery of 3 makes 1,280 loaves from 500 kg of flour, a weaving shed of 10 makes 20 units of cloth and a tailor's shop of 6 makes 5 of clothes. Construction stays one builder-day per worker, so its tools, about 3% of the day's cost, round to none. Mills, farms, merchants, railways and other scenarios keep one worker per batch.
- **Farm households.** Generated industrial populations start with 51.1% of households landless, the share of England and Wales living in urban districts at the 1851 census. The scenario's `landless_share` (per mille) overrides it. Other generated populations default to half. Farm and landless households are interleaved evenly in registry order. Each member of a farm household holds a one-hectare plot farmed under the Norfolk four-course rotation, so a quarter of it grows wheat each year. Generated people follow a nineteenth-century age structure: about a third are children and about a twentieth are past working age. Farm households review paid industrial work monthly and give up their plots only when paid hours displace cultivation and earnings and savings cover food, fuel, rent and moving costs. Short shifts can fit around farm work.
- **Contracts and fatigue.** Worker cohorts accrue fatigue from minutes worked per eligible worker. Landless farm workers have annual contracts and can take temporary work on idle days. Plot holders take farm work by the day, miners sign for 30 days and other regular hires for 14.

Sources: [Historical farm hiring](https://doi.org/10.1093/ehr/cep178) · [Industrial contracts](https://www.nber.org/system/files/working_papers/w17051/w17051.pdf) · [1850 Factory Act](https://www.spartacus-educational.com/IR1850.htm) · [Farm labourers' hours](https://seatonrosshistory.org.uk/?p=3886) · [1842 mines report](https://www.ncm.org.uk/app/uploads/2023/02/1842-Commission.pdf) · [Puddlers' shifts](https://en.wikipedia.org/wiki/Puddler) · [London builders, 1859](https://en.wikipedia.org/wiki/London_builders%27_strike_(1859)) · [Journeymen bakers, 1849](https://api.parliament.uk/historic-hansard/commons/1849/jul/17/the-baking-trade) · [Dressmakers, 1843](https://archive.spectator.co.uk/article/18th-march-1843/14/employment-for-middle-class-females) · [Shop hours, 1882](https://archive.spectator.co.uk/article/10th-june-1882/3/the-movement-in-favour-of-the-early-closing-of-sho)

### Food and fuel

Code: `agents/src/households/` (food, heating, home production), `markets/src/households/consumption.rs`, `markets/src/market/assignment.rs`, `markets/src/market/distribution.rs`, `agents/src/production/farming.rs`, `domain/src/calendar.rs`, `domain/src/food.rs`.

- **Household shopping.** Households buy bread and heating fuel before discretionary goods. They compare fuels by price per unit of heat at the posted prices within their market. For bread, each household remembers the shop where it last bought and each day notices every other reachable bread seller with probability `behavior.shop_discovery` per mille (1000 by default, meaning full local information). It buys at the cheapest shop it knows and asks around for the cheapest reachable offer only when none of those can serve it. The discovery rate is simulation state: `Simulation::set_shop_discovery` changes it between days and checkpoints keep it. Their pantry target covers two shopping cycles at the configured coverage. A household in the industrial economy wants at most two portions of bread per person a day, however much it earns. When bread is short, the families who could buy it share it in proportion to their orders, and a daily draw from the scenario seed decides who gets the odd loaves. A family can take a partial order and buy the rest at another affordable shop.
- **Luxury goods.** In the industrial economy, households with cash beyond 30 days of food and rent shop for luxury clothes and furniture every day. Their target holding is what 1/180 of that spare cash per day buys over the good's use cycle, so the richest households, mostly firm owners, buy the most.
- **Flour and bread.** Only mills turn grain into flour. Farmers buy flour to bake at home. Landless households buy finished bread.
- **Farms and grain sales.** Crop farms sell stored harvests year-round. Farming households keep seed grain and adjust planting to their food budget, stored grain, recent sales and paid work. In the generated industrial economy, farmers live at village grain markets served by mills and bakeries. Farm households and commercial wheat farms offer surplus wheat to distributors through the market ladder, which starts on their own spot and widens to the nearest distributor that can cover the delivered price. At their monthly price review, farming households compare unsold grain with expected sales. The markdown floor uses gross wages and cartage earnings per paid minute over the review period, or the scenario minimum for households with no paid work. Farmers spread sales over the days until the next harvest and can offer more wheat to pay for food. Households short of food money sell first at every level. Within each group, sales are shared in proportion to the grain offered.
- **Grain dealers and mills.** Grain dealers start with working cash for a year of grain purchases, enough handling capacity to buy during harvest, and the stock their harvest calendar asks for on the opening date. They hire workers to handle wheat bought from households and resell it to mills. Mills can also buy directly from commercial wheat farms with at least 100 hectares, counting occupied farmland. Grain dealers specialize in farm procurement.
- **Distributors.** Distributors buy from producers and other distributors, warehouse goods, and deliver to stores and businesses. Buyers compare sellers by asking price plus cartage, and the ladder serves the nearest markets first. A distributor buys from another warehouse only when its own selling price covers the purchase, collection freight and handling. Cheaper shipments bring down wholesale asking prices as they move through connected markets.
- **Stores and merchants.** In new industrial economies, households buy bread, flour, heating fuel, clothing and other household goods at stores. Stores with fewer than 50 installed worker slots buy their merchandise from distributors. At 50 slots a store can also buy directly from producers. Stores and distributors each keep their own inventory, product quotes, cash, and paid handling capacity. Generated stores and general wholesalers open with stocks of household goods based on expected demand, priced at cost plus handling and the site's margin. A merchant whose flour price has fallen below what the flour cost it keeps enough back for its forecast customers instead of selling it all to one buyer. Workers can handle successive batches in one paid shift, up to the available workday. In generated industrial economies a batch is a whole shift: 14 hours in shops and 12 in warehouses. Merchants count funded household bread and flour requests at the seller that received them, including the unfilled part of a partial sale. A retry at the same seller updates its outstanding request. Stores count unfilled fuel orders after households finish shopping for the day. Merchants price every product by what sells. Each day a merchant raises a product's price when orders went unfilled and cuts it when unsold stock built up past the days of stock it keeps, by up to about 5% a day, in proportion to the unfilled orders or the surplus against its daily demand. What it paid does not enter the price, and there is no floor at cost. A grain dealer spreads its shortfall or surplus over the days left until harvest, as farms do. A product with nothing on the shelf moves toward the going price: the cheapest delivered price among nearby dealers that have it in stock, or what restocking it would cost plus handling, whichever is higher. A merchant pays at most its own selling price minus its handling cost, whether it buys from a producer, another dealer or a farm. The site margin no longer sets prices after opening: brokers still base their commission markup on it and merchants use it to split restocking cash across products. Merchants close when they cannot cover payroll and rent, like other firms.
- **Warehouses.** Each merchant's building units hold a fixed amount of stock: enough for its opening stock, or the stock it is set up to carry if that is larger, plus 25% spare. New merchants get room for three days of their opening demand plus the delivery window. Goods take different space (`Good::storage_decilitres`): a kilogram of grain 1.3 litres, a kilogram of flour 1.7, a loaf of bread 1.6, a unit of coal 1.9, wood and tools 3, iron and steel 0.2, raw flax and cotton 2.5, linen and cloth 0.5, clothes 4, glass 2, dye 1.3, furniture 300, luxury furniture 400 and a locomotive 50,000. Construction, housing and railway service take no space. Only grain and flour have physical units in the model, so the other figures are estimates. A merchant cannot order more than its free space holds, counting goods on the way. When it cannot fit the restock it wants, a merchant whose owner expands adds one building unit at a time. Until its yearly repairs are done a merchant takes in no new stock.
- **Business rent.** Every firm except landlords pays the scenario's daily firm rent for each building unit it has, so a bigger firm pays more. A firm's units are its worker capacity divided by its unit crew, rounded up.
- **Repairs.** Every building needs construction work each year equal to 1.5% of the work it took to build: Chadwick's 1842 returns put cottage repairs at 1 to 2% of building cost a year. A landlord's plot of 8 homes needs 4 builder-days a year. Repairs fall due on a date spread across the year by site, and a new firm first owes them a year after it opens. Firms and landlords buy the work from builders like any other construction. Railways keep their track with their own materials instead.
- **Harvest and reserves.** The default harvest runs from 28 September to 27 October. When the gap between harvests exceeds the delivery window, distributors forecast wheat, flax, cotton and dye stocks for the date an order can arrive. They build their off-season reserves over the harvest, up to their configured stock coverage. Industrial wheat farms use the Norfolk four-course rotation and reserve enough payroll to reap what they plant.

Source: [Historical wheat yields](https://www.gutenberg.org/ebooks/16594)

### Commercial networks

Code: `markets/src/market/exchange/`, `world/src/commerce/`, `domain/src/commerce.rs`.

- **Relationships.** New industrial scenarios enable commercial networks. Firms keep up to four suppliers and four broker memberships per input within a 32-entry portfolio. The recorded value of trades determines which relationships firms retain when their portfolios are full and decays over 90 days. Every firm trade that clears is remembered.
- **Introductions.** The ladder decides who buys from whom. A trade between firms in different towns that do not know each other needs a broker. Each such trade looks for a distributor with desk time left, and the cheapest commission wins. The supplier ships directly to the buyer. A trade that finds no broker still goes ahead without a fee.
- **Commission and desk labor.** Each broker starts at a 2.5% commission and moves one quarter of the way toward its target after each trading day, rounding the step up to a whole per-mille point. The buyer pays commission on the transaction total. Brokerage draws on the distributor’s paid handling labor. The first settled order opens the desk for 15 minutes, each order takes one administrative minute, and each unit takes handling time from the distributor’s production method. Setup and rounding are shared across goods and rounds within a day. The target covers labor at the broker’s wage on settled turnover, with the distributor’s markup adjusted for capacity use and repeat business. Rates range from 0.5% to 15%. An experienced desk with no turnover experiments with a lower rate every seven idle days. After fourteen consecutive idle days or days of losses at the rate cap, it offers service once a week. Distributors forecast service work from the introductions they made and their share of those that nobody could serve. They add that work to merchandise staffing within their cash and installed capacity. The quoted rate also applies at settlement.
- **Configuration.** Scenario files can set `commercial_networks` to `"disabled"`, `"relationships"` for supplier memory, or `"enabled"` for supplier memory with paid brokerage. `"information"` is still accepted and keeps supplier memory without brokers.

### Flour mills

Code: `agents/src/production/milling.rs`, `domain/src/food.rs`.

Each production unit of a mill is one mill. A fully supplied mill with enough workers and orders can produce 2 tonnes of flour per seven days with one pair of windmill stones and a crew of 1, 10 tonnes with a two-pair tower windmill and a crew of 4, or 24 tonnes with a four-pair watermill and a crew of 9. A mill's crew decides its type. A tower windmill or watermill that adopts steam power can run five pairs of stones and produce 32 tonnes per week when it has equipment, coal and wheat. Generated mills are tower windmills, and new millers build traditional windmills. Each tonne of flour uses 1.25 tonnes of wheat. Generated industrial food economies use these ratings. A scenario with explicitly authored firms can select them with `"milling": "Historical"` in its food policy.

### Firms and trade

Code: `agents/src/production/enterprises.rs`, `markets/src/market/pricing.rs`, `world/src/service.rs`, `markets/src/market/services.rs`, `economy/src/phases/mod.rs`, `cartage/`, `freight/`, `routing/`, `markets/src/accounting/audit/`.

- **Production and pricing.** Producers hire workers and buy local inputs. A firm values each input at the higher of two market prices: what its last purchase cost delivered, freight included, and the cheapest delivered asking price nearby. Manufacturers can discount stock below historical cost when orders dry up, including the last partial batch. Goods produced after the market closes get a trading day before that markdown applies. They can restart with a trial batch once shelves are empty. Distributors carry each product’s quote forward and adjust it to that product’s stock and orders.
- **Production units.** A firm's size is a number of production units, and every unit of a firm employs the same crew. A bakery's unit is an oven with 3 workers, a colliery has 100, a tower windmill 4, a store 3 and a warehouse 10. Generated firms start with whole units. A better production method keeps a unit's output but needs fewer hands: when it doubles output per batch, the unit's crew halves, and the firm plans and hires accordingly. Where a recipe is a building's batch, firms plan whole batches and hire their crews.
- **Services.** Construction and road haulage are labor services, and both follow the same rules (`Service` in `domain/src/service.rs`, `ServiceBook` in `world/src/service.rs`). A provider's crews offer work each day, and work nobody buys that day is lost. Each unit of work uses materials, and a provider schedules only the work its materials on hand cover. Providers price by their own orders alone, with no markup on cost and no floor. Generated providers open at their delivered unit cost: the labor for one unit of work plus its materials at the cheapest delivered opening prices within the search radius, freight included. Each day a provider that turned work away raises its price in proportion to the share of the work it could not take. A provider that offered work it did not sell cuts its price in proportion to the idle share, by up to about 5% a day either way. A provider that did neither keeps its price. Clients value each service at its going price: the average price its providers are asking, weighted by each provider's recent orders. With no orders the going price is the lowest asking price. With no providers it is the opening construction price, or 90 minutes of the scenario wage per 1,000 units per travel day for haulage. Each provider forecasts its work from the work it did plus the work it turned away. Landlords price homes by the same rule.
- **Construction.** Construction firms sell same-day work for buildings, business expansions and repairs. A unit of construction is one builder's day of site work, and it uses one unit of wood and one tool as materials. Builders buy materials for their order backlog, up to what their crews can use over their stock days plus the delivery window. Generated scenarios open with 24.19 builders for every 1,000 people: 433,672 people worked in building and construction in England and Wales in 1851, 8.2% of occupied men, in a population of 17.9 million (Shaw-Taylor and Wrigley, CAMPOP). A builder's turned-away work is the orders it could not fill, and its idle work is construction it finished but did not sell.
- **Railways.** Railways hire and pay crews to build and operate track. Each crew can operate four completed segments, and building the next segment takes another crew. Track runs whenever its base upkeep is supplied. Upkeep is set per 1,000 track units a day: 20 steel and 2 locomotives by default. Each day's use is spread exactly across days, and a railway needs one day's upkeep, rounded up, in stock to run. Trains burn coal for the freight they carry rather than for the track they keep: `fuel` units of coal per 1,000 units of rail service, where a unit of rail service is one unit of goods carried through one rail region. The default is 9. In generated scenarios a rail region is one road day's journey, about 20 miles, and Nicholas Wood's locomotive trials burned 51.55 lb of fuel a mile hauling 975 cwt, about 1 lb per ton-mile, so a tonne carried 20 miles burns about 9 kg. A railway offers only the rail service its coal covers, the track owner burns the coal for each unit of service it sells, rounded up, and railways buy coal for their full capacity over their stock days. Regional capacity upgrades run only as far as the remaining upkeep materials allow, and a railway adds an upgrade only while every existing level is maintained. Faster rail routes carry goods when capacity is available and the tariff is below the carting cost.
- **Freight.** Road haulage takes one 60-minute crew shift for every 1,000 units carried one travel day, rounded up. A one-horse cart carried a ton to a ton and a half a day's journey (Headrick, 1813), and a unit of grain is a kilogram. Families pay the shelf price at stores and take their purchases home the same day. Distributors pay freight when collecting goods or delivering to businesses. Stores that buy directly from a factory pay for that shipment. Industrial sellers that adjust their prices offer remote delivery when the posted price covers the expected freight and the cost of replacing the goods. Their cost-based prices include the average freight they paid per unit sold that day. Railway companies are the commercial road carriers, and haulage is a service with a fare per load-day: 1,000 units carried one travel day. Sellers and buyers quote delivered prices, and compare road with rail, at the going fare, rounded up to a whole price tick per unit. The sale reserves a deposit for the carrier: 90 minutes of the scenario wage per 1,000 units per travel day, rounded up to a whole price tick per unit. If rail carries the order, the payer receives the deposit back. After the goods markets close, the ladder matches each client's waiting loads with carters by minutes of work, cheapest fare first. Companies are matched over the whole map first, and then households with a worker and time left carry the remaining loads at the going fare. Several carters can share one client's loads. The client pays each carter its own fare for the loads it carries, rounded up per load, first from the deposit and then from cash, and gets back any deposit beyond what its remaining waiting loads reserve. Loads wait for a funded pickup and enough worker time. Each crew shift feeds a horse 7 kg of grain, the corn part of a working horse's ration: the London General Omnibus Company fed about 17 lb of maize and 10 lb of chaff a day (its manager's evidence to the Select Committee on Horses, reported in January 1874), and tramway rations ran about 15 lb of oats, maize and beans plus 14 lb of hay. Hay is not counted, since the model has no grassland. A carter offers only the minutes its feed covers and eats feed for the minutes it works, rounded up. Households feed from grain above their seed and food reserve. Companies hire road crews only up to the feed on hand, buy feed from grain dealers for their forecast crews over their stock days, and open with six days of feed for their 32 opening crews. Freight left waiting counts as turned-away work for each company that sold all the minutes it offered, in proportion to the minutes it worked. Each company grows its worker capacity toward its crew forecast, up to 10,000, when it can pay the crews. Buyers and sellers at the same location exchange goods without a freight fee.
- **Audit.** Daily audits check cash and goods conservation and restore the last audited state on failure.

### Ownership

Code: `enterprise/src/` (`formation.rs`, `ownership.rs`, `shares.rs`, `settlement.rs`, `acquisitions.rs`, `transitions.rs`), `agents/src/property/`, `domain/src/company.rs`, `domain/src/enterprise.rs`.

- **Founding and inheritance.** Households can start firms, receive dividends and collect rent through housing firms. After creditor claims clear, a recorded living child inherits the estate. When no recorded child survives, households in the same property region have priority. The nearest living household inherits, with equal distances resolved in registry order. Estates without a successor receive a staggered monthly review.
- **Dividends.** Each day a firm pays its owners `distribution_rate` (10% by default) of that day's cash profit, measured from planning to the close of accounts, up to its cash above the reserve. A firm never pays out its capital and keeps the rest of its profit.
- **Acquisitions.** Every 30 days, operating companies can bid for another company using cash above their reserves. They look first for the same product and business model. A buyer can enter a new line of business once its open sites together have capacity for 250 workers or it has 25 open sites. Smaller buyers require every open site in the target company to fit one of their existing lines, and they only bid for such companies. A smaller company that finds none among the firms it samples makes no bid that month. Entrepreneurs can also buy a business. A household that could found a firm, meaning it is interested, holds at least 10,000 per member, has no firm of its own and owes no rent, bids for a business in any line when its review finds nothing to found. It offers up to half its cash, faces the same asking price as a company, keeps its members together and becomes the sole owner of every site. A failed bid waits for the household's next review. Each shareholder’s stubbornness is fixed by the seed. Profitable businesses command a higher asking price, and a sale requires every shareholder to agree. The sellers split the payment by their shares, and the buyer takes ownership of all sites.
- **Plants.** Each production unit needs a building and machines, both set by the firm's production method. Machines are counted in tools for now. Hand production needs 40 builder-days of construction and one tool per worker in the unit. Mechanized methods need 2 to 8 tools and 40 to 80 builder-days per worker, with sewing machines the lightest and the Bessemer process the heaviest. Steam mills, power looms, mines, glassworks and machine shops need 60 builder-days per worker: fixed capital in cotton spinning was about £50 a hand around 1833 (Baines, 1835), taken here as half buildings, at a 40% labour share and 3s 6d a builder's day. A firm runs its method only while its installed tools cover every unit, so adopting a method means buying the machines first, at the lowest price producers are asking for tools. New units open when their building is finished and the plant has its machines. Firms set aside cash for the tools they still need. Firms whose method is granted when the scenario opens start with its machines installed. Merchants, landlords and railways need no machines.
- **Expansion.** A firm grows by whole production units. When its demand forecast needs more units than it has or is building, it adds as many as its cash above its operating reserve can pay for, each unit needing the building and machines of the firm's production method. It can add units to a project already under way. In scenarios with land regions, each new unit needs a plot. A firm can ask for more plots while earlier ones are still being built. Building continues on the plots it already holds, and the new request is granted once the region has enough free plots for all of it. The new crews join when the building is finished. A merchant also adds a unit when its warehouse cannot hold the restock it wants. Expansion preferences are fixed for each owner by the scenario seed. Commercial farms, mills, mines, railways and other industrial producers use the industrial expansion rate at any size. Distributors, bakeries, tailors and furniture workshops use the small-business rate below 20 worker slots. Its default of 29.8% is the share of nonfarm proprietors in England and Wales who worked on their own account in 1851 and employed others by 1861 (Bennett et al., Social Science History, 2022, Table 3). The industrial default of 46.0% is the share of nonfarm employers in 1851 who were still employers in 1861, from the same table. The census linkage does not record which employers grew, so this is an upper bound on growth. Landlords use the same cutoff measured in homes. At 20 or above, these businesses use the industrial rate.
- **Housing.** A home in the model houses one person, and building a plot of 8 homes takes 263 builder-days. A working-class cottage cost £65 to £92 to build in the 1840s (Chadwick, Sanitary Report, 1842), about 180 builder-days at a 40% labour share (Hansard, 14 October 1943, for pre-war houses) and 3s 6d a day, and a house held 5.47 people in 1851. Generated landlords open with 47 empty homes for every 1,000 occupied, the ratio of uninhabited to inhabited houses in England and Wales at the 1851 census (153,494 to 3,278,039). Landlords value upkeep and new homes at the going construction price. Lettings run each morning (`agents/src/property/lettings.rs`). A tenant keeps its homes while it owes no rent and the homes stay within an hour's commute of its job site, or of its own site when no one in the household works; a commute takes one minute for each `commute_speed` of distance. Households short of homes look for vacancies at landlords within an hour of their job site, cheapest rent first, and rent only what the cash left after their debts and committed freight pays for a day. A household rents from one landlord: a sitting tenant tops up at its own landlord, or moves when another landlord can take every member. A landlord that lets all its homes counts the households still short of homes as turned away, in proportion to the homes it let. Landlords open at the scenario's base rent and then price homes by the service rule, raising rent when they turn tenants away and cutting it when homes stand empty. A landlord whose owner is willing to expand orders enough plots for the tenants it turned away, beyond the homes already being built, as far as its cash above upkeep and earlier projects pays. When a landlord asks more than the scenario's base rent, a household keeps back the cost of its next food order but always pays at least the base rent. A household is homeless when it cannot pay the day's rent and arrears or has fewer homes than members, and one in arrears gives up its tenancy the next morning.

## Conventions

[AGENTS.md](AGENTS.md) is the authority. The ones that shape the code most:

- Prefer functions and iterator chains over mutation. No early returns except `?`.
- Model state with enums. No boolean parameters and no nested conditionals.
- Validate in a type's constructor and pass the type, not a `validate` function.
- Keep every `impl` for a type in the file that defines it. Split a type that grows too large.
- No code comments. Names and types carry the meaning.
- Test on the GPU only.
