# bad_econ_economy

The order of a day. This crate puts the rules of [agents](../agents/README.md), [markets](../markets/README.md) and transport into phases, and runs the rounds in which jobs and goods are matched. It sets no prices, wages or recipes. [simulation](../simulation/README.md) runs the schedule, audits the day and undoes one that fails.

## Modules

| File | What it holds |
| --- | --- |
| `src/runtime.rs` | `EconomyRuntime::schedule`, which places every step. Open this first. |
| `src/phases/mod.rs` | The large daily steps: `plan_production`, `produce_batches`, `finish_work`, `close_production`, `update_accounts` and the collection of rent. |
| `src/phases/opening.rs` | Puts deliveries that are due today on the shelf. |
| `src/trade/provision.rs` | `provision`, the order of the shopping rounds. |
| `src/trade/joint.rs` | `Party`: several markets that share buyers' budgets and clear together. |
| `src/trade/markets.rs` | `Markets`: the hiring rounds and wage payment. |

`cargo run --release -- explain-schedule` prints the compiled order of a scenario, with the reason for it.

## The day

| Phase | What this crate runs | What others add |
| --- | --- | --- |
| `Opening` | Medical officers are appointed. Yesterday's refusals and daily columns are cleared, deliveries land, land is allotted. | Enterprise moves people between groups. Finance collects loans. Research applies methods. |
| `Observation` | Homes and premises are let. | Enterprise picks the firm each owner runs today. Labor runs the unions. |
| `Proposal` | Transport and inputs are quoted, merchants survey rivals, firms plan production and post jobs. | Finance lends. Research caps plans. |
| `Commitment` | Workers are hired. Their banked minutes become whole batches. | |
| `WorkPayment` | Wages are paid, mills grind households' own grain for a toll, household work is done, firms pay rent, the public funds settle, railways see to their track. | Demography plans diets. |
| `ProvisionPurchase` | Shopping, trade between firms and haulage. Then news spreads. | Finance supports households first. Would-be founders consult brokers last. |
| `PhysicalClose` | Households heat, eat and tire. Finished goods become stock. Exports ship. Buildings progress. | Demography ages people. Research wears machines. |
| `AccountsDecisions` | Inputs are quoted again, firms book the day and move prices and wages, farms are consolidated, landlords settle. | Enterprise levies corporate tax and pays dividends. |
| `Audit` | Transport closes its books. | Simulation settles the evening's requests and checks the totals. |

Every phase begins by setting the day's heating need and refreshing the prices of services. Steps for rent, property, food, finance, research and labor relations exist only when the scenario has that section.

A step names its phase and one of four slots with `within(phase, slot)`. The slots are in `crates/world/src/subsystem.rs`:

| Slot | When it runs |
| --- | --- |
| `Prepare` | Before the phase clears its fault words. |
| `Open` | Before the main work. |
| `Main` | The main work. |
| `Close` | After the main work and before faults are checked. |

Two steps that touch the same data run in the order they were registered. `stages` in `crates/simulation/src/runtime/day.rs` registers this crate first.

## Hiring rounds

`Markets::hire` runs four rounds. The first returns workers to the jobs they already hold. Three open rounds follow. In the industrial economy, workers with land of their own look only in the last one.

## Shopping rounds

`provision` opens the brokers' desks and the railway's books, runs the rounds below, turns refusals into unfilled orders, and sends the carts out.

1. Dealers collect grain from farms.
2. Households buy necessities: bread, flour and grain, and fuel when the day is freezing. Firms' orders for construction clear beside the last of these rounds.
3. Households come back for the rest: fuel on any cold day, more bread, other consumer goods and building work. Where households buy only from shops, firms' trade in inputs clears beside the last of these rounds. Otherwise it clears on its own before them.
4. Households pay rent, if the scenario has rent.

- Markets in one round share each buyer's money. Bread, grain and flour come first, then fuel, then other goods, then construction. In the first visit fuel ranks with bread.
- Money a household leaves unspent in the first visit passes on to its other needs.
- Bread and fuel missed in the first visit are not reported as unfilled, because those households come back.
- When `shop_discovery` is below 1,000, households know only some bread shops, and bread clears in a round of its own.
- After each round of firms' trade, dealers bid for producers' remaining stock. All their purchases are then booked on the railways together.

## What to keep in mind

- The evening's requests and the audit come right after the `Main` steps of `Audit`. A step that moves money or goods has to run before them.
- A batch is finished only when both its minutes and its inputs are there. At most the work of one unfinished batch carries over to the next day.
- `ProvisionMarket` clears a single market by itself. Tests use it. The day never does.
