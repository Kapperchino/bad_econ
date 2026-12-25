# bad_econ_world

The state that every subsystem shares: accounts, prices, towns, the rail network and the settings kernels read. It also holds a few rules that several subsystems need, such as wage bargaining. It does not run a day. Phases and markets are in [economy](../economy/README.md) and [markets](../markets/README.md), and the day itself is in [simulation](../simulation/README.md).

## Modules

| Path | What it holds |
| --- | --- |
| [src/world.rs](src/world.rs) | `World`: tables, settings, save and rewind |
| [src/tables.rs](src/tables.rs) | `Actor`, `Firm` and the smaller tables |
| [src/ledger.rs](src/ledger.rs) | Moving saved accounts in and out of the tables |
| [src/configuration.rs](src/configuration.rs) | `Configuration`, and `EconomyConfig` as kernels see it |
| [src/subsystem.rs](src/subsystem.rs) | How a subsystem hangs its work on a phase |
| [src/host.rs](src/host.rs) | The faults the economy can raise |
| [src/towns.rs](src/towns.rs) | `TownMap` |
| [src/crowds.rs](src/crowds.rs) | `gather`: households of one town who act together for a while: with similar cash per person to shop, or drawn by lot to look for work |
| [src/bargaining.rs](src/bargaining.rs) | `negotiate` |
| [src/transport/rail/network.rs](src/transport/rail/network.rs) | `Network`: tracks, stations, companies |
| [src/registry/request.rs](src/registry/request.rs) | `Request`, what a row asks for at the end of a day |

Start with `src/world.rs`, then `src/tables.rs`. `src/prelude.rs` gathers the names most kernels import.

## The shared World

`World` wraps the table store of [core](../core/README.md) and adds the scenario, the actors' identities, the clock and the settings.

- **Kept** tables are saved with each audited day and rewound after a fault. These are the accounts, posted prices, trade contacts, news and the state of rail service.
- **Adopted** tables are not saved. They are rolls, constants and maps that can be built again from the kept state.
- A table that carries anything from one day to the next must be kept, or a rewind will not restore it.
- Change settings through `configure`, or `reconfigure` after rows change. Both hand the new terms to the kernels.
- `save` marks the current state as the last audited day. `rewind` returns to it.
- `Clock` refuses a phase that is out of order.

A new law waits as a bill. `open_session` puts it in force at Opening and `close_session` records it after the audit. A rewind keeps the pending bill, so a failed day does not lose it. What each statute does is in [domain](../domain/README.md).

## Accounts

- `Actor` has one row for each group of households and each group of firms. Firms come after households. `Profile.establishments` is the number of open firms in a row.
- `Firm` adds the retail columns. It covers only the rows from the first firm on, rounded down to a multiple of 256.
- The columns follow the order of `Field` in domain. That order is part of the saved state. `every_logical_column_names_its_table_column_and_key` checks it.
- `LedgerCell` finds the table column for a `Field`.

### Parts

Most rows never use most columns. A column marked `#[part(...)]` is stored only for the rows that need it.

| Part | Rows with a place from the start |
| --- | --- |
| `Deliveries` | Firms |
| `Business` | Firms |
| `Farming` | None |
| `Occasional` | None |

- Any other row takes a place when a rule first writes a value other than zero.
- A row without a place reads as zero. Rules read and write these columns like any other.
- `inventory` and `goods_consumed` are split by good. Goods that no home stocks or uses lie in `Business`. `Good::home_use` decides which.
- When a part is full, the write raises `SeatsExhausted`. The day is undone, the part grows and the day runs again.

### Wide columns

- An amount takes one 32-bit word until some value needs more.
- That write raises `ColumnOutgrown`. The day is undone, the column gets two words and the day runs again. Shaders are rebuilt too, which can take seconds in a new world.
- When stocks open too large for one word, every column starts with two. Such a world would outgrow most of them anyway, and each time costs seconds.
- A column marked `#[wide]` has two words from the start. Use it for totals that are sure to grow.

### Money and daily columns

- A column that holds money needs the policy `Conserved<Cash>`, or the audit will not count it.
- A column with `Reset<Daily>` is cleared each day.

## Adding work to a phase

Each phase has four fixed stages: `clear_faults`, `start_work`, `settle_work` and `check_faults`. A subsystem places its own stages between them with `within(phase, slot)`.

| `Slot` | Place |
| --- | --- |
| `Prepare` | Before faults are cleared |
| `Open` | Before the main work |
| `Main` | The main work |
| `Close` | After the main work, before faults are checked |

## Towns

- `TownMap` joins occupied patches of ground into towns. Places within three patches of each other join, and so does built-up ground that touches.
- A hamlet of fewer than 32 rows joins a larger neighbour.
- Above towns there are two levels of district.
- The map is drawn again every 30 days. A new town inherits the news of the old town at its seat.

## Bargaining

Without a `BargainingPolicy` in the scenario, firms post wages. With one, each hire calls `negotiate`.

1. The floor is the larger of the legal minimum and the gross wage the household needs. The need grows with its cash, since a household with savings can refuse more. Taxes and charges are added on top.
2. The ceiling is what the firm has funded for each minute, and never more than `MAXIMUM_WAGE`.
3. If the ceiling is below the floor, there is no agreement.
4. Otherwise the offer moves from the firm's wage towards the desired wage. A strong mandate, the threat to withdraw work and other job offers move it further. Concentrated employers and available replacements move it less.
5. The result is a multiple of `quantum` and lies between floor and ceiling.

Who may bargain as a union is in [labor](../labor/README.md).

## Rail network

- `Network` holds track, stations and the companies that own them. `Carrier`, `RailRoute`, `RailQuote` and `Terminal` are kept. The track itself is adopted.
- A carrier may use a track if the owner shares it with everyone, if one company owns both, or if the two have an agreement.
- The route search and booking are in [freight](../freight/README.md).

## Requests

At the end of a day a row can ask to move, close, expand, buy and so on. `RequestWord` packs the kind into 8 bits and a target row or value into 24, so a target row must be below 2^24. [Enterprise](../enterprise/README.md) writes requests and [simulation](../simulation/README.md) applies them.
