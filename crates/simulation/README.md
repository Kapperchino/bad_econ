# bad_econ_simulation

Runs the economy day by day. `Simulation` puts the subsystems together, runs the phases, checks each day, undoes a failed day and saves checkpoints. The rules of the economy live in the other crates.

## Modules

| Path | What it holds |
| --- | --- |
| [src/lib.rs](src/lib.rs) | `Simulation` and its public calls |
| [src/runtime/lifecycle.rs](src/runtime/lifecycle.rs) | Commands, running a day, undo and replay |
| [src/runtime/day.rs](src/runtime/day.rs) | Which subsystems join the schedule |
| [src/runtime/checkpoint.rs](src/runtime/checkpoint.rs) | Reading the state back from the GPU |
| [src/runtime/memory.rs](src/runtime/memory.rs) | Memory estimate and the default number of groups |
| [src/registry/commit.rs](src/registry/commit.rs) | Births, moves, new firms and closures at the end of a day |
| [src/reporting/observation.rs](src/reporting/observation.rs) | Daily totals and the audit |

Start with `src/lib.rs`, then `src/runtime/lifecycle.rs`.

## Using it

| Member | Purpose |
| --- | --- |
| `new`, `from_checkpoint` | A paused simulation |
| `advance` | Runs one whole day |
| `phase` | Runs one phase, with a trace of decisions if asked |
| `command` | Pause, resume, advance, reset, restore or enact a law |
| `snapshot` | Totals of the last audited day |
| `checkpoint` | The last audited day |
| `download` | The live state, even in the middle of a day |
| `inspect` | One actor's accounts |
| `record`, `investigate` | A recording of the days run, see [core](../core/README.md) |

- Nothing runs by itself. `Running` is only a status, and the caller asks for every day.
- `advance` needs a finished day. After stepping with `phase`, step through to the audit first.
- A law can be enacted only between days. It takes force at the next Opening.
- `advance` returns once the day is audited and saved.

## A day

1. The nine phases run in order. Their contents are in [economy](../economy/README.md). Research, labor and finance join only if the scenario sets them up.
2. The audit applies what rows asked for, reads the totals and checks them.
3. If everything holds, the day is saved and becomes the state to return to.

The audit fails the day unless:

- cash equals the cash at the start of the simulation;
- public income equals public spending plus what is left in the funds;
- for each good, opening stock plus production equals stock, goods on the road and goods used up;
- no kernel raised a fault.

Faults are read once, at the audit. With finance, or when stepping with `phase`, they are read after every phase.

## When a day fails

| Cause | What happens |
| --- | --- |
| A part or a column ran out of room | The day is undone, the table grows and the day runs again. The caller sees nothing |
| Anything else | The day is undone, the status becomes `Fault` and the error is returned |

After a fault the state is that of the last audited day. `advance`, `phase` and resume are refused until a reset or restore. `checkpoint` still works. `investigate` runs the failed day again and records what raised the fault.

## Changes to rows

Rows change only at the audit. `commit_enterprises` reads one petition per row and takes the cheapest way that fits:

1. Nothing asked: only the totals are read.
2. Births only: people are added.
3. Changes to rows that exist, such as moves, closures, estates, purchases, and firms that join or leave a group: rows are updated on the GPU.
4. New firms or households: the tables grow on the GPU.
5. Anything else: the state is read back, changed on the CPU and built again as a new `Simulation`. The old one is held until the day is saved, so the day can still be undone.

With finance, new firms, closures, estates, investments and purchases always take the last way, which is the slowest.

Scenarios of at least 4,096 rows and no finance start with spare rows for new firms and households. Who founds, buys and closes firms is in [enterprise](../enterprise/README.md).

## Checkpoints

- A checkpoint holds the scenario and the last audited state, with people, trade contacts, news, research, the law and any pending bill.
- A simulation restored from a checkpoint runs the same days as the one that made it.
- The file format, its version and its checksum are in [domain](../domain/README.md).

## Size and memory

- `MemoryEstimate` is checked against the memory budget before anything is built. Budgets are described in [compute](../compute/README.md).
- `affordable_groups` gives the number of groups when the command line does not: the budget less 850 MB, divided by 4,000 bytes a group. A GPU that shares system memory counts 4,700 bytes a group. The result is at most 250,000.
- Memory is checked again as each day runs.

## Tests

Tests that need several subsystems live here, because only this crate has them all: `src/economy_tests`, `src/registry/tests.rs`, `src/runtime/fault_tests.rs`, `src/enterprise_tests.rs` and `src/demography_tests.rs`. They need a GPU.
