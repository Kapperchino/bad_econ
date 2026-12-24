# bad_econ_macros

The attributes that turn plain Rust structs, enums and functions into tables, records and GPU systems. [bad_econ_core](../core/README.md) re-exports them and explains how to use what they generate. This crate only covers what each one accepts and produces.

## Modules

| Module | What it holds |
| --- | --- |
| `lib.rs` | The entry points. |
| `table.rs` | `#[table]`, `#[relation]` and `#[extension]`. |
| `columns.rs` | Column attributes, runs, and the row methods. |
| `system.rs` | `#[system]` and `#[access]`. |
| `record.rs`, `states.rs`, `parameters.rs`, `bundle.rs`, `filter.rs` | The attribute of the same name. |
| `frame.rs` | The `FrameArg` derive. |
| `syntax.rs` | Shared parsing of attribute arguments. |

## Attributes

| Attribute | On | What it makes |
| --- | --- | --- |
| `#[table]` | A struct | For `Person`: `PersonRow`, `Persons`, `PersonView`, `PersonMirror` and a module `person` with a marker for each column. |
| `#[relation(Source -> Target, max_per_source = N)]` | A struct | A table of links with `source` and `target` columns. A link goes when either end is removed. |
| `#[extension(Table)]` | A struct | More columns on a table another module declares. |
| `#[record]` | A struct | A record that systems emit, list and take, its host form `NameHost`, and a module with a marker for each field. |
| `#[states]` | An enum | A column type. Variants carry no data, and the first is the default. |
| `#[parameters]` | A struct | Settings a system can take. Fields marked `#[cube(comptime)]` are fixed when the system is traced. |
| `#[bundle]` | A struct | Several system parameters taken as one. |
| `#[filter(over = Table)]` | A function that returns `bool` | A condition for `#[system(filter = ..)]`. |
| `#[system(..)]` | A free function | A system, named like the function. |

A system cannot have the snake-case name of a table or record in the same module, because that name is taken by the markers: beside a record `Order` there can be no system `order`.

- `#[system]` takes `over` with a table, a `Stream<R>` or a `Listed<L>`, then optionally `per` with a key, `lanes` and `filter`. A filter needs a table and goes with neither `per` nor `lanes`. `#[system(threads)]` runs over no table.
- `#[table]` takes `narrow`, `spare_percent = N`, `within = Base` and `part(Name)`.
- `#[access(..)]` under `#[system]` lists the columns a system may touch, instead of leaving it to the trace.

## Column attributes

| Attribute | What it does |
| --- | --- |
| `#[policy(..)]` | `Conserved`, `Produces`, `Consumes`, `Observed` or `Reset`. Can be repeated. |
| `#[removed(..)]` | What happens to a link when its row is removed: `Clear`, `Heir`, `Fault`, or `Drop`, which removes the row that holds the link. |
| `#[underflow(Fault)]` | The fault a checked subtraction raises. |
| `#[sight(x)]` | The distance `Near` usually looks. |
| `#[identity]` | A number that stays with the row for life. It has no setter. One `Ticks` column in a table. |
| `#[opening]` | Lets a stage read the column before any stage has written it. |
| `#[run(Name, n)]` | Starts a run of `n` neighbouring columns of one type. Not in an extension. |
| `#[part(Name)]` | Stores the column in a part of the table. |
| `#[wide]` | Two words from the start in a `narrow` table. |

Without `#[removed(..)]`, an `Option<Ref<T>>` is cleared and a `Ref<T>` or `Unique<T>` raises a fault. Only an `Option<Ref<T>>` can be cleared, and a `Unique<T>` cannot pass to an heir.

A column `cash` gives a row `cash()` and `set_cash(..)`, and numbers also `add_cash(..)` and `sub_cash(..)`. These are checked for `u64` and `Ticks`, which also get `take_cash(..)`, and unchecked for the rest.
