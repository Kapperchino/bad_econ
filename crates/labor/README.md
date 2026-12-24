# bad_econ_labor

Unions, strikes, and what employers do about them: informers, strikebreakers and murder. It covers organized labor only. Wages, hiring and the working day belong to [markets](../markets/README.md).

The crate runs when a scenario has a `labor` section. Generated industrial scenarios have one with the default settings, and `--labor individual` removes it. The section needs an industrial economy with household production and no `bargaining` section. Without it, workers stay unorganized and nothing below happens.

## Modules

| File | What it holds |
| --- | --- |
| `src/lib.rs` | `schedule`, the only entry point. It adds one stage, `labor_relations`, at the end of the observation phase. |
| `src/workers.rs` | The worker's side: grievance, joining, dues, walking out, dismissal, mourning. |
| `src/employers.rs` | The firm's side: disputes, tactics, inquests, compensation. |
| `src/rules.rs` | `LaborRules`: the settings on the GPU, every random draw, and the odds of joining, leaving and being caught. |

The settings are `LaborRelations` in `crates/domain/src/labor.rs`. The tests in `tests/labor.rs` show each rule at work.

The stage runs five systems in turn: `canvass_workers`, `settle_disputes`, `take_sides`, `hold_inquests` and `mourn`. Workers and firms never write to each other. They pass totals through tallies.

## Workers

- Every household carries a grievance from 0 to 1,000. Half of it is hardship: how far expected income falls short of 1.6 times the household's bread bill. A quarter is fatigue. A quarter is danger, from worn equipment and missing safety provision at work. It follows these with a memory of 7 days.
- Workers join the union at their workplace faster when they are aggrieved and when more of their workmates belong, and slower when they are intimidated. Intimidation also makes members leave.
- When only some workers of a group join, leave or are dismissed, they part from the group. See [enterprise](../enterprise/README.md).
- Members stay members when they change jobs.
- Members pay dues, 2% of wages by default, while they have 7 days of bread money left over. They stop once the fund could feed its members for 60 days.

## Disputes

| State | How it ends |
| --- | --- |
| `Peace` | A demand needs half the workers in the union, an average grievance of 350 among members, and planned work to stop. The owner signs, or the members strike. |
| `Strike` | The owner signs, or the strike collapses when membership falls below half the share needed for a demand. |
| `Agreement` | It runs for 90 days, or until the union shrinks below that same level. The agreed wage is a floor. |
| `Defeat` | Peace returns after 30 days. |

- The demand is 10% more pay.
- Strikers do no paid work. They live on savings and strike pay, which is at most a day's bread. They get no poor relief and no unemployment benefit.
- A household that cannot buy a day's bread gives up the strike and leaves the union.
- An owner signs when the raise over the whole agreement costs no more than the shifts the strike takes, and when the firm holds a day's payroll at the new wage. A tolerant owner counts how long the strikers can hold out. A hostile one counts only the days already lost.
- When the union has no members left at a firm, or the firm closes, the owner keeps the strike fund.

## Owners

An owner's temper is drawn once from the seed. By default 990 in 1,000 owners are hostile and 400 in 1,000 are ruthless as well. A hostile owner with union members on the payroll picks one tactic a day:

| Tactic | When | Effect |
| --- | --- | --- |
| `Bust` | No strike | Informers get about 2% of members a day dismissed and blacklisted. |
| `Strikebreak` | Strike | The gates stay open. Only workers outside the union cross the picket line, hired by the day. Each shift they fill lets the owner hold out longer. |
| `Murder` | A ruthless owner whose union is strong enough to make a demand or on strike, when a killing looks likely to pay | On average one member is killed a day. |
| `Tolerate` | Every other case | A struck firm shuts its gates. |

- Blacklisted workers get no hired work. The blacklist lifts at random, after 28 days on average.
- Hostile owners also dismiss and blacklist strikers who come back from a defeat.
- `union_protection` is the chance, for each worker and day, that the law stops a dismissal.

## Murder

- A ruthless owner compares the cost of the raise with the risk of being caught, priced at ten years of a worker's pay plus the compensation.
- The chance of being caught is 5% plus the `labor_protection` setting. It is halved where nobody belongs to the union, reaches its full value where everybody does, and doubles for an owner notorious for earlier killings.
- An unsolved killing raises intimidation by 300 and notoriety by 200, both out of 1,000.
- A solved one hangs the owner. The firm pays each bereaved household up to 365 days of a worker's wage from its cash, the workforce's grievance rises by 300, and the firm signs the demand.

The deaths themselves are recorded by [demography](../demography/README.md), which reads `marked_workers`. The statutes are described in [domain](../domain/README.md).

## What to keep in mind

- Every draw mixes the seed, the day, the row and a `Chance`. A new kind of event needs its own `Chance`, or it will repeat the draws of another.
- `strike_fund` is part of the audited cash. Money that enters or leaves it must leave or enter somebody's cash in the same stage.
