# bad_econ_demography

Who is alive: aging, births, deaths and the workforce of each household. It also works out how much food a household needs. What people eat and how they heat their homes is in [agents](../agents/README.md). New households and moves between groups are settled in [enterprise](../enterprise/README.md).

## Modules

| File | What it holds |
| --- | --- |
| `src/runtime.rs` | `DemographyRuntime` with the schedule, and `Populace`, which grows the register of people. Start here. |
| `src/kernels.rs` | The risks of dying, the conditions for a birth, and the day of a household whose members are listed one by one. |
| `src/cohorts.rs` | The same day for a household that holds only counts. |
| `src/census.rs` | Totals for reports. |
| `src/systems.rs`, `src/tables.rs` | The systems, and the `Resident` table. |

## Two ways to count people

| | `Cohorts` | `Individuals` |
| --- | --- | --- |
| Used when | The scenario sets `people` | It does not |
| A household holds | Counts by age band and sex | A row in `Resident` for each member |
| Paid workers per household | Several | One |
| Chance | One draw a household and day. Expected numbers are rounded up or down at random. | Five draws a person and day |

## The day

1. **Observation.** Each household's living members, workers, free time and food needs are counted.
2. **Work.** Diets are planned from the day's earnings, if the scenario has a `food` policy.
3. **Physical close.** Work done raises the need for food. Then people age, die and give birth.

## Death

The rates are `MortalityProfile` in `crates/domain/src/demography.rs`, and a scenario can replace them. The defaults by age:

| | Under 1 | 1 to 14 | 15 to 44 | 45 to 64 | 65 and over |
| --- | --- | --- | --- | --- | --- |
| Illness, a year | 15% | 1.5% | 0.6% | 1.5% | 8% |
| Vulnerability to hunger and cold | 2 | 1.5 | 1 | 1.2 | 2 |
| Food, share of an adult's | 0.4 | 0.7 | 1 | 1 | 0.9 |

- **Illness.** Full medical care halves it.
- **Work.** Each trade has its own rate. The risk grows with hours, fatigue, worn equipment and mechanized methods, and falls with safety provision.
- **Hunger.** A day without food adds 1,000 to a person's exposure, and a fully fed day takes off 500. The risk grows with the square of the exposure and reaches 2% a day after 30 days without food.
- **Cold.** It works the same way and reaches 0.1% a day after 7 days without heat. Only a day with enough heat brings the exposure down.
- **Violence.** Workers marked by [labor](../labor/README.md) die if nothing else killed them that day.

## Birth

- Women from 18 to 44 have 120,000 births per million a year by default, and at least 365 days between births.
- In the industrial economy, births also need a secure family: nobody hungry or cold, a home without rent arrears, and income plus 1/90 of the family's cash that covers food and rent with one more mouth to feed.

## The workforce

People work from the age in the `child_labor` statute, 15 by default, until retirement at 65. In cohorts, a lower age adds a share of the children, and a higher one removes a share of the young adults.

With individuals, a person of 18 who is not the household's worker asks once to form a household of their own.

## What must hold

- The starting population plus births equals the living plus the dead. The dead keep their rows.
- `Resident` rows are sorted by household, and `Residence` holds where each household's members begin. After people are added or moved, call `remap_workers_from`, because a household names its worker by row.
- `CohortWorkforce` exists twice, here for the GPU and in `crates/domain/src/demography.rs` for the host. Both must round alike.
