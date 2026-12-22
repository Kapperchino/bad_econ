# Simulating a world of individuals with fewer resources

Goal: keep every simulated person a real individual under the same rules, and cut what each one costs in memory and time. Pools and larger cohorts are not used.

Each figure below is marked as measured or estimated.

## Done: less memory per person

Three changes, each with unchanged results:

1. **Rarely used values are stored only for the rows that use them.** Every person and firm used to have room for 232 values. 85 of them are used by few people, for example crop work, grain stocks and freight owed.
2. **Spare rows follow the number of firms**, not the number of people.
3. **Amounts take 32 bits instead of 64.** A column whose value no longer fits is stored in 64 bits from then on. If that happens during a day, the day is undone and run again. Seven columns that hold large sums, such as cash, always use 64 bits.

| Measured | Before | After 1 | After 2 | After 3 |
|---|---|---|---|---|
| 1M people, one per account | 5.44 GB | 4.14 GB | 2.98 GB | 1.64 GB |
| 2M people, one per account | 10.88 GB | 8.26 GB | 5.87 GB | 3.28 GB |
| 1M people, ten per account | 843 MB | 743 MB | 632 MB | 373 MB |
| 10M people, 20,000 firms | 5.82 GB | 4.46 GB | 3.27 GB | 1.83 GB |

That is about 1.6 KB per person instead of 5.4 KB, so the 27.8 GB budget holds about 17M individuals instead of 5.1M (calculated from these figures).

For the third change, two 365-day runs, one of them with every law switched on, give the same figures for every day as before. The four benchmarks above end in exactly the same state. Days are about 3% to 5% faster. No column had to be widened in the runs that were checked for it (two of 365 days, one of 60 days with 10M people), so widening is covered by tests only.

Values that look rare but are not were left in place:

- `home_time` is used by 99% of rows in `--households` mode.
- Public funds, public revenue and medical care are used by over 90% of rows when taxes and benefits are on.

## Possible: values of 8 or 16 bits

- Over 200 sampled days with 100k people, most household values needed far fewer than 32 bits (measured).
- Expected result: about 0.4 KB per person (estimate, not built).
- Two people's values would share one 32-bit word, and two GPU threads could write that word at the same time. The values would need native 8- and 16-bit storage, or sharing only within one person's row.
- Time runs out long before memory does (see below), so this matters less than skipping idle people.

## Next: skip people who have nothing to do

Time is the tighter limit. Each extra person adds about 200 ns of GPU time a day (measured), so a one-second day allows 4M to 5M individuals however small they are.

- Many steps visit everyone although few people have anything to do in them. Most purchases other than bread are like this. The engine can already run a step over a filtered set of rows.
- The daily report walks all rows once per figure. It could compute all its figures in one pass.

Neither has been tried, so there is no figure for the gain.

## Regions: detail as a scale

This is a proposal and has not been agreed.

A region at 1:20 has a twentieth of its people, firms and land, all still individuals under the same rules. Only trade, migration and national statistics are multiplied by 20.

It is not free of side effects. Comparing 100k people and 1,000 firms with 1M people and 10,000 firms (measured):

| | 100k (two seeds) | 1M |
|---|---|---|
| Employment and bread price | similar | similar |
| Shortages per 1,000 people | 180 and 166 | 295 |
| Homeless households | 8% and 14% | 33% |

These differences need explaining before a scaled region can stand in for a full one.

Giving a region fewer, larger firms instead does not work. With 100k people, employment falls from 49–60% with 1,000 firms to 8–17% with 100 firms (measured).

## What assumes a single country today

| Today | Where | Needed |
|---|---|---|
| One set of laws in the scenario | `crates/domain/src/scenario/config.rs:113` | Laws per nation |
| One census and treasury | `crates/agents/src/public/census.rs:40` | One per nation |
| Foreign trade is export orders only | `crates/markets/src/exports.rs` | Trade between nations |
| One opening price per good | `crates/world/src/tables.rs:174` | One per region |

An AI nation can change its laws through the same call the player uses, `World::enact`.

## Known limits

- Columns that a rule chooses between with `pick` must stay in the same table, so six rarely used columns are still in the main row.
