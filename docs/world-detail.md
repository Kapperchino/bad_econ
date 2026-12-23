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

That is about 1.6 KB per person instead of 5.4 KB. It covers the stored accounts only. "What limits the population now" below gives the limits that apply in practice.

For the third change, two 365-day runs, one of them with every law switched on, give the same figures for every day as before. The four benchmarks above end in exactly the same state. Days are about 3% to 5% faster. No column had to be widened in the runs that were checked for it (two of 365 days, one of 60 days with 10M people), so widening is covered by tests only.

Values that look rare but are not were left in place:

- `home_time` is used by 99% of rows in `--households` mode.
- Public funds, public revenue and medical care are used by over 90% of rows when taxes and benefits are on.

## Possible: values of 8 or 16 bits

- Over 200 sampled days with 100k people, most household values needed far fewer than 32 bits (measured).
- Expected result: about 0.4 KB per person (estimate, not built).
- Two people's values would share one 32-bit word, and two GPU threads could write that word at the same time. The values would need native 8- and 16-bit storage, or sharing only within one person's row.
- Working memory and start-up memory are larger than the accounts (see below), so this matters less than shrinking those.

## Done: reuse working memory

Every day the engine creates large temporary buffers, for example lists of buyers and books of trades. It used to ask the system for new memory each time, about 14 GB a day at 2M people, and the GPU waited while that memory was prepared.

Finished buffers of 32 MB or more now go on a shelf (`crates/compute/src/gpu/shelf.rs`) and serve later requests of at least half their size. A buffer that is not used for a day is returned, and the whole shelf is returned when memory runs over budget.

| Measured, median seconds per day | Before | After |
|---|---|---|
| 1M people, one per account | 0.289 | 0.194 |
| 2M people, one per account | 0.596 | 0.390 |
| 1M people, ten per account | 0.069 | 0.065 |
| 10M people, 20,000 firms | 0.350 | 0.256 |

These are the first 6 to 10 days of a run. Over 200 days with 1M people the average fell from 0.302 to 0.240 seconds. Results are identical in every run compared.

The cost is memory: with 1M people the whole process holds 5.3 to 6.8 GB while running, instead of about 5 GB.

## Done: start, save and read back in pieces

The starting state used to hold every value of every account in 64 bits, about 6.4 KB per person, and reading the state back made several full copies of it.

- The starting state is now kept in blocks of 4,096 values (`crates/domain/src/values.rs`). A block where every value is the same stores one number, a block of small values uses 32 bits each, and only the rest use 64.
- Tables are written and read in pieces of 16 MB (`crates/core/src/world/strips.rs`), so no full copy of a table is needed.
- Save files are written as they are produced. Their content is byte for byte the same as before.

| Measured, peak memory of the whole process | Before | After |
|---|---|---|
| 1M people, benchmark with the final read-back | 28.7 GB | 6.5 GB |
| 1M people, three days and a save | 29.1 GB | 6.8 GB |
| 1M people, loading that save and two more days | 19.5 GB | 5.8 GB |

Loading still reads the whole save file into memory first (2.2 GB at 1M people).

## Fixed: a launch that ran some rows twice

4M people with 20,000 firms used to stop on the third day with an arithmetic overflow. A combined launch of more than 65,535 thread groups is laid out as a rectangle. When the number of groups has no suitable divisor, the rectangle has spare groups. Those looked up the part they belong to, got one past the last part, and ran the first rows of the first market again. Some purchases were then subtracted twice, which left buyers wanting less than nothing.

Spare groups now stay in the last part, beyond its rows, and do nothing. `spare_groups_of_a_large_launch_stay_idle_on_gpu` covers this. The fault needs more than about 4.2M rows in one combined launch and an unlucky count, and the smaller reference runs end in the same state with and without the fix.

## What limits the population now

One person per account, 20,000 firms, on a 64 GB M5 Pro where the engine may use 27.8 GB:

| People | Start-up | Median seconds per day | GPU memory | Peak of the whole process |
|---|---|---|---|---|
| 3M | 9 s | 0.62 | 15.8 to 17.2 GB | 18.4 GB |
| 4M | 12 s | 0.76 | 20.3 to 22.2 GB | 23.8 GB |
| 5M | 15 s | 1.15 | 25.4 to 27.5 GB | 29.4 GB |
| 6M | refused | | | |

These are runs of three to five days after one warm-up day.

- 5M is close to the memory budget, so it is the practical limit on this machine.
- 6M is refused at start-up because a full account table would need more than 32-bit addresses.
- A generated scenario has at most 20,000 firms.

## Tried: skip rounds with nothing to do

Launches sized by the GPU from live counts let shopping rounds with no goods or no buyers skip their work. They made no measurable difference and were removed. In a typical day with 1M people, 91% of the rows in the search still want something, and the rounds with empty shelves were already cheap.

Still untried: the daily report walks all rows once per figure and could compute its figures in fewer passes.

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
