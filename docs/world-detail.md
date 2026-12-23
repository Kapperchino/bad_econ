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

The same spare groups also broke sorting. 5M people stopped on the sixth day with unpaid purchases, which runs of five days did not show. In a sort, a spare group found no rows and wrote its zero count over the first count of the next digit, so orders ended up in the wrong place.

Launches now skip their spare groups themselves (`Attendance` in `crates/compute/src/system/tiling.rs`), so no kernel has to guard against them. Launches without spare groups are unchanged. `a_launch_rounded_up_to_a_grid_runs_only_its_own_groups_on_gpu` and the 65,537-group case of `key_groups_sort_stably_and_skip_absent_items_on_gpu` cover this. After 15 days, 5M and 6M people end in the same state with 64 and with 256 threads per group, although those launches are laid out differently.

## Done: trade books sized to likely trades

A market used to reserve one slot per trader and round, enough for every trade that could happen. With 1M people that was 46 to 63 million slots a day for 0.2 to 1.4 million trades.

A book now has room for four trades per trader plus 4,096 (`Allowance` in `crates/core/src/operator/square.rs`). The most seen in any market was 2.9 per trader. Trades are counted even when they do not fit, so a market that needs more room is detected, put back and cleared again with a full book. The result is the same either way. `a_market_with_more_trades_than_its_book_holds_clears_again_in_full_on_gpu` covers this.

## Done: lists of the rows that take part

Shopping used to walk every person for every kind of errand, although about 10% of those pairs have something to buy, and it reserved result space for all of them.

- `Holders` (`crates/core/src/operator/holders.rs`) lists the rows that hold a value for each key of a column. Buyers are listed this way, so orders take space only for real buyers.
- The market now returns one record per order of what was left unmet, instead of a value for every person.
- Tables of up to 131,072 rows keep one flagged slot per row. Exact lists need a read-back, which made small worlds slower.

| Measured with trade books and lists | Before | After |
|---|---|---|
| 1M people, GPU memory in use | 5.5 GB | 3.7 GB |
| 3M people, peak of the whole process | 19.3 GB | 14.1 GB |
| 4M people, peak of the whole process | 24.8 GB | 18.4 GB |
| 1M people, median seconds per day | 0.29 | 0.27 |
| 3M people, median seconds per day | 0.83 | 0.70 |
| 4M people, median seconds per day | 1.06 | 0.96 |

The GPU was shared with other work, so the times are rough. With 100k people there was no consistent difference. Every run compared ends in the same state as before, including 365 days with 100k people.

## Done: budgets only for real purchases

A market used to hold a budget for every person and every kind of errand, 620 bytes per person with 11 errands. The buffers that share leftover money between rounds had the same shape. In the runs measured, about 14% of those pairs were in use in a typical market round with 11 errands, and never more than 21%. A single errand can take in up to 98% of people, so a fixed share per errand would not work.

- `find_customers` (`crates/markets/src/market/purses.rs`) first marks who shops for what. The marked pairs are counted, and each gets a numbered cell. The counting and numbering are part of the engine (`Pairs` in `crates/core/src/operator/pairs.rs`), so any table that links rows to cells by key can use them. Budgets and sharing buffers (`Purse` in `crates/core/src/operator/pool.rs`) hold only those cells.
- Each person keeps one word per errand with the number of its cell, so finding a cell takes one read.
- Tables of up to 131,072 rows (`Device::flagged_rows`) still keep room for every pair and are filled in one pass. Counting first needs more launches, which made small worlds 3% to 5% slower.
- `markets_that_count_their_customers_first_end_every_day_alike_on_gpu` runs the same world both ways and compares the final states.

| Measured, 4M people | Before | After |
|---|---|---|
| GPU memory in use | 14.4 to 15.4 GB | 10.6 to 11.5 GB |
| Peak of the whole process | 18.4 GB | 14.5 to 15.1 GB |
| Median seconds per day | 0.81 | 0.79 |

## Done: rare columns stored apart, chosen by the engine

Many columns of the account table are zero for almost everyone. The engine now finds them itself and stores them only for the rows that need them. No table has to declare anything (`crates/core/src/world/lodging.rs`).

- For eight saved days the engine counts on the GPU how many rows use each column. Then it moves the columns that are always or nearly always zero into two smaller stores, one for idle and one for scarce columns. It decides again after 16, 32, 64 days and so on.
- Each row keeps one word per store with its place there, and gets a place the first time it writes a value other than zero.
- If a store runs out of places, the day is undone, the store grows and the day runs again. A column that many rows start to use returns to its table and stays there.
- Tables of up to 131,072 rows (`Device::lodged_rows`) are left alone, because the extra reads made small worlds about 5% slower.
- `storing_rare_columns_apart_ends_every_day_alike_on_gpu` runs the same world both ways and compares the states. Runs with 100k to 8M people end in the same state as before the change.

| Measured | Before | After |
|---|---|---|
| Words per person in the account table, 1M people | 149 | 98 |
| 8M people, most GPU memory in use | 22.0 GB | 19.9 GB after the move |
| 7M people, peak of the whole process | 26.1 GB | 23.8 GB |
| 8M people, peak of the whole process | 27.0 GB | 26.8 GB |
| 8M people, median seconds per day | 1.87 | 1.84 |

The day of a move is slow, 5 to 26 seconds, because shaders are compiled for the new layout. At 1M people it took 20 seconds the first time and 5 seconds once macOS had the shaders cached.

The hand-written `Business` and `Farming` parts of the account table stay. Without them the engine ends up within about 2 GB of the same memory and the results are the same, but the first week needs the full table: at 8M people the process peaked at 35.5 GB instead of 26.8 GB. They also help worlds too small for the automatic choice, 329 MB instead of 491 MB at 100k people.

## What limits the population now

One person per account, 20,000 firms, on a 64 GB M5 Pro where the engine may use 27.8 GB:

| People | Start-up | Median seconds per day | Most GPU memory, first week | Most GPU memory, after the move | Peak of the whole process |
|---|---|---|---|---|---|
| 4M | 12 s | 0.91 | 11.3 GB | 10.4 GB | 13.4 GB |
| 5M | 15 s | 1.24 | 14.3 GB | 13.8 GB | 18.1 GB |
| 6M | 17 s | 1.37 | 16.6 GB | 16.4 GB | 20.5 GB |
| 7M | 20 s | 1.63 | 19.5 GB | 17.3 GB | 23.8 GB |
| 8M | 23 s | 1.84 | 22.0 GB | 19.9 GB | 26.8 GB |
| 9M | 25 s | 2.07 | 24.3 GB | 21.1 GB | 28.5 GB |
| 10M | 27 s | 2.22 | 26.8 GB | 24.2 GB | 30.8 GB |
| 11M | 31 s | 2.66 | 19.4 GB | 25.9 GB | 34.1 GB |

These are runs of 8 to 14 days after one warm-up day, on a GPU shared with other work. The move is the day the engine stores rare columns apart, described above. After 15 days, 8M people end in the same state with 64 and with 256 threads per group.

- Memory is the limit. The ledger, which has the longest rows, reaches the end of its 32-bit addresses at about 28M rows. An earlier check refused more than about 8.2M rows by mistake.
- 11M is the largest size tried. Its memory in use swings between days, and there is little room left above it.
- At 8M, before the move, the two largest buffers traced are the accounts and the copy kept to undo a failed day, 4.9 GB each.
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
