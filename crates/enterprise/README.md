# bad_econ_enterprise

The life of a firm and of the household behind it: founding, growth, ownership, dividends, sale, closing and inheritance. It also moves people between groups. What a firm does on an ordinary day belongs to [agents](../agents/README.md) and [markets](../markets/README.md).

## Modules

| File in `src/` | What it holds |
| --- | --- |
| `lib.rs` | `propose`, where every household and firm makes its request for the evening. |
| `runtime.rs` | `schedule`, the steps that run during the day. |
| `opportunities.rs`, `vacancies.rs`, `placement.rs` | What a founder considers: firms worth copying, trades nobody has, and sites. |
| `consulting.rs` | Paying a broker for news before a decision. |
| `formation.rs` | New firms and new households. |
| `management.rs`, `companies.rs` | Which firm an owner runs today, and which sites belong to one company. |
| `ownership.rs`, `shares.rs` | Shares, dividends and corporate tax. |
| `acquisitions.rs` | Buying whole businesses. |
| `transitions.rs`, `settlement.rs`, `succession.rs`, `assets.rs` | Carrying out requests: moves, investments, closings, estates. |
| `regrouping.rs` | People who change groups. |

## How a request works

1. In the evening `propose` runs on the GPU. Each household or firm may file one request: found a firm, join a group of firms, expand, move, invest, buy a business, close, close half a group, form a household, give up land or settle an estate.
2. The host reads the requests. [simulation](../simulation/README.md) calls `propose` from `crates/simulation/src/registry/commit.rs` and decides whether rows must be added.
3. `transitions_in_rows` carries them out: new households first, then each request in turn, then acquisitions.

## Founding a firm

- By default 80 in 1,000 households are interested in business (`EntrepreneurshipPolicy`). The draw is made once per household. In groups it is made for each adult every 30 days.
- A founder needs 10,000 in cash per head (`ENTRY_CAPITAL`), no arrears, and no firm already under management.
- The founder first looks for a trade that people lack, as the [news](../markets/README.md) tells it. It must know the price of every input and where to get tools. Otherwise it visits up to 32 firms. It copies a producer that leaves orders unfilled, or opens a shop or warehouse for goods that are in stock. It takes the best margin that half its cash can pay for.
- If nothing pays, it looks for a business to buy.
- Someone who does not hear trade news pays the cheapest open broker in town for it on the evening before.
- The founder invests half its cash. The firm starts as `Forming`, with a building to put up, and takes no orders until it opens.

| New business | Where it goes |
| --- | --- |
| Fills a missing trade | The nearest valid site to the founder's home |
| Copies a producer | Beside the firm it copies |
| Shop | The founder's home |
| Warehouse | Where the most unmet need falls to each rival within `search_radius` |

With regional property the founder must own the land.

## Growth and investors

- A firm that wants more capacity files a building project. The capacity counts once the building is done. The decision itself is `Expansion` in [agents](../agents/README.md).
- Every 30 days a household with 20,000 a head and no investment yet looks at 16 firms. It puts 5,000 into the first one within `search_radius` that is profitable, has demand and holds less cash than its operating reserve.
- New shares are priced at book value and come to at most a quarter of the firm. The founder always keeps a share.

## Ownership and dividends

- An owner of several firms runs one of them a day, in turn.
- A firm pays out a share of the day's profit, 100‰ by default, from cash above its reserve. The reserve is the larger of its operating reserve and the scenario's `reserve`. Landlords keep only the operating reserve.
- Corporate tax comes out of the profit first.
- Dividends are split by shares. A dead owner's estate receives none until it is settled.

## Acquisitions

- Households buy with up to half their cash. Firms buy every 30 days with cash above their reserve. A buyer looks at 32 firms and prefers its own trade.
- A firm is worth its assets plus 7 days of profit to the buyer. The owner asks for more or less depending on a fixed stubbornness, plus 30 days of profit, and never less than half the assets. The sale goes through when the buyer can pay the price and thinks the firm worth it.
- A company with fewer than 250 workers and 25 sites buys only in trades it already has.
- A company is sold with all its sites, and trades at most once a day.

## Closing and inheritance

- A liquidating firm closes after its loans are repaid. Cash, goods, land, equipment, the strike fund and goods on the road go to the owners by share.
- An estate goes to a living household that once split off from it. Without one it goes to the nearest living household, first within the same property region. Land stays within its region.
- An estate that cannot be settled yet is tried again every 30 days.

## Forming households and moving

- An adult splits off when the household has at least 5,000 in cash, and takes a fair share of cash, goods and land.
- A move costs 100 for each person, takes at least one day, and ends when the household arrives. Household land is given up on arrival, except in an agrarian economy without property regions.

Who wants to move, and where, is decided in [markets](../markets/README.md).

## Groups

People change groups only when the scenario sets `groups` to fewer than there are people, and has neither `finance` nor `payroll`. Otherwise none of these steps run. The attributes that define a group are in [domain](../domain/README.md). `People` in `regrouping.rs` gives their values, and [core](../core/README.md) does the matching.

A group splits when part of it does something the rest does not. The reason is a `Parting`:

| Reason | Who parts |
| --- | --- |
| `Unhired` | Those for whom an employer had no room |
| `Migrating` | Those who leave for a job elsewhere |
| `WalkingOut` | Union members who go on strike |
| `Pardoned` | Those whose blacklisting ends |
| `Dismissed` | Union members who lose their job |
| `Unhoused` | Those who lose their home. The unpaid rent goes with them |

1. In the evening `regroup` sorts groups by the attributes the movers will have and pairs neighbours.
2. Movers join a matching group, or take an empty row. Migrants always take an empty row, because they travel. At least one adult stays behind.
3. When empty rows run short, whole groups that match merge. The target is one empty row for every 16 groups. A merged group is at most four times the average size. Groups that own a firm, hold shares, employ officers, do research or wait for goods do not merge.
4. The next morning people, cash and goods move. Strikers and dismissed workers are all union members. Other movers take a share of the group's members, drawn by lot.

A match needs the same job, union standing, property region, part of the map and kind of home. Landlord and wealth count too while at least half the reserve is empty.

## Groups of firms

With `firm_groups`, a row can hold many firms. See [domain](../domain/README.md). With `"each"`, every founder starts a row.

- Once there are as many rows as `firm_groups`, a founder joins a row instead of starting one (`Join`). A producer joins the firm it copied. A shop or warehouse joins a working one nearby that sells the same good, and starts a new row if there is none.
- The founder puts in half its cash and receives shares in the row. The new firm has a building to put up, like any other. A household that already holds shares does not found.
- When a row with several firms fails, half of them close (`Shrink`). Their workers lose their jobs and their part of the unpaid rent is written off. The others stay, dormant, and may open again. A row with one firm closes as usual.
- A row has one owner, and is bought and sold whole.

## What to keep in mind

- Splits use whole numbers, and what does not divide stays behind. Nothing may be lost. `tests/groups.rs` checks it with `people_change_groups_without_losing_anybody_or_anything_on_gpu`.
- A new column that holds money or goods needs a rule here, or its contents disappear. `TransferableAssets` in `src/assets.rs` covers closings and estates. `SHARED_FIELDS` in `crates/domain/src/groups.rs` covers splits.
- `propose` only writes requests. Balances change when the request is carried out or when people regroup in the morning.
