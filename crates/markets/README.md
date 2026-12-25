# bad_econ_markets

Everything that changes hands between people and firms: jobs, wages, goods, prices and news. It also holds household moves in search of work, and the measures and checks of the daily audit. The order in which markets run belongs to [economy](../economy/README.md). What farms, mills and households do on their own belongs to [agents](../agents/README.md).

## Modules

| Path in `src/` | What it holds |
| --- | --- |
| `households/employment.rs` | What a worker makes of a job offer, contracts, and how firms set wages. |
| `households/mobility.rs` | Moving house for work or food. |
| `households/consumption.rs` | What a household wants to buy. |
| `market/hiring.rs` | `offer_jobs`, which puts workers and vacancies on the job ladder. |
| `settlement/` | `labor.rs` signs contracts, `payroll.rs` pays wages, `withholding.rs` works out income tax and payroll charges. |
| `market/eligibility.rs` | Who may sell what to whom. |
| `market/demand.rs`, `purses.rs`, `assignment.rs`, `posting.rs` | One round of a market in order: orders, budgets, matching, deals. |
| `market/crew.rs` | The households behind each shopper. |
| `market/unmet.rs`, `feedback.rs` | Orders nobody filled, and how sellers hear of them. |
| `market/pricing.rs`, `distribution.rs`, `rivals.rs` | Prices of producers, prices and staffing of merchants, and the survey of competitors. |
| `market/positions.rs`, `earmarks.rs`, `producer_bids.rs` | Which goods a merchant stocks, the cash it sets aside for them, and its bids for producers' stock. |
| `market/services.rs` | The going price of building work and haulage. |
| `market/news.rs` | What the people of each town know. |
| `market/exchange/` | Brokers: their desks, commissions, contacts and visitors. |
| `exports.rs` | Foreign buyers. |
| `accounting/audit/` | The metrics, histograms and ledger checks of the daily audit. |

To follow one market, start with `Assignment::side_by_side` in `market/assignment.rs`. For wages, start with `bid_for_vacancies` and `adjust_wage` in `households/employment.rs`.

## Jobs

- Workers take turns by lottery. Each picks the job with the best pay per minute, counting the time spent travelling, adjusted for the state of the equipment and the safety provision. Ties go to the current employer.
- Households look for work in crowds. A crowd is drawn by lot each day from the households of one town, so it mixes union members with others and rich with poor. It asks as one for jobs for all its members who want work. Members outside a union also ask at struck firms, because only they cross picket lines, and take the better of the two offers.
- The jobs a crowd finds go to its members one after another, starting from a random one. Each member then weighs its own job by the rules here, so distance, time and pay are always its own.
- A job must lie within `search_radius`, and the shift with the way there and back must fit in the day.
- Workers turn down pay that buys less bread than they could make at home in the same time.
- Firms hire only the shifts they can pay for. The wages move from cash into escrow at once.
- Most contracts run for a fortnight. Coal mines hire by the month. Farms hire landless workers by the year and workers with plots by the day. Struck firms hire by the day.
- A worker whose employer planned no work may look elsewhere only when that employer cannot afford a shift. Workers on seasonal farms may take a temporary job and keep their own.
- Blacklisted workers get no job, and only workers outside a union cross a picket line. A group with some union members crosses it by lot, as often as the share of the others. The rules are in [labor](../labor/README.md).

## Wages

Wages move by `wage_increment` and stay between 1 and 10,000 per minute. The minimum wage and an agreed union wage are floors. A firm short of cash posts less and remembers the higher rate in `uncapped_wage`.

| In the industrial economy | What the firm does |
| --- | --- |
| Jobs stayed open yesterday and today's plan needs more workers than came | Raises the wage, if it can pay the rise and still fund every planned shift. Struck firms do not. |
| Every planned job was filled | Cuts the wage, unless its workers are organised. |
| Its workers are organised | Never cuts. Raises when its spare cash covers 30 days of the rise. |

`union_protection` is the daily chance that a firm counts as organised. Where workers can form unions, only firms with union members can. In the agrarian economy a firm raises its wage when jobs stay open and cuts it otherwise.

## Moving

Households look for a new home in the evening. `describe_workplaces`, `list_movers`, `plan_moves` and `follow_openings` run in that order, called from `propose` in [enterprise](../enterprise/README.md).

- Landless households look when they are idle and found no bread for sale. In the industrial economy they also look when they have no job, or a job too far away to commute. Rural households look every 30 days, when paid work would pay better than their land.
- A move costs a fare of 100 for each person, and nobody sets off without it.
- `describe_workplaces` works out each firm's openings, pay, rent and the cheapest bread and fuel near it once a day, and every household looking at the firm reads that.
- A household with an employer moves toward that employer. Others sample up to 128 firms that are hiring, can pay, and lie beyond commuting distance. Bread and fuel must be on sale there, the first days must be affordable, and the pay must exceed the daily costs. The best paid opening wins, then the nearest.
- Households without an employer who pick the same firm draw lots, so that about one worker sets off for each opening. The others stay and may try again the next evening.
- When an opening has room for only some of a group, the group splits. See [enterprise](../enterprise/README.md).
- A hungry, idle household that finds no job heads for the nearest bread seller it can afford, out of 16 it looks at.

## Shopping

- With `StoreNetwork::Separate`, households buy only from shops. Shops buy from distributors and from producers large enough to sell direct. A shop with a capacity of 50 or more can buy from any factory. Distributors buy from producers, and from each other when the resale pays. Producers buy from distributors or direct sellers.
- Buyers compare delivered prices.
- Households buy whichever fuel gives cheaper heat. A unit of coal heats twice as much as a unit of wood.
- They buy cloth, furniture and other durables only with a full food reserve and more cash than 30 days of food and rent cost.
- A mill or bakery with a batch in stock pays no more for inputs than its output earns after labor.

### Shopping together

A world with many households has too many buyers to match one by one. So households form crowds before each round of shopping, and a crowd is one buyer.

- A crowd holds households of one town with similar cash per person. `order_groups` in the scenario sets how many crowds there may be, and how similar follows from that. When it is `"each"`, or there are no more households than that, each one shops alone.
- A crowd orders what its members want, added up, and has their cash to spend. Each member puts in only whole units' worth at the last price it paid, and keeps the change for its rent. A member that is itself a group of people keeps change for each of them: with `c` cash a head and a price of `p`, that is `cp / (2c + p)` a head. It is nearly all the cash of the poor and half a unit's price for the rich. Someone alone keeps exactly what is left over.
- A member's cash goes first to the most urgent thing that member wants, and to later things once that is settled. Others in the crowd may start elsewhere: one that needs no fuel spends on clothes from the start.
- What it buys is divided by how much each member wanted and can pay for, at the crowd's average price. The few units that no member could pay for alone go to those still short, and the others cover them in proportion to the cash they have left.
- When only part of an order is filled, every member gets the same share of it. Alone, some would get all they wanted and others nothing.

A buyer who goes without looks through up to 128 displays from a random starting point. The order counts as missed at the cheapest seller with stock that it could afford. If all of them are bare, it counts at the first one the buyer comes to. When nobody within reach has stock, the town also records the shortage, and the news spreads it.

## Prices

- Producers raise prices when orders outrun stock and lower them when stock piles up. In the industrial economy with home production, prices are also drawn toward cost. While there are orders, they stop cutting at cost.
- Merchants add no markup. A stocked shelf follows orders against stock. An empty shelf moves toward the higher of two prices: the cheapest rival's delivered price, or the cost of restocking plus handling.
- A merchant pays no more for stock than its own price less handling (`resale_ceiling`).
- Each merchant surveys its rivals within `search_radius` every 7 days.
- Building work and haulage have one going price each: the average of open providers, weighted by their orders.

## Merchants

- They learn demand from orders (`sensed_demand`). When their stock could have filled the orders they missed, all of them count. Otherwise they count sales plus a daily share of the missed orders, because an empty-handed buyer orders several days' worth and asks again.
- A merchant tries a new good when customers ask for it. It keeps the good if it sells above cost and handling at a weekly review. It clears out a trial after 14 days without success, and any good after 60 days without a sale.
- Coal and wood stay on the books through the warm months.
- Dealers bid for producers' stock, and the highest bid is served first.

## News

- A town knows its own market. It hears of another town's market only when a firm in one bought from a firm in the other, and it passes on nothing it heard. News fades over 30 days.
- For each good, the news names the town with the cheapest average price, and the town with the worst shortage among those where nobody makes or sells it.
- People who work for a merchant, earn from carting, or paid a broker hear all of their town's news. Others know the sellers in their own town, and judge shortages by themselves and 4 neighbours.

## Brokers

Brokers are distributors that introduce buyers to suppliers. They work only with `CommercialNetworks::Enabled`.

- A firm that buys grain, flour or other inputs from an unknown supplier in another town asks a broker for an introduction. It offers up to a quarter of its cash.
- The commission starts at 25‰ and moves between 5‰ and 150‰, toward what pays the broker's desk.
- A desk without business for 14 days opens one day in 7.
- A firm keeps up to 32 contacts, 4 for each good and kind of relationship. They fade over 90 days.
- A visitor pays for 15 minutes of the broker's time plus the broker's margin.

## Exports

Foreign buyers order cloth, iron and coal from distributors. They pay at most the opening price, plus the cheapest carriage from a works in range and handling, plus a margin. Stock and foreign credit limit each sale. Orders left unfilled count as demand.

## What to keep in mind

- Escrow, unfinished output and unpaid sums must be empty when the audit runs, or the day fails with `UNSETTLED_COMMITMENTS`. Goods on the road must match the deliveries booked for each day, or it fails with `TRANSIT_MISMATCH`.
- Matching packs a price into 24 bits. Keep every price within `PRICE_LIMIT`.
- A missed order reaches its seller through `Refusals`. `feedback::apply` sets `unfilled` from it after shopping, so a value written there during a round is lost.
