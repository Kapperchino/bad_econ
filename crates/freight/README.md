# bad_econ_freight

Rail transport: laying and running track, finding routes, and booking space on trains. The network's tables are in [world](../world/README.md), the `railway` section of a scenario in [domain](../domain/README.md), and road haulage in [cartage](../cartage/README.md). [Routing](../routing/README.md) decides between road and rail.

## Modules

All of them are in `src/transport/railway/`.

| File | What it holds |
| --- | --- |
| `mod.rs` | `run`, which runs one `RailStage`. Start here. |
| `operations.rs` | Crews, upkeep, building, fuel and the materials a company buys. |
| `rail_network.rs` | The shortest-route search. |
| `routing.rs` | Quotes, and `RouteWalk`, which follows a route segment by segment. |
| `regional.rs` | Where the capacity of a stretch of track is stored. |
| `freight.rs` and `freight/` | `consign`: booking, capacity checks, billing and delivery. |

## The day

| When | What happens |
| --- | --- |
| Proposal | Routes and quotes are refreshed. |
| Work | Companies run, maintain and extend their track. |
| Provision | Quotes are refreshed again. If any company has working track, trade can use it, and each batch of orders goes through `consign`. |
| Audit | Companies that are closing give up their capacity. |

## Track

- A company lays the segments of its scenario in order, at most one a day. It needs a crew beyond the upkeep crews and the coal, steel and locomotives for the whole segment.
- A row that stands for several companies lays up to one segment a day for each. In a generated network, every company's first segment comes before anyone's second.
- One crew keeps four segments running. Without enough crews or upkeep materials, all of the company's track stands still that day.
- Capacity is counted by region and company. It is the track's level times `units_per_level`, in kilograms a day. In generated networks a level carries 20 tonnes, a fifth of an average goods train, so that a company alone can afford its first track.
- Each load asks for space on its favourite route, whether it finds any or not. What a stretch expects to carry is three quarters of yesterday's expectation and a quarter of what was asked for since.
- A company whose owner wants to grow adds levels where it expects more freight than the track can carry, up to level 10,000. A company adds at most one level a day to a stretch, and a row adds one for each of its companies that wants to grow. When materials are short, every stretch gets its share. A level costs as much as one unit of new track.
- Trains burn coal for the freight they carry. A company offers no more capacity than its coal in stock can move, and what was not used expires the next day.

## Routes

- Every firm and household uses the nearest station.
- For each company and station, the search prefers the route with the least track owned by others, then the shortest. A company can use another's track if that owner shares it, if a sharing agreement says so, or if both belong to the same founder.
- Between companies, a shipper prefers the least foreign track, then the lowest fee, then the fewest days.
- Routes are kept until the working track of a company they may use changes.

## Fares and booking

- The fee is per kilogram: the carrier's `freight_rate` for each region crossed, plus the `access_fee` of each other owner for each region of its track.
- Wagons fill by weight or by space, whichever comes first.
- The buyer's delivery deposit pays the fee. If it is too small, the seller pays the rest. If it is larger, the buyer gets the difference back.
- A load goes to the carrier with room for the most of it. Between carriers with equal room, the preferences above decide.
- When track is short, loads are served in an order shuffled every day, and a load that only fits in part is split. Loads that got nothing try once more. What is left waits for a cart.
- A seller short of cash sends the whole load by cart.

## What must hold

- Capacity sold never exceeds the capacity offered. The sum of a company's regional capacity equals its stock of the `Railway` good, which `RailGeography::audit` checks.
- A route can cross the same region twice. `room` in `freight/capacity.rs` and the claims in `freight/claims.rs` then count the load twice.
- A network has at most 256 stations.

The rules are tested in `tests/railway.rs`. [`scenarios/railway.json`](../../scenarios/railway.json) is a small network of two companies.
