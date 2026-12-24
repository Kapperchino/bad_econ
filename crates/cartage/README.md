# bad_econ_cartage

Road transport: what a cart carries, what it costs, and which carter takes which load. Rail is in [freight](../freight/README.md). The choice between the two is in [routing](../routing/README.md).

| File | What it holds |
| --- | --- |
| `src/haulage.rs` | `haul`, which matches the day's waiting loads with carters and settles their pay. It is also a complete example of a [`Play`](../core/README.md). |
| `src/road.rs` | The tariff and its arithmetic: loads, fares, deposits, feed and crews. Other crates call these from their own kernels. |

## Carts

- A cart carries 1,016 kg (a long ton) or 1,133 litres (40 cubic feet), whichever fills first. That is 848 kg of loose coal but 254 kg of raw cotton. The sizes are `Vehicle` and `Bulk` in `crates/domain/src/measures.rs`.
- One cart-load moves one day's journey in one railway shift. A trip takes the distance divided by `shipment_speed`, rounded up to whole days.
- The horse eats 7 kg of fodder for each shift worked, and that includes the carter's way to the load and back. A carter without fodder does not drive.

## Who drives

1. Railway companies go first, with the crew minutes they have left that day. Each sets its own fare.
2. Households with spare time and fodder of their own take what remains, at the going fare. In practice these are farm families.

`haul` runs after shopping and rail booking, so it sees only loads that go by road.

## Bids

- A client bids for all its waiting loads together, per cart-load and day. The bid is what the goods are worth to it: a merchant's selling price, what a producer earns from the output made with them, or a railway's fare per kilogram of feed. When none of these applies, the opening price counts.
- Loads with the highest bid are served first, each by the cheapest carter. The search starts close to the client and widens to the whole map. A carter never drives for less than its own fare.
- Loads that bid at least the going fare and still find no crew count as orders turned away by the railways that had no time left. This raises their fare and the number of crews they want.

## Payment

- A buyer sets aside a deposit when it orders: the going fare, but no more than the nominal fare of one and a half shifts at the starting wage for each cart-load and day.
- The carter's fee comes out of the deposit first and out of the buyer's cash after that. What the load no longer needs of the deposit goes back to the buyer.
- Goods that no carter took stay in `awaiting_cartage` and are offered again the next day. Goods on the road are in `shipments`, under the day they arrive.

## What to keep in mind

- The `Carter` table lists railway firms first and households after them. `carting_firms` says where the households begin, and `haul` depends on that order.
- Kilograms and fares round up, and loads a cart can take round down. Use the functions in `road.rs` instead of repeating the arithmetic, or the audit will find the difference.
