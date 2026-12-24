# bad_econ_routing

Combines road and rail. It picks the way each delivery travels, and works out the jobs, revenue and purchases of railway companies, which run both trains and carts. The tariffs are in [cartage](../cartage/README.md) and the trains in [freight](../freight/README.md). This crate also re-exports both, so [markets](../markets/README.md) and [economy](../economy/README.md) need only this one.

## Choosing a route

`route` in `src/modes.rs` starts from the road and switches to rail only when all of these hold:

- A railway is open today, and a train connects the station nearest the seller with the station nearest the buyer.
- The whole trip by rail, with the road to and from the stations, takes fewer days.
- The rail fare is lower than the road fare.

`Shipment` in `src/shipment.rs` adds the fare per unit to a seller's price. This is the delivered price that buyers compare. The route is only a quote. Freight books the real space later, and a load that finds no room goes by road.

## Railway companies as employers

- `offer_crew_jobs` asks for the cart crews that demand calls for and the fodder can feed, plus the crews the track needs. Cash limits how many are offered. A company never plans for more than 10,000 crews (`MAXIMUM_CREW_CAPACITY`), so a row can plan for that many for each of its firms.
- `operator_demand` adds feed for the horses to materials for the track. It reports the feed separately, because running costs come before new works.
- `operator_workload` turns the minutes carted and the minutes turned away into crews, for the forecast.
- `operator_revenue` adds cart fares to rail receipts.

Kernels take `Timetables` and `Networks` as optional tables. In a world without railways the rail code is left out of the compiled program.
