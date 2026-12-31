use super::{
    super::routing::{RouteWalk, route_to},
    accounts::track,
    *,
};

#[calculation]
pub fn room(
    config: &EconomyConfig,
    map: &RailMap,
    limits: &Limits,
    path: &FreightRoute,
    load: Ticks,
    least: Ticks,
) -> Ticks {
    let longest = route_to(&map.routes, &map.terms, path.stop, path.destination).visits();
    let least = maximum(least, ticks(1, 0));
    let mut room = load;
    let mut walk = RouteWalk::new(path);
    let mut region = walk.next_region(map);
    while region < map.regions.count() && !lt(room, least) {
        let held = limits.at(track(config, region)).available();
        room = minimum(room, held);
        region = walk.next_region(map);
    }
    let mut walk = RouteWalk::new(path);
    let mut region = walk.next_region(map);
    while region < map.regions.count() && !lt(room, least) {
        let held = limits.at(track(config, region)).available();
        if lt(held, times(room, longest).value) {
            room = minimum(room, divide(held, max(path.visits(map, region), 1)));
        }
        region = walk.next_region(map);
    }
    select(lt(room, least), zero(), room)
}
