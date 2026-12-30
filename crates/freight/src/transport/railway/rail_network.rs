use super::*;
use bad_econ_core::{
    bundle,
    index::Partition,
    table::{DirtyRows, Link, Ref},
};
use bad_econ_world::{
    tables::{Actor, Actors},
    transport::rail::{
        Carriers, Crossings, Junctions, RailRegions, RailRoute, RailRouteRow, RailRouteView,
        RailRoutes, Segment, Segments, Station, Stations, Stop, Stops, TrackRight, TrackRights,
        junction, stop,
    },
};

pub type StopsAt = Partition<stop::station>;

#[bundle]
pub struct RailMap {
    pub carriers: Carriers,
    pub stops: Stops,
    pub routes: RailRoutes,
    pub segments: Segments,
    pub crossings: Crossings,
    pub regions: RailRegions,
    pub terms: RailTerms,
}

#[cube]
impl RailMap {
    pub(super) fn carrier(&self, stop: u32) -> u32 {
        self.stops.at(Ref::<Stop>::new(stop)).carrier().row()
    }

    pub(super) fn freight_rate(&self, carrier: u32) -> u32 {
        self.carriers
            .at(Ref::<Carrier>::new(carrier))
            .freight_rate()
    }

    pub fn owner(&self, region: u32) -> u32 {
        self.regions
            .at(Ref::<RailRegion>::new(region))
            .owner()
            .row()
    }

    pub(super) fn fare(&self, owner: u32, carrier: u32, regions: u32) -> u32 {
        let mut fee = 0;
        if owner < self.carriers.count() {
            let units = select(foreign(&self.carriers, owner, carrier), regions, 0);
            fee = units * self.carriers.at(Ref::<Carrier>::new(owner)).access_fee();
        }
        fee
    }
}

#[cube]
fn foreign(carriers: &Carriers, owner: u32, carrier: u32) -> bool {
    carriers.at(Ref::<Carrier>::new(owner)).founder().row()
        != carriers.at(Ref::<Carrier>::new(carrier)).founder().row()
}

#[cube]
pub(super) fn shares_track(
    carriers: &Carriers,
    rights: &TrackRights,
    carrier: u32,
    owner: u32,
) -> bool {
    rights
        .at(Ref::<TrackRight>::new(carrier * carriers.count() + owner))
        .granted()
}

#[cube]
pub(super) fn operating_track(actors: &Actors, firm: Ref<Actor>) -> u32 {
    actors.at(firm).rail_operating().extract(LOW_WORD)
}

#[cube]
pub(super) fn track_changed(
    carriers: &Carriers,
    rights: &TrackRights,
    actors: &Actors,
    carrier: u32,
    group: &Group,
) -> bool {
    let mut changed = false;
    for owner in group.split(0u32, carriers.count()) {
        let track = carriers.at(Ref::<Carrier>::new(owner));
        changed = changed
            || track.operating() != operating_track(actors, track.firm().target())
                && shares_track(carriers, rights, carrier, owner);
    }
    group.maximum(u32::cast_from(changed)) > 0
}

#[bundle]
pub(super) struct Survey {
    pub carriers: Carriers,
    rights: TrackRights,
    segments: Segments,
    junctions: Junctions,
    met: Partition<junction::stations>,
    pub terms: RailTerms,
}

#[derive(CubeType)]
pub(super) struct RouteTree<'a> {
    routes: &'a RailRoutes,
    stop: u32,
    carrier: u32,
    origin: u32,
    stations: u32,
}

#[cube]
impl<'a> RouteTree<'a> {
    pub(super) fn of(routes: &'a RailRoutes, stop: &StopRow, stations: u32) -> RouteTree<'a> {
        RouteTree::<'a> {
            routes,
            stop: stop.id().row(),
            carrier: stop.carrier().row(),
            origin: stop.station().row(),
            stations,
        }
    }

    pub(super) fn dirty(&self, carriers: &Carriers) -> bool {
        carriers
            .at(Ref::<Carrier>::new(self.carrier))
            .routes()
            .is(RouteCacheState::Dirty)
    }

    fn seat(&self, node: u32) -> Ref<RailRoute> {
        Ref::<RailRoute>::new(self.stop * self.stations + node)
    }

    fn route(&self, node: u32) -> RailRouteRow {
        self.routes.claim_at(self.seat(node))
    }

    pub(super) fn draw(&self, survey: &Survey, group: &Group) {
        for node in group.split(0u32, self.stations) {
            self.reset(node);
        }
        let mut remaining = self.stations;
        while remaining > 0 {
            let nearest = self.nearest(group);
            remaining = select(nearest.node < self.stations, remaining - 1, 0);
            if nearest.node < self.stations {
                if nearest.node % group.width() == group.lane() {
                    let mut settled = self.route(nearest.node);
                    settled.set_visits(1);
                }
                for target in group.split(0u32, self.stations) {
                    let pair = nearest.node * self.stations + target;
                    for at in 0..survey.met.count(pair) {
                        let edge = survey.junctions.at(survey.met.nth(pair, at)).segment();
                        self.relax(survey, &nearest, edge, target);
                    }
                }
            }
        }
    }

    pub(super) fn propagate(&self, survey: &Survey, group: &Group, #[comptime] slots: usize) {
        let mut paths = LocalRoutes::new(self, group, slots);
        let mut nearest = RouteCandidate {
            node: self.origin,
            distance: 0u32,
            foreign: 0u32,
        };
        let mut remaining = self.stations;
        while remaining > 0 && nearest.node < self.stations {
            remaining -= 1;
            if nearest.node % group.width() == group.lane() {
                paths.rows.settle(nearest.node / group.width());
            }
            for target in group.split(0u32, self.stations) {
                let slot = target / group.width();
                let pair = nearest.node * self.stations + target;
                let count = select(paths.rows.settled(slot), 0, survey.met.count(pair));
                for at in 0..count {
                    let edge = survey.junctions.at(survey.met.nth(pair, at)).segment();
                    let proposed = self.propose(survey, &nearest, edge, target);
                    paths.relax(slot, edge, &proposed);
                }
            }
            nearest = paths.nearest(self.stations, group);
        }
        paths.store(self, group);
    }

    pub(super) fn price(&self, map: &RailMap, group: &Group) {
        for node in group.split(0u32, self.stations) {
            self.finish(map, node);
        }
    }

    fn nearest(&self, group: &Group) -> RouteCandidate {
        let mut candidate = RouteCandidate::none(self.stations);
        for node in group.split(0u32, self.stations) {
            candidate.consider(&self.routes.live(self.seat(node)), node);
        }
        candidate.across(group)
    }

    fn reset(&self, node: u32) {
        let distance = select(node == self.origin, 0, UNREACHABLE);
        let mut route = self.route(node);
        route.set_distance(distance);
        route.set_foreign(distance);
        route.set_edge(Link::<Segment>::none());
        route.set_fee(0);
        route.set_visits(0);
    }

    fn propose(
        &self,
        survey: &Survey,
        nearest: &RouteCandidate,
        edge: Ref<Segment>,
        target: u32,
    ) -> RouteCandidate {
        let segment = survey.segments.at(edge);
        let owner = segment.owner();
        let track = survey.carriers.at(owner);
        let owner = owner.row();
        let connected = shares_track(&survey.carriers, &survey.rights, self.carrier, owner)
            && segment.ordinal() < track.operating()
            && (nearest.node != self.origin || owner == self.carrier);
        let length = segment.length();
        let distance = nearest.distance + length;
        let foreign =
            nearest.foreign + select(foreign(&survey.carriers, owner, self.carrier), length, 0);
        RouteCandidate {
            node: target,
            distance: select(connected, distance, UNREACHABLE),
            foreign: select(connected, foreign, UNREACHABLE),
        }
    }

    fn relax(&self, survey: &Survey, nearest: &RouteCandidate, edge: Ref<Segment>, target: u32) {
        let proposed = self.propose(survey, nearest, edge, target);
        let mut route = self.route(target);
        if proposed.beats(route.foreign(), route.distance()) {
            route.set_distance(proposed.distance);
            route.set_edge(Link::<Segment>::some(edge));
            route.set_foreign(proposed.foreign);
        }
    }

    fn finish(&self, map: &RailMap, node: u32) {
        let mut route = self.route(node);
        if route.edge().is_some() {
            let traversal = FreightRoute {
                days: 0,
                fee: 0,
                origin: self.origin,
                destination: node,
                stop: self.stop,
                foreign_distance: 0,
            }
            .traverse(map);
            route.set_fee(traversal.fee);
            route.set_visits(max(min(traversal.visits, max(traversal.segments, 1)), 1));
        }
    }
}

#[derive(CubeType)]
struct LocalRoutes {
    rows: DirtyRows,
    distance: Array<u32>,
    foreign: Array<u32>,
    edges: Array<u32>,
}

#[cube]
impl LocalRoutes {
    fn new(tree: &RouteTree<'_>, group: &Group, #[comptime] slots: usize) -> LocalRoutes {
        let mut paths = LocalRoutes {
            rows: DirtyRows::empty(),
            distance: Array::<u32>::new(comptime!(slots)),
            foreign: Array::<u32>::new(comptime!(slots)),
            edges: Array::<u32>::new(comptime!(slots)),
        };
        for node in group.split(0u32, tree.stations) {
            let slot = (node / group.width()) as usize;
            let initial = select(node == tree.origin, 0, UNREACHABLE);
            paths.distance[slot] = initial;
            paths.foreign[slot] = initial;
            paths.edges[slot] = 0u32;
        }
        paths
    }

    fn relax(&mut self, slot: u32, edge: Ref<Segment>, proposed: &RouteCandidate) {
        if proposed.beats(self.foreign[slot as usize], self.distance[slot as usize]) {
            self.distance[slot as usize] = proposed.distance;
            self.foreign[slot as usize] = proposed.foreign;
            self.edges[slot as usize] = edge.row() + 1;
            self.rows.mark(slot);
        }
    }

    fn nearest(&self, stations: u32, group: &Group) -> RouteCandidate {
        let mut best = RouteCandidate::none(stations);
        let mut pending = self.rows.pending();
        while !pending.is_empty() {
            let slot = pending.take_first();
            let candidate = RouteCandidate {
                node: group.lane() + slot * group.width(),
                foreign: self.foreign[slot as usize],
                distance: self.distance[slot as usize],
            };
            if candidate.beats(best.foreign, best.distance) {
                best = candidate;
            }
        }
        best.across(group)
    }

    fn store(&self, tree: &RouteTree<'_>, group: &Group) {
        for node in group.split(0u32, tree.stations) {
            let slot = node / group.width();
            let mut route = tree.route(node);
            route.set_distance(self.distance[slot as usize]);
            route.set_foreign(self.foreign[slot as usize]);
            route.set_edge(Link::<Segment>::stored(self.edges[slot as usize]));
            route.set_fee(0);
            route.set_visits(u32::cast_from(self.rows.settled(slot)));
        }
    }
}

#[derive(CubeType, CubeTypeMut, Clone, Copy)]
struct RouteCandidate {
    node: u32,
    distance: u32,
    foreign: u32,
}

#[cube]
impl RouteCandidate {
    fn none(stations: u32) -> RouteCandidate {
        RouteCandidate {
            node: u32::cast_from(stations),
            distance: u32::new(comptime!(i64::from(UNREACHABLE))),
            foreign: u32::new(comptime!(i64::from(UNREACHABLE))),
        }
    }

    fn beats(&self, foreign: u32, distance: u32) -> bool {
        self.foreign < foreign || self.foreign == foreign && self.distance < distance
    }

    fn consider(&mut self, route: &RailRouteView, node: u32) {
        let foreign = route.foreign();
        let distance = route.distance();
        let improve = route.visits() == 0
            && (foreign < self.foreign || foreign == self.foreign && distance < self.distance);
        self.node = select(improve, node, self.node);
        self.distance = select(improve, distance, self.distance);
        self.foreign = select(improve, foreign, self.foreign);
    }

    fn across(&self, group: &Group) -> RouteCandidate {
        let foreign = group.minimum(self.foreign);
        let distance = group.minimum(select(self.foreign == foreign, self.distance, u32::MAX));
        let node = group.minimum(select(
            self.foreign == foreign && self.distance == distance,
            self.node,
            u32::MAX,
        ));
        RouteCandidate {
            node,
            distance,
            foreign,
        }
    }
}

#[cube]
pub fn nearest_station(stations: &Stations, x: u32, y: u32) -> u32 {
    let mut chosen = 0;
    let mut distance = u32::new(comptime!(i64::from(u32::MAX)));
    for node in 0..stations.count() {
        let trip = station_distance(stations, x, y, node);
        chosen = select(trip < distance, node, chosen);
        distance = min(distance, trip);
    }
    chosen
}

#[cube]
pub fn station_distance(stations: &Stations, x: u32, y: u32, node: u32) -> u32 {
    let station = stations.at(Ref::<Station>::new(node));
    let nx = station.x();
    let ny = station.y();
    max(x, nx) - min(x, nx) + max(y, ny) - min(y, ny)
}

#[cube]
pub(super) fn requoted(carriers: &Carriers, stops: &Stops, served: &StopsAt, origin: u32) -> bool {
    let mut stale = false;
    for at in 0..served.count(origin) {
        let carrier = stops.at(served.nth(origin, at)).carrier();
        stale = stale || carriers.at(carrier).quotes().is_not(RouteCacheState::Clean);
    }
    stale
}
