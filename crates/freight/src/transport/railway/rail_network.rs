use super::*;
use bad_econ_core::{
    bundle,
    index::Partition,
    table::{Link, Ref, Unique},
};
use bad_econ_world::{
    tables::{Actor, Actors},
    transport::rail::{
        Carriers, Crossings, Junctions, RailRegions, RailRoute, RailRouteRow, RailRoutes, Segment,
        SegmentView, Segments, Station, Stations, Stop, Stops, TrackRight, TrackRights, junction,
        stop,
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

    pub(super) fn firm(&self, carrier: u32) -> u32 {
        self.carriers.at(Ref::<Carrier>::new(carrier)).firm().row()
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
            || track.operating() != operating_track(actors, track.firm())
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
    met: Partition<junction::station>,
    actors: Actors,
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

    fn route(&self, node: u32) -> RailRouteRow {
        self.routes
            .claim(Unique::<RailRoute>::assume(Ref::<RailRoute>::new(
                self.stop * self.stations + node,
            )))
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
                for at in 0..survey.met.count(nearest.node) {
                    let junction = survey.junctions.at(survey.met.nth(nearest.node, at));
                    let edge = junction.segment();
                    let segment = survey.segments.at(edge);
                    let from = segment.from().row();
                    let target = select(from == nearest.node, segment.to().row(), from);
                    if target % group.width() == group.lane() {
                        self.relax(survey, &nearest, edge, &segment, target);
                    }
                }
            }
        }
    }

    pub(super) fn price(&self, map: &RailMap, group: &Group) {
        for node in group.split(0u32, self.stations) {
            self.finish(map, node);
        }
    }

    fn nearest(&self, group: &Group) -> RouteCandidate {
        let mut candidate = RouteCandidate::none(self.stations);
        for node in group.split(0u32, self.stations) {
            candidate.consider(&self.route(node), node);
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

    fn relax(
        &self,
        survey: &Survey,
        nearest: &RouteCandidate,
        edge: Ref<Segment>,
        segment: &SegmentView,
        target: u32,
    ) {
        let owner = segment.owner();
        let firm = survey.carriers.at(owner).firm();
        let owner = owner.row();
        let connected = shares_track(&survey.carriers, &survey.rights, self.carrier, owner)
            && segment.ordinal() < operating_track(&survey.actors, firm)
            && (nearest.node != self.origin || owner == self.carrier);
        let length = segment.length();
        let distance = nearest.distance + length;
        let foreign =
            nearest.foreign + select(foreign(&survey.carriers, owner, self.carrier), length, 0);
        let mut route = self.route(target);
        let improve = connected
            && (foreign < route.foreign()
                || foreign == route.foreign() && distance < route.distance());
        if improve {
            route.set_distance(distance);
            route.set_edge(Link::<Segment>::some(edge));
            route.set_foreign(foreign);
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

#[derive(CubeType, Clone, Copy)]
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

    fn consider(&mut self, route: &RailRouteRow, node: u32) {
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
pub(super) fn upgrade_wanted(terms: &RailTerms, level: u32, demand: Ticks) -> bool {
    level > 0 && level < MAX_TRACK_LEVEL && lt(times32(level, terms.units_per_level), demand)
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
