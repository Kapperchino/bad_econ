use super::*;
use bad_econ_core::{
    bundle,
    graph::*,
    index::Partition,
    table::{Link, Ref},
};
use bad_econ_world::{
    tables::{Actor, Actors},
    transport::rail::{
        Carriers, Crossings, Junctions, RailRegions, RailRoute, RailRouteRow, RailRoutes, Segment,
        Segments, Station, Stations, Stop, Stops, TrackRight, TrackRights, junction, stop,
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

#[calculation]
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

#[calculation]
fn foreign(carriers: &Carriers, owner: u32, carrier: u32) -> bool {
    carriers.at(Ref::<Carrier>::new(owner)).founder().row()
        != carriers.at(Ref::<Carrier>::new(carrier)).founder().row()
}

#[calculation]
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

#[calculation]
pub(super) fn operating_track(actors: &Actors, firm: Ref<Actor>) -> u32 {
    actors.at(firm).rail_operating().extract(LOW_WORD)
}

#[calculation]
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
    group.maximum(changed as u32) > 0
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

#[value]
pub(super) struct RouteTree<'a> {
    routes: &'a RailRoutes,
    stop: u32,
    carrier: u32,
    origin: u32,
    stations: u32,
}

#[calculation]
impl<'a> RouteTree<'a> {
    pub(super) fn of(routes: &'a RailRoutes, stop: &StopRow, stations: u32) -> RouteTree<'a> {
        RouteTree::<'a> {
            routes,
            stop: stop.id().row(),
            carrier: stop.carrier.row(),
            origin: stop.station.row(),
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

    pub(super) fn draw(&self, survey: &Survey, group: &Group, plan: &SearchPlan) {
        let graph = CarrierGraph::new(self, survey);
        plan.shortest_paths::<CarrierGraph<'_, '_>>(
            &graph,
            group,
            self.stations,
            self.origin,
            UNREACHABLE,
        );
    }

    pub(super) fn price(&self, map: &RailMap, group: &Group) {
        for node in group.split(0u32, self.stations) {
            self.finish(map, node);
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

#[value]
struct CarrierGraph<'a, 'b> {
    tree: &'a RouteTree<'b>,
    survey: &'a Survey,
}

#[calculation]
impl<'a, 'b> CarrierGraph<'a, 'b> {
    fn new(tree: &'a RouteTree<'b>, survey: &'a Survey) -> Self {
        CarrierGraph::<'a, 'b> { tree, survey }
    }
}

#[calculation]
impl<'a, 'b> Graph for CarrierGraph<'a, 'b> {
    fn edges(&self, from: u32, to: u32) -> u32 {
        self.survey.met.count(from * self.tree.stations + to)
    }

    fn edge(&self, from: u32, to: u32, ordinal: u32) -> Edge {
        let pair = from * self.tree.stations + to;
        let survey = self.survey;
        let id = survey.junctions.at(survey.met.nth(pair, ordinal)).segment();
        let segment = survey.segments.at(id);
        let track = survey.carriers.at(segment.owner());
        let owner = segment.owner().row();
        let carrier = self.tree.carrier;
        let open = shares_track(&survey.carriers, &survey.rights, carrier, owner)
            && segment.ordinal() < track.operating()
            && (from != self.tree.origin || owner == carrier);
        let distance = segment.length();
        Edge {
            id: id.row(),
            penalty: select(foreign(&survey.carriers, owner, carrier), distance, 0),
            distance,
            open,
        }
    }

    fn tentative(&self, node: u32) -> Path {
        let route = self.tree.routes.live(self.tree.seat(node));
        let pending = route.visits() == 0;
        Path::new(
            select(pending, node, self.tree.stations),
            select(pending, route.foreign(), UNREACHABLE),
            select(pending, route.distance(), UNREACHABLE),
        )
    }

    fn settle(&self, node: u32) {
        self.tree.route(node).set_visits(1);
    }

    fn store(&self, path: &Path, predecessor: u32, visits: u32) {
        let mut route = self.tree.route(path.node);
        route.set_distance(path.distance);
        route.set_foreign(path.penalty);
        route.set_edge(Link::<Segment>::stored(predecessor));
        route.set_fee(0);
        route.set_visits(visits);
    }
}

#[calculation]
pub fn nearest_station(stations: &Stations, x: u32, y: u32) -> u32 {
    let mut chosen = 0;
    let mut distance = const { u32::MAX };
    for node in 0..stations.count() {
        let trip = station_distance(stations, x, y, node);
        chosen = select(trip < distance, node, chosen);
        distance = min(distance, trip);
    }
    chosen
}

#[calculation]
pub fn station_distance(stations: &Stations, x: u32, y: u32, node: u32) -> u32 {
    let station = stations.at(Ref::<Station>::new(node));
    let nx = station.x();
    let ny = station.y();
    max(x, nx) - min(x, nx) + max(y, ny) - min(y, ny)
}

#[calculation]
pub(super) fn requoted(carriers: &Carriers, stops: &Stops, served: &StopsAt, origin: u32) -> bool {
    let mut stale = false;
    for at in 0..served.count(origin) {
        let carrier = stops.at(served.nth(origin, at)).carrier();
        stale = stale || carriers.at(carrier).quotes().is_not(RouteCacheState::Clean);
    }
    stale
}
