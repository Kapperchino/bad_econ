use super::{rail_network::RailMap, *};
use bad_econ_core::table::Reading;
use bad_econ_core::table::Ref;
use bad_econ_domain::codes::word_codes;
use bad_econ_world::transport::rail::{
    Crossing, RailQuoteView, RailRoute, RailRouteView, RailRoutes, Timetable,
};

#[derive(CubeType, Clone, Copy)]
pub struct FreightRoute {
    pub days: u32,
    pub fee: u32,
    pub origin: u32,
    pub destination: u32,
    pub stop: u32,
    pub foreign_distance: u32,
}

#[cube]
impl FreightRoute {
    pub fn replace(&mut self, path: &FreightRoute) {
        self.days = path.days;
        self.fee = path.fee;
        self.origin = path.origin;
        self.destination = path.destination;
        self.stop = path.stop;
        self.foreign_distance = path.foreign_distance;
    }

    pub fn railed(&self) -> bool {
        self.stop != ROAD
    }

    pub fn route(&self) -> Route {
        Route {
            mode: select(self.railed(), Mode::RAIL, Mode::ROAD),
            days: self.days,
            fee: self.fee,
        }
    }

    pub fn preferred_to(&self, other: &FreightRoute) -> bool {
        self.foreign_distance < other.foreign_distance
            || self.foreign_distance == other.foreign_distance && self.fee < other.fee
            || self.foreign_distance == other.foreign_distance
                && self.fee == other.fee
                && self.days < other.days
    }
}

#[derive(CubeType)]
pub struct FreightRequest {
    pub(super) animal_days: u32,
    good: u32,
    origin: u32,
    destination: u32,
    access_days: u32,
}

#[cube]
impl FreightRequest {
    pub fn new(
        profiles: &Profiles<Reading>,
        config: &EconomyConfig,
        timetable: &Timetable,
        buyer: u32,
        seller: u32,
        good: u32,
    ) -> Self {
        let buyer_at = profiles.at(Ref::new(buyer)).location();
        let trip = buyer_at.distance(&profiles.at(Ref::new(seller)).location());
        let mut origin = 0u32;
        let mut destination = 0u32;
        let mut access_days = 0u32;
        if timetable.serves() {
            let delivery = Delivery::new(buyer, seller, trip, good);
            let request = FreightRequest::delivery(config, timetable, &delivery);
            origin = request.origin;
            destination = request.destination;
            access_days = request.access_days;
        }
        FreightRequest {
            animal_days: travel_days(trip, config.shipment_speed),
            good,
            origin,
            destination,
            access_days,
        }
    }

    pub fn delivery(config: &EconomyConfig, timetable: &Timetable, delivery: &Delivery) -> Self {
        let sending = timetable.terminal(delivery.seller);
        let receiving = timetable.terminal(delivery.buyer);
        FreightRequest {
            animal_days: travel_days(delivery.trip, config.shipment_speed),
            good: delivery.good,
            origin: sending.station().row(),
            destination: receiving.station().row(),
            access_days: ceildiv(
                sending.distance() + receiving.distance(),
                config.shipment_speed,
            ),
        }
    }

    pub fn quoted(&self, timetable: &Timetable) -> FreightRoute {
        let mut route = self.animal();
        let quote = self.quote(timetable);
        if quote.stop().is_some() {
            route.days = self.access_days + quote.days();
            route.fee = quote.fee();
            route.origin = self.origin;
            route.destination = self.destination;
            route.stop = quote.stop().target().row();
            route.foreign_distance = quote.foreign();
        }
        route
    }

    pub(super) fn animal(&self) -> FreightRoute {
        FreightRoute::road(self.animal_days)
    }

    pub fn candidate(
        &self,
        config: &EconomyConfig,
        timetable: &Timetable,
        routes: &RailRoutes,
        stop: u32,
    ) -> FreightRoute {
        let terms = &timetable.terms;
        let mut result = self.animal();
        if timetable.serves() && stop != ROAD {
            let route = route_to(routes, terms, stop, self.destination);
            let fee = route.fee();
            let days = self.access_days + travel_days(route.distance(), terms.speed);
            let faster = route.edge().is_some()
                && days < self.animal_days
                && lt(
                    cartage::rail_cost(config, self.good, fee),
                    cartage::road_cost(config, self.good, self.animal_days),
                );
            result.days = select(faster, days, self.animal_days);
            result.fee = select(faster, fee, 0);
            result.origin = self.origin;
            result.destination = self.destination;
            result.stop = select(faster, stop, ROAD);
            result.foreign_distance = select(faster, route.foreign(), u32::MAX);
        }
        result
    }

    fn quote(&self, timetable: &Timetable) -> RailQuoteView {
        let limit = min(
            max(self.animal_days, self.access_days + 1) - self.access_days - 1,
            timetable.terms.ring - 1,
        );
        timetable.quote(self.origin, self.destination, limit)
    }

    pub(super) fn quoted_stop(&self, timetable: &Timetable) -> u32 {
        let mut stop = u32::new(comptime!(i64::from(ROAD)));
        if timetable.serves() {
            let quoted = self.quote(timetable).stop();
            stop = select(quoted.is_some(), quoted.target().row(), ROAD);
        }
        stop
    }
}

#[cube]
pub(super) fn route_to(
    routes: &RailRoutes,
    terms: &RailTerms,
    stop: u32,
    destination: u32,
) -> RailRouteView {
    routes.at(Ref::<RailRoute>::new(stop * terms.stations + destination))
}

#[derive(CubeType)]
pub struct RouteTraversal {
    pub(super) fee: u32,
    pub visits: u32,
    pub segments: u32,
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RouteEvent { Pending = 0 => PENDING, Region = 1 => REGION, Toll = 2 => TOLL, Done = 3 => DONE }
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WalkStep { Entry = 0 => ENTRY, Segment = 1 => SEGMENT, Closing = 2 => CLOSING, Done = 3 }
}

#[derive(CubeType)]
pub(super) struct TrackAccess {
    pub(super) owner: u32,
    region: u32,
    pub(super) units: u32,
}

#[cube]
impl TrackAccess {
    fn on(owner: u32) -> Self {
        TrackAccess {
            owner,
            region: u32::MAX,
            units: 0,
        }
    }

    fn start_on(&mut self, owner: u32) {
        self.owner = owner;
        self.region = u32::MAX;
        self.units = 0;
    }

    fn visit(&mut self, region: u32) {
        self.units += u32::cast_from(self.region != region);
        self.region = region;
    }

    fn take(&mut self, other: &TrackAccess) {
        self.owner = other.owner;
        self.units = other.units;
    }

    pub(super) fn fare(&self, map: &RailMap, carrier: u32) -> u32 {
        map.fare(self.owner, carrier, self.units)
    }
}

#[derive(CubeType)]
pub struct RouteWalk {
    node: u32,
    origin: u32,
    stop: u32,
    steps: u32,
    start: u32,
    length: u32,
    reverse: bool,
    entry: u32,
    stage: u32,
    previous: u32,
    pub(super) record: u32,
    access: TrackAccess,
    pub(super) closed: TrackAccess,
}

#[cube]
impl RouteWalk {
    pub fn new(path: &FreightRoute) -> Self {
        RouteWalk {
            node: path.destination,
            origin: path.origin,
            stop: path.stop,
            steps: 0,
            start: 0,
            length: 0,
            reverse: false,
            entry: 0,
            stage: select(
                path.stop == ROAD,
                code_word::<WalkStep>(WalkStep::Closing),
                code_word::<WalkStep>(WalkStep::Segment),
            ),
            previous: u32::MAX,
            record: u32::MAX,
            access: TrackAccess::on(ROAD),
            closed: TrackAccess::on(ROAD),
        }
    }

    pub(super) fn step(&mut self, map: &RailMap) -> u32 {
        let mut event = code_word::<RouteEvent>(RouteEvent::Pending);
        while event == RouteEvent::PENDING {
            let walking = self.stage == WalkStep::SEGMENT;
            let step = select(
                walking && self.entry < self.length,
                code_word::<WalkStep>(WalkStep::Entry),
                select(
                    walking && !self.has_next(map),
                    code_word::<WalkStep>(WalkStep::Closing),
                    self.stage,
                ),
            );
            match step {
                WalkStep::ENTRY => event = self.enter(map),
                WalkStep::SEGMENT => event = self.advance(map),
                WalkStep::CLOSING => event = self.close(),
                _ => event = code_word::<RouteEvent>(RouteEvent::Done),
            }
        }
        event
    }

    pub fn next_region(&mut self, map: &RailMap) -> u32 {
        let mut event = self.step(map);
        while event == RouteEvent::TOLL {
            event = self.step(map);
        }
        select(event == RouteEvent::REGION, self.record, max_word())
    }

    fn has_next(&self, map: &RailMap) -> bool {
        self.node != self.origin && self.steps < map.terms.stations
    }

    pub fn enter(&mut self, map: &RailMap) -> u32 {
        let offset = select(self.reverse, self.length - self.entry - 1, self.entry);
        let crossing = map.crossings.at(Ref::<Crossing>::new(self.start + offset));
        let region = crossing.region();
        let record = region.row();
        let entered = record != self.previous && record < map.regions.count();
        self.access.visit(map.regions.at(region).region());
        self.record = record;
        self.previous = record;
        self.entry += 1;
        select(
            entered,
            code_word::<RouteEvent>(RouteEvent::Region),
            code_word::<RouteEvent>(RouteEvent::Pending),
        )
    }

    fn advance(&mut self, map: &RailMap) -> u32 {
        let edge = route_to(&map.routes, &map.terms, self.stop, self.node).edge();
        let present = edge.is_some();
        let mut event = code_word::<RouteEvent>(RouteEvent::Pending);
        self.steps += 1;
        self.stage = select(
            present,
            self.stage,
            code_word::<WalkStep>(WalkStep::Closing),
        );
        if present {
            let segment = map.segments.at(edge.target());
            let owner = segment.owner().row();
            let from = segment.from().row();
            let to = segment.to().row();
            self.reverse = to == self.node;
            self.node = select(self.reverse, from, to);
            self.start = segment.first_crossing();
            self.length = segment.crossings();
            self.entry = 0;
            if owner != self.access.owner {
                self.closed.take(&self.access);
                self.access.start_on(owner);
                event = code_word::<RouteEvent>(RouteEvent::Toll);
            }
        }
        event
    }

    fn close(&mut self) -> u32 {
        self.stage = code_word::<WalkStep>(WalkStep::Done);
        self.closed.take(&self.access);
        code_word::<RouteEvent>(RouteEvent::Toll)
    }
}

#[cube]
impl FreightRoute {
    pub fn by_road(
        profiles: &Profiles<Reading>,
        config: &EconomyConfig,
        buyer: u32,
        seller: u32,
    ) -> Self {
        let buyer_at = profiles.at(Ref::new(buyer)).location();
        let trip = buyer_at.distance(&profiles.at(Ref::new(seller)).location());
        FreightRoute::road(travel_days(trip, config.shipment_speed))
    }

    pub fn traverse(&self, map: &RailMap) -> RouteTraversal {
        let carrier = map.carrier(self.stop);
        let mut walk = RouteWalk::new(self);
        let mut units = 0u32;
        let mut toll = 0u32;
        let mut event = walk.step(map);
        while event != RouteEvent::DONE {
            units += u32::cast_from(event == RouteEvent::REGION);
            if event == RouteEvent::TOLL {
                toll += walk.closed.fare(map, carrier);
            }
            event = walk.step(map);
        }
        RouteTraversal {
            fee: units * map.freight_rate(carrier) + toll,
            visits: units,
            segments: walk.steps,
        }
    }

    pub(super) fn units(&self, map: &RailMap) -> u32 {
        let mut walk = RouteWalk::new(self);
        let mut record = walk.next_region(map);
        let mut total = 0u32;
        while record < map.regions.count() {
            total += 1;
            record = walk.next_region(map);
        }
        total
    }

    pub fn visits(&self, map: &RailMap, target: u32) -> u32 {
        let mut walk = RouteWalk::new(self);
        let mut record = walk.next_region(map);
        let mut total = 0u32;
        while record < map.regions.count() {
            total += u32::cast_from(record == target);
            record = walk.next_region(map);
        }
        total
    }

    fn road(days: u32) -> Self {
        FreightRoute {
            days,
            fee: 0,
            origin: 0,
            destination: 0,
            stop: ROAD,
            foreign_distance: u32::MAX,
        }
    }
}
