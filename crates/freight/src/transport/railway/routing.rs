use super::*;
use bad_econ_domain::codes::word_codes;

#[derive(CubeType, Clone, Copy)]
pub struct FreightRoute {
    pub days: u32,
    pub fee: u32,
    pub origin: u32,
    pub destination: u32,
    pub carrier: u32,
    pub foreign_distance: u32,
}

#[cube]
impl FreightRoute {
    pub fn replace(&mut self, path: &FreightRoute) {
        self.days = path.days;
        self.fee = path.fee;
        self.origin = path.origin;
        self.destination = path.destination;
        self.carrier = path.carrier;
        self.foreign_distance = path.foreign_distance;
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
    origin: u32,
    destination: u32,
    access_days: u32,
}

#[cube]
impl FreightRequest {
    pub fn new(actors: &ActorTable, config: &EconomyConfig, buyer: u32, seller: u32) -> Self {
        let animal_days = travel_days(actors.distance(buyer, seller), config.shipment_speed);
        let mut origin = 0u32;
        let mut destination = 0u32;
        let mut access_days = 0u32;
        if rail_network::has_routes(&config.transport.rail) {
            let stations = FreightRequest::between_stations(
                config,
                animal_days,
                buyer,
                seller,
                rail_network::station_access(
                    &config.transport.rail,
                    buyer,
                    StationAccess::DISTANCE,
                ),
            );
            origin = stations.origin;
            destination = stations.destination;
            access_days = stations.access_days;
        }
        FreightRequest {
            animal_days,
            origin,
            destination,
            access_days,
        }
    }

    fn between_stations(
        config: &EconomyConfig,
        animal_days: u32,
        buyer: u32,
        seller: u32,
        buyer_access: u32,
    ) -> Self {
        FreightRequest {
            animal_days,
            origin: rail_network::station_access(
                &config.transport.rail,
                seller,
                StationAccess::STATION,
            ),
            destination: rail_network::station_access(
                &config.transport.rail,
                buyer,
                StationAccess::STATION,
            ),
            access_days: ceildiv(
                rail_network::station_access(
                    &config.transport.rail,
                    seller,
                    StationAccess::DISTANCE,
                ) + buyer_access,
                config.shipment_speed,
            ),
        }
    }

    pub(super) fn animal(&self) -> FreightRoute {
        FreightRoute::road(self.animal_days)
    }

    pub fn candidate(&self, config: &EconomyConfig, company: u32) -> FreightRoute {
        let mut result = self.animal();
        if rail_network::has_routes(&config.transport.rail)
            && company < config.transport.rail.company_count
        {
            let base = rail_network::route_cell(
                &config.transport.rail,
                company,
                self.origin,
                self.destination,
            );
            let carrier = config
                .transport
                .rail
                .routes
                .get(base + RouteCell::CARRIER as u32);
            let days = self.access_days
                + travel_days(
                    config
                        .transport
                        .rail
                        .routes
                        .get(base + RouteCell::DISTANCE as u32),
                    config.shipment_speed * config.transport.rail.speed_multiplier,
                );
            let faster = carrier < config.transport.rail.company_count
                && days < self.animal_days
                && config
                    .transport
                    .rail
                    .routes
                    .get(base + RouteCell::FEE as u32)
                    < cartage::rate(config, self.animal_days);
            result.days = select(faster, days, self.animal_days);
            result.fee = select(
                faster,
                config
                    .transport
                    .rail
                    .routes
                    .get(base + RouteCell::FEE as u32),
                0,
            );
            result.origin = self.origin;
            result.destination = self.destination;
            result.carrier = select(faster, carrier, ROAD);
            result.foreign_distance = select(
                faster,
                config
                    .transport
                    .rail
                    .routes
                    .get(base + RouteCell::FOREIGN as u32),
                u32::MAX,
            );
        }
        result
    }

    fn quote_index(&self, config: &EconomyConfig) -> u32 {
        let limit = min(
            max(self.animal_days, self.access_days + 1) - self.access_days - 1,
            config.ring - 1,
        );
        (self.origin * config.transport.rail.nodes + self.destination) * config.ring + limit
    }

    pub(super) fn quoted_carrier(&self, config: &EconomyConfig) -> u32 {
        let mut company = u32::new(comptime!(i64::from(ROAD)));
        if rail_network::has_routes(&config.transport.rail) {
            company = config.transport.rail.quotes.get(self.quote_index(config));
        }
        company
    }

    pub fn preferred(&self, config: &EconomyConfig) -> FreightRoute {
        let mut route = self.animal();
        if rail_network::has_routes(&config.transport.rail) {
            let i = self.quote_index(config);
            let table = QuoteTable::new(config.transport.rail.nodes, config.ring);
            let carrier = config.transport.rail.quotes.get(i);
            if carrier < config.transport.rail.company_count {
                let days = self.access_days + config.transport.rail.quotes.get(table.days(i));
                let fee = config.transport.rail.quotes.get(table.fee(i));
                if days < self.animal_days && fee < cartage::rate(config, self.animal_days) {
                    route.days = days;
                    route.fee = fee;
                    route.origin = self.origin;
                    route.destination = self.destination;
                    route.carrier = carrier;
                    route.foreign_distance = config.transport.rail.quotes.get(table.foreign(i));
                }
            }
        }
        route
    }
}

#[derive(CubeType, Clone, Copy)]
pub struct DeliveryRequest {
    pub buyer: u32,
    pub seller: u32,
    pub trip: u32,
    pub buyer_access: u32,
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

    pub(super) fn fare(&self, network: &RailNetwork, carrier: u32) -> u32 {
        rail_network::access_fare(network, self.owner, carrier, self.units)
    }
}

#[derive(CubeType)]
pub struct RouteWalk {
    node: u32,
    origin: u32,
    carrier: u32,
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
            carrier: path.carrier,
            steps: 0,
            start: 0,
            length: 0,
            reverse: false,
            entry: 0,
            stage: select(
                path.carrier == ROAD,
                code_word::<WalkStep>(WalkStep::Closing),
                code_word::<WalkStep>(WalkStep::Segment),
            ),
            previous: u32::MAX,
            record: u32::MAX,
            access: TrackAccess::on(ROAD),
            closed: TrackAccess::on(ROAD),
        }
    }

    pub(super) fn step(&mut self, network: &RailNetwork) -> u32 {
        let mut event = code_word::<RouteEvent>(RouteEvent::Pending);
        while event == RouteEvent::PENDING {
            let walking = self.stage == WalkStep::SEGMENT;
            let step = select(
                walking && self.entry < self.length,
                code_word::<WalkStep>(WalkStep::Entry),
                select(
                    walking && !self.has_next(network),
                    code_word::<WalkStep>(WalkStep::Closing),
                    self.stage,
                ),
            );
            match step {
                WalkStep::ENTRY => event = self.enter(network),
                WalkStep::SEGMENT => event = self.advance(network),
                WalkStep::CLOSING => event = self.close(),
                _ => event = code_word::<RouteEvent>(RouteEvent::Done),
            }
        }
        event
    }

    pub fn next_region(&mut self, network: &RailNetwork) -> u32 {
        let mut event = self.step(network);
        while event == RouteEvent::TOLL {
            event = self.step(network);
        }
        select(event == RouteEvent::REGION, self.record, max_word())
    }

    fn has_next(&self, network: &RailNetwork) -> bool {
        self.node != self.origin && self.steps < network.nodes
    }

    pub fn enter(&mut self, network: &RailNetwork) -> u32 {
        let offset = select(self.reverse, self.length - self.entry - 1, self.entry);
        let record = rail_network::segment_region(network, self.start + offset);
        let region = rail_network::region(network, record, RegionRecord::REGION);
        let entered = record != self.previous && record < network.region_count;
        self.access.visit(region);
        self.record = record;
        self.previous = record;
        self.entry += 1;
        select(
            entered,
            code_word::<RouteEvent>(RouteEvent::Region),
            code_word::<RouteEvent>(RouteEvent::Pending),
        )
    }

    fn advance(&mut self, network: &RailNetwork) -> u32 {
        let edge = rail_network::route_word(
            network,
            self.carrier,
            self.origin,
            self.node,
            RouteCell::EDGE,
        );
        let present = edge < network.segment_count;
        let mut event = code_word::<RouteEvent>(RouteEvent::Pending);
        self.steps += 1;
        self.stage = select(
            present,
            self.stage,
            code_word::<WalkStep>(WalkStep::Closing),
        );
        if present {
            let owner = rail_network::segment(network, edge, SegmentRecord::OWNER);
            self.reverse = rail_network::segment(network, edge, SegmentRecord::TO) == self.node;
            self.node = select(
                self.reverse,
                rail_network::segment(network, edge, SegmentRecord::FROM),
                rail_network::segment(network, edge, SegmentRecord::TO),
            );
            self.start = rail_network::segment(network, edge, SegmentRecord::REGIONS);
            self.length = rail_network::segment(network, edge, SegmentRecord::REGION_COUNT);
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
    pub fn by_road(actors: &ActorTable, config: &EconomyConfig, buyer: u32, seller: u32) -> Self {
        FreightRoute::road(travel_days(
            actors.distance(buyer, seller),
            config.shipment_speed,
        ))
    }

    pub fn traverse(&self, network: &RailNetwork) -> RouteTraversal {
        let mut walk = RouteWalk::new(self);
        let mut units = 0u32;
        let mut toll = 0u32;
        let mut event = walk.step(network);
        while event != RouteEvent::DONE {
            units += u32::cast_from(event == RouteEvent::REGION);
            if event == RouteEvent::TOLL {
                toll += walk.closed.fare(network, self.carrier);
            }
            event = walk.step(network);
        }
        RouteTraversal {
            fee: units * rail_network::company(network, self.carrier, CompanyRecord::FREIGHT_RATE)
                + toll,
            visits: units,
            segments: walk.steps,
        }
    }

    pub(super) fn units(&self, network: &RailNetwork) -> u32 {
        let mut walk = RouteWalk::new(self);
        let mut record = walk.next_region(network);
        let mut total = 0u32;
        while record < network.region_count {
            total += 1;
            record = walk.next_region(network);
        }
        total
    }

    pub fn visits(&self, network: &RailNetwork, target: u32) -> u32 {
        let mut walk = RouteWalk::new(self);
        let mut record = walk.next_region(network);
        let mut total = 0u32;
        while record < network.region_count {
            total += u32::cast_from(record == target);
            record = walk.next_region(network);
        }
        total
    }
}

#[cube]
impl FreightRoute {
    fn road(days: u32) -> Self {
        FreightRoute {
            days,
            fee: 0,
            origin: 0,
            destination: 0,
            carrier: ROAD,
            foreign_distance: u32::MAX,
        }
    }
}

#[cube]
impl DeliveryRequest {
    pub fn new(economy: &EconomyView<'_>, buyer: u32, seller: u32, trip: u32) -> Self {
        let config = economy.ledger.config;
        let mut buyer_access = 0u32;
        if rail_network::has_routes(&config.transport.rail) {
            buyer_access = rail_network::station_access(
                &config.transport.rail,
                buyer,
                StationAccess::DISTANCE,
            );
        }
        DeliveryRequest {
            buyer,
            seller,
            trip,
            buyer_access,
        }
    }

    fn road_days(&self, config: &EconomyConfig) -> u32 {
        travel_days(self.trip, config.shipment_speed)
    }

    fn freight(&self, config: &EconomyConfig, road_days: u32) -> FreightRequest {
        FreightRequest::between_stations(
            config,
            road_days,
            self.buyer,
            self.seller,
            self.buyer_access,
        )
    }

    pub fn may_book(&self, config: &EconomyConfig) -> bool {
        let days = self.road_days(config);
        let freight = self.freight(config, days);
        days > config.ring
            || (rail_network::serves_buyer(&config.transport.rail, self.buyer, config.ring)
                && freight.quoted_carrier(config) < config.transport.rail.company_count)
    }

    pub fn quote(&self, config: &EconomyConfig) -> FreightRoute {
        let days = self.road_days(config);
        let mut route = FreightRoute::road(days);
        if rail_network::has_routes(&config.transport.rail) {
            route.replace(&self.freight(config, days).preferred(config));
        }
        route
    }
}
