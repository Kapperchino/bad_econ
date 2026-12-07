use super::*;
use crate::domain::codes::word_codes;

#[derive(CubeType, Clone, Copy)]
pub(in crate::simulation::economy) struct FreightRoute {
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
pub(in crate::simulation::economy) struct FreightRequest {
    pub(super) animal_days: u32,
    origin: u32,
    destination: u32,
    access_days: u32,
}

#[cube]
impl FreightRequest {
    pub(in crate::simulation::economy) fn new(
        actors: &ActorTable,
        config: &EconomyConfig,
        buyer: u32,
        seller: u32,
    ) -> Self {
        let animal_days = travel_days(actors.distance(buyer, seller), config.shipment_speed);
        let mut origin = 0u32;
        let mut destination = 0u32;
        let mut access_days = 0u32;
        if config.railway.has_routes() {
            let stations = FreightRequest::between_stations(
                config,
                animal_days,
                buyer,
                seller,
                config
                    .railway
                    .station_access(buyer, StationAccess::DISTANCE),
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
            origin: config
                .railway
                .station_access(seller, StationAccess::STATION),
            destination: config.railway.station_access(buyer, StationAccess::STATION),
            access_days: ceildiv(
                config
                    .railway
                    .station_access(seller, StationAccess::DISTANCE)
                    + buyer_access,
                config.shipment_speed,
            ),
        }
    }

    pub(super) fn animal(&self) -> FreightRoute {
        FreightRoute::road(self.animal_days)
    }

    pub(super) fn candidate(&self, config: &EconomyConfig, company: u32) -> FreightRoute {
        let mut result = self.animal();
        if config.railway.has_routes() && company < config.railway.company_count {
            let base = config
                .railway
                .route_cell(company, self.origin, self.destination);
            let carrier = config.railway.routes.get(base + RouteCell::CARRIER as u32);
            let days = self.access_days
                + travel_days(
                    config.railway.routes.get(base + RouteCell::DISTANCE as u32),
                    config.shipment_speed * config.railway.speed_multiplier,
                );
            let faster = carrier < config.railway.company_count
                && days < self.animal_days
                && config.railway.routes.get(base + RouteCell::FEE as u32)
                    < cartage::rate(config, self.animal_days);
            result.days = select(faster, days, self.animal_days);
            result.fee = select(
                faster,
                config.railway.routes.get(base + RouteCell::FEE as u32),
                0,
            );
            result.origin = self.origin;
            result.destination = self.destination;
            result.carrier = select(faster, carrier, ROAD);
            result.foreign_distance = select(
                faster,
                config.railway.routes.get(base + RouteCell::FOREIGN as u32),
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
        (self.origin * config.railway.nodes + self.destination) * config.ring + limit
    }

    pub(super) fn quoted_carrier(&self, config: &EconomyConfig) -> u32 {
        let mut company = u32::new(comptime!(i64::from(ROAD)));
        if config.railway.has_routes() {
            company = config.railway.quotes.get(self.quote_index(config));
        }
        company
    }

    pub(in crate::simulation::economy) fn preferred(&self, config: &EconomyConfig) -> FreightRoute {
        let mut route = self.animal();
        if config.railway.has_routes() {
            let i = self.quote_index(config);
            let table = QuoteTable::new(config.railway.nodes, config.ring);
            let carrier = config.railway.quotes.get(i);
            if carrier < config.railway.company_count {
                let days = self.access_days + config.railway.quotes.get(table.days(i));
                let fee = config.railway.quotes.get(table.fee(i));
                if days < self.animal_days && fee < cartage::rate(config, self.animal_days) {
                    route.days = days;
                    route.fee = fee;
                    route.origin = self.origin;
                    route.destination = self.destination;
                    route.carrier = carrier;
                    route.foreign_distance = config.railway.quotes.get(table.foreign(i));
                }
            }
        }
        route
    }
}

#[derive(CubeType, Clone, Copy)]
pub(in crate::simulation::economy) struct DeliveryRequest {
    pub buyer: u32,
    pub seller: u32,
    pub trip: u32,
    pub buyer_access: u32,
}

#[derive(CubeType)]
pub(super) struct RouteTraversal {
    pub(super) fee: u32,
    pub(super) visits: u32,
    pub(super) segments: u32,
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RouteEvent { Pending = 0 => PENDING, Region = 1 => REGION, Toll = 2 => TOLL, Done = 3 => DONE }
}

word_codes! {
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WalkStep { Entry = 0 => ENTRY, Segment = 1 => SEGMENT, Fallback = 2 => FALLBACK, Closing = 3 => CLOSING, Done = 4 }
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
        self.units += u32::cast_from(self.region != u32::MAX && self.region != region);
        self.region = region;
    }

    fn take(&mut self, other: &TrackAccess) {
        self.owner = other.owner;
        self.units = other.units;
    }

    pub(super) fn fare(&self, network: &RailNetwork, carrier: u32) -> u32 {
        network.access_fare(self.owner, carrier, self.units)
    }
}

#[derive(CubeType)]
pub(super) struct RouteWalk {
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
    pending: u32,
    first: u32,
    emitted: u32,
    pub(super) record: u32,
    access: TrackAccess,
    pub(super) closed: TrackAccess,
}

#[cube]
impl RouteWalk {
    pub(super) fn new(path: &FreightRoute) -> Self {
        RouteWalk {
            node: path.destination,
            origin: path.origin,
            carrier: path.carrier,
            steps: 0,
            start: 0,
            length: 0,
            reverse: false,
            entry: 0,
            stage: code_word::<WalkStep>(WalkStep::Segment),
            previous: u32::MAX,
            pending: u32::MAX,
            first: u32::MAX,
            emitted: 0,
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
                    code_word::<WalkStep>(WalkStep::Fallback),
                    self.stage,
                ),
            );
            match step {
                WalkStep::ENTRY => event = self.enter(network),
                WalkStep::SEGMENT => event = self.advance(network),
                WalkStep::FALLBACK => event = self.fallback(network),
                WalkStep::CLOSING => event = self.close(),
                _ => event = code_word::<RouteEvent>(RouteEvent::Done),
            }
        }
        event
    }

    pub(super) fn next_region(&mut self, network: &RailNetwork) -> u32 {
        let mut event = self.step(network);
        while event == RouteEvent::TOLL {
            event = self.step(network);
        }
        select(event == RouteEvent::REGION, self.record, max_word())
    }

    fn has_next(&self, network: &RailNetwork) -> bool {
        self.node != self.origin && self.steps < network.nodes
    }

    fn enter(&mut self, network: &RailNetwork) -> u32 {
        let offset = select(self.reverse, self.length - self.entry - 1, self.entry);
        let record = network.segment_region(self.start + offset);
        let region = network.region(record, RegionRecord::REGION);
        let left = region != self.previous && self.pending < network.region_count;
        self.access.visit(region);
        self.record = self.pending;
        self.emitted += u32::cast_from(left);
        self.first = select(self.first == u32::MAX, record, self.first);
        self.pending = record;
        self.previous = region;
        self.entry += 1;
        select(
            left,
            code_word::<RouteEvent>(RouteEvent::Region),
            code_word::<RouteEvent>(RouteEvent::Pending),
        )
    }

    fn advance(&mut self, network: &RailNetwork) -> u32 {
        let edge = network.route_word(self.carrier, self.origin, self.node, RouteCell::EDGE);
        let present = edge < network.segment_count;
        let mut event = code_word::<RouteEvent>(RouteEvent::Pending);
        self.steps += 1;
        self.stage = select(
            present,
            self.stage,
            code_word::<WalkStep>(WalkStep::Closing),
        );
        if present {
            let owner = network.segment(edge, SegmentRecord::OWNER);
            self.reverse = network.segment(edge, SegmentRecord::TO) == self.node;
            self.node = select(
                self.reverse,
                network.segment(edge, SegmentRecord::FROM),
                network.segment(edge, SegmentRecord::TO),
            );
            self.start = network.segment(edge, SegmentRecord::REGIONS);
            self.length = network.segment(edge, SegmentRecord::REGION_COUNT);
            self.entry = 0;
            if owner != self.access.owner {
                self.closed.take(&self.access);
                self.access.start_on(owner);
                event = code_word::<RouteEvent>(RouteEvent::Toll);
            }
        }
        event
    }

    fn fallback(&mut self, network: &RailNetwork) -> u32 {
        self.stage = code_word::<WalkStep>(WalkStep::Closing);
        self.record = select(self.emitted == 0, self.first, max_word());
        select(
            self.record < network.region_count,
            code_word::<RouteEvent>(RouteEvent::Region),
            code_word::<RouteEvent>(RouteEvent::Pending),
        )
    }

    fn close(&mut self) -> u32 {
        self.stage = code_word::<WalkStep>(WalkStep::Done);
        self.closed.take(&self.access);
        code_word::<RouteEvent>(RouteEvent::Toll)
    }
}

#[cube]
impl FreightRoute {
    pub(in crate::simulation::economy) fn by_road(
        actors: &ActorTable,
        config: &EconomyConfig,
        buyer: u32,
        seller: u32,
    ) -> Self {
        FreightRoute::road(travel_days(
            actors.distance(buyer, seller),
            config.shipment_speed,
        ))
    }

    pub(super) fn traverse(&self, network: &RailNetwork) -> RouteTraversal {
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
            fee: units * network.company(self.carrier, CompanyRecord::FREIGHT_RATE) + toll,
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

    pub(super) fn visits(&self, network: &RailNetwork, target: u32) -> u32 {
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
        if config.railway.has_routes() {
            buyer_access = config
                .railway
                .station_access(buyer, StationAccess::DISTANCE);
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

    pub(in crate::simulation::economy) fn may_book(&self, config: &EconomyConfig) -> bool {
        let days = self.road_days(config);
        let freight = self.freight(config, days);
        days > config.ring
            || (config.railway.serves_buyer(self.buyer, config.ring)
                && freight.quoted_carrier(config) < config.railway.company_count)
    }

    pub(in crate::simulation::economy) fn quote(&self, config: &EconomyConfig) -> FreightRoute {
        let days = self.road_days(config);
        let mut route = FreightRoute::road(days);
        if config.railway.has_routes() {
            route.replace(&self.freight(config, days).preferred(config));
        }
        route
    }
}

#[cube]
impl RailNetwork {
    pub(in crate::simulation::economy) fn has_routes(&self) -> bool {
        comptime!(self.enabled == Feature::Enabled) && self.route_nodes > 0
    }

    pub(super) fn nearest_station(&self, actors: &ActorTable, actor: u32) -> u32 {
        let mut chosen = 0;
        let mut distance = u32::new(comptime!(i64::from(u32::MAX)));
        for node in 0..self.nodes {
            let trip = self.station_distance(actors, actor, node);
            chosen = select(trip < distance, node, chosen);
            distance = min(distance, trip);
        }
        chosen
    }

    pub(super) fn refresh_access(
        &mut self,
        actors: &ActorTable,
        actor_count: u32,
        members: &Members,
    ) {
        let actor = members.item;
        if actor < actor_count && self.nodes > 0 {
            let x = actors.x(actor);
            let y = actors.y(actor);
            let position = self.access.len() / 2 + actor * StationAccess::WORDS as u32;
            if self.access.get(position) != x + 1 || self.access.get(position + 1) != y {
                let node = self.nearest_station(actors, actor);
                let entry = actor * StationAccess::WORDS as u32;
                self.access.set(entry + StationAccess::STATION as u32, node);
                self.access.set(
                    entry + StationAccess::DISTANCE as u32,
                    self.station_distance(actors, actor, node),
                );
                self.access.set(position, x + 1);
                self.access.set(position + 1, y);
            }
        }
    }

    pub(super) fn station_distance(&self, actors: &ActorTable, actor: u32, node: u32) -> u32 {
        let x = actors.x(actor);
        let y = actors.y(actor);
        let nx = self.stations.get(node * 2);
        let ny = self.stations.get(node * 2 + 1);
        max(x, nx) - min(x, nx) + max(y, ny) - min(y, ny)
    }

    pub(super) fn refresh_inbound(&mut self, ring: u32, members: &Members) {
        let destination = members.item;
        let nodes = self.nodes;
        if destination < nodes && self.quotes_stale() {
            let mut origin = 0u32;
            let mut connected = false;
            while origin < nodes && !connected {
                let last = (origin * nodes + destination + 1) * ring - 1;
                connected = self.quotes.get(last) < self.company_count;
                origin += 1;
            }
            self.quotes.set(
                QuoteTable::new(nodes, ring).inbound(destination),
                u32::cast_from(connected),
            );
        }
    }

    pub(in crate::simulation::economy) fn serves_buyer(&self, buyer: u32, ring: u32) -> bool {
        let mut available = false;
        if self.has_routes() {
            available = true;
            match comptime!(self.indexing) {
                RouteIndexing::Indexed => {
                    let node = self.station_access(buyer, StationAccess::STATION);
                    available = self
                        .quotes
                        .get(QuoteTable::new(self.nodes, ring).inbound(node))
                        != 0;
                }
                RouteIndexing::Dense => (),
            }
        }
        available
    }

    pub(super) fn refresh_quotes(&mut self, ring: u32, shipment_speed: u32, members: &Members) {
        let index = members.item;
        let nodes = self.nodes;
        let dirty = self.quotes_stale();
        if index < nodes * nodes * ring && dirty {
            let limit = index % ring;
            let pair = index / ring;
            let mut selected = FreightRoute {
                days: u32::MAX,
                fee: u32::MAX,
                origin: pair / nodes,
                destination: pair % nodes,
                carrier: ROAD,
                foreign_distance: u32::MAX,
            };
            let carriers = self.station_carriers(selected.origin);
            for entry in carriers.start..carriers.end {
                let company = self.table_entry(entry);
                let base = self.route_cell(company, selected.origin, selected.destination);
                let path = FreightRoute {
                    days: travel_days(
                        self.routes.get(base + RouteCell::DISTANCE as u32),
                        shipment_speed * self.speed_multiplier,
                    ),
                    fee: self.routes.get(base + RouteCell::FEE as u32),
                    origin: selected.origin,
                    destination: selected.destination,
                    carrier: self.routes.get(base + RouteCell::CARRIER as u32),
                    foreign_distance: self.routes.get(base + RouteCell::FOREIGN as u32),
                };
                if path.carrier < self.company_count
                    && path.days <= limit
                    && path.preferred_to(&selected)
                {
                    selected.replace(&path);
                }
            }
            let table = QuoteTable::new(nodes, ring);
            self.quotes.set(index, selected.carrier);
            self.quotes.set(table.days(index), selected.days);
            self.quotes.set(table.fee(index), selected.fee);
            self.quotes
                .set(table.foreign(index), selected.foreign_distance);
        }
    }

    pub(super) fn access_fare(&self, owner: u32, carrier: u32, regions: u32) -> u32 {
        let mut fee = 0;
        if owner < self.company_count {
            let foreign = self.foreign_owner(owner, carrier);
            let units = select(foreign, max(regions, 1), 0);
            fee = units * self.company(owner, CompanyRecord::ACCESS_FEE);
        }
        fee
    }
}
